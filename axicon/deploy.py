"""Render namespace-local resources for oc apply."""

import json

import yaml


def resources(c, image, secret=None, pvc=None, monitor=True):
    name = c.name
    labels = {"app.kubernetes.io/name": name, "app.kubernetes.io/managed-by": "axicon"}

    def obj(kind, spec, api="v1"):
        return dict(
            apiVersion=api,
            kind=kind,
            metadata=dict(name=name, labels=labels.copy()),
            spec=spec,
        )

    def probe(path):
        return dict(
            httpGet=dict(path=path, port="http"), periodSeconds=5, timeoutSeconds=3
        )

    limits = dict(c.resources)
    if c.device == "cuda" and c.engine != "triton":
        limits["nvidia.com/gpu"] = "1"
    if c.amqp and not secret:
        raise ValueError("AMQP_URL Secret required")
    container = dict(
        name="worker",
        image=image,
        ports=[dict(name="http", containerPort=8080)],
        resources=dict(requests=limits.copy(), limits=limits),
        readinessProbe=probe("/ready"),
        startupProbe=dict(**probe("/live"), failureThreshold=120),
        livenessProbe=probe("/live"),
        securityContext=dict(
            runAsNonRoot=True,
            allowPrivilegeEscalation=False,
            capabilities=dict(drop=["ALL"]),
            seccompProfile=dict(type="RuntimeDefault"),
        ),
        volumeMounts=[dict(name="tmp", mountPath="/tmp")],
    )
    if secret:
        container["envFrom"] = [dict(secretRef=dict(name=secret))]
    pod = dict(
        automountServiceAccountToken=False,
        terminationGracePeriodSeconds=90,
        containers=[container],
        volumes=[dict(name="tmp", emptyDir={})],
    )
    if pvc:
        pod["volumes"].append(
            dict(name="data", persistentVolumeClaim=dict(claimName=pvc, readOnly=True))
        )
        container["volumeMounts"].append(
            dict(name="data", mountPath="/data", readOnly=True)
        )
    selector = dict(matchLabels=labels.copy())
    yield obj(
        "Deployment",
        dict(
            replicas=1,
            selector=selector,
            template=dict(metadata=dict(labels=labels.copy()), spec=pod),
        ),
        "apps/v1",
    )
    yield obj(
        "Service",
        dict(
            selector=labels.copy(),
            ports=[dict(name="http", port=8080, targetPort="http")],
        ),
    )
    if not monitor:
        return
    api = "monitoring.coreos.com/v1"
    yield obj(
        "ServiceMonitor",
        dict(
            selector=selector,
            endpoints=[
                dict(
                    port="http",
                    interval="15s",
                    relabelings=[
                        dict(targetLabel="axicon_component", replacement=name)
                    ],
                )
            ],
        ),
        api,
    )
    scope = 'axicon_component="' + name + '",namespace="$namespace"'
    panels = []
    for i, (title, expr) in enumerate(
        [
            (
                "Requests / second",
                "sum by (status,transport)(rate(axicon_requests_total{@}[5m]))",
            ),
            (
                "Stage P95 (seconds)",
                "histogram_quantile(0.95,sum by (le,stage)(rate(axicon_stage_seconds_bucket{@}[5m])))",
            ),
            ("Active requests", "sum(axicon_inflight{@})"),
            (
                "Mean batch size",
                "sum(rate(axicon_batch_sum{@}[5m])) / sum(rate(axicon_batch_count{@}[5m]))",
            ),
            ("Scrape availability", "min(up{@})"),
            (
                "Pixel reads, splits and errors / second",
                "sum by (source,event)(rate(axicon_pixel_events_total{@}[5m]))",
            ),
            ("Inference batches / second", "sum(rate(axicon_batch_count{@}[5m]))"),
        ]
    ):
        panels.append(
            dict(
                id=i + 1,
                title=title,
                type="timeseries",
                targets=[dict(refId="A", expr=expr.replace("@", scope))],
                gridPos=dict(w=12, h=8, x=i % 2 * 12, y=i // 2 * 8),
            )
        )
    dash = dict(
        title="Axicon / " + name,
        schemaVersion=39,
        refresh="15s",
        panels=panels,
        templating=dict(
            list=[
                dict(
                    name="namespace",
                    type="query",
                    query='label_values(up{axicon_component="' + name + '"},namespace)',
                    refresh=1,
                )
            ]
        ),
    )
    cm = obj("ConfigMap", {})
    del cm["spec"]
    cm["metadata"]["labels"]["grafana_dashboard"] = "1"
    cm["data"] = {name + ".json": json.dumps(dash)}
    yield cm
    yield obj(
        "PrometheusRule",
        dict(
            groups=[
                dict(
                    name="axicon." + name,
                    rules=[
                        {
                            "alert": "AxiconErrors",
                            "expr": 'sum by(namespace,axicon_component)(rate(axicon_requests_total{axicon_component="'
                            + name
                            + '",status="error"}[5m])) > 0',
                            "for": "5m",
                            "labels": {"severity": "warning"},
                        },
                        {
                            "alert": "AxiconUnavailable",
                            "expr": 'max by(namespace,axicon_component)(up{axicon_component="'
                            + name
                            + '"}) == 0',
                            "for": "2m",
                            "labels": {"severity": "critical"},
                        },
                    ],
                )
            ]
        ),
        api,
    )


def render(*args):
    return yaml.safe_dump_all(resources(*args), sort_keys=False)
