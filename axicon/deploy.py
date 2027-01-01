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
    if (
        c.amqp or (c.video and (c.video.sink or "").startswith("rabbit:"))
    ) and not secret:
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
    if c.video and c.video.checkpoint_dir:
        if not pvc or not c.video.checkpoint_dir.startswith("/data/"):
            raise ValueError("mount a dedicated state PVC and use /data/<dir>")
    if pvc:
        pod["volumes"].append(
            dict(
                name="data",
                persistentVolumeClaim=dict(
                    claimName=pvc,
                    readOnly=not bool(
                        c.video and (c.video.checkpoint_dir or c.video.clips_dir)
                    ),
                ),
            )
        )
        container["volumeMounts"].append(
            dict(
                name="data",
                mountPath="/data",
                readOnly=not bool(
                    c.video and (c.video.checkpoint_dir or c.video.clips_dir)
                ),
            )
        )
    if c.vision and c.vision.target and c.vision.target.server:
        from .vision_config import sidecar

        sidecar(pod, c.vision)
    selector = dict(matchLabels=labels.copy())
    yield obj(
        "Deployment",
        dict(
            replicas=1,
            **({"strategy": {"type": "Recreate"}} if c.video else {}),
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
    component = 'axicon_component="' + name + '",namespace="$namespace"'
    scope = component + ',pod=~"$pod"'
    video_panels = [
        (
            "Source FPS from timestamps",
            'axicon_video_status{@,measure="source_fps"}',
        ),
        (
            "Decoded and inferred FPS",
            'sum by (stream,event)(rate(axicon_video_frames_total{@,event=~"decoded|inferred"}[1m]))',
        ),
        (
            "Drops, reconnects and late frames",
            'sum by (stream,event)(rate(axicon_video_frames_total{@,event!~"decoded|inferred"}[1m]))',
        ),
        (
            "Post-decode P95 (s)",
            "histogram_quantile(0.95,sum by (le,stream)(rate(axicon_video_latency_seconds_bucket{@}[1m])))",
        ),
        (
            "Last frame age (s)",
            'time() - axicon_video_status{@,measure="last_frame_unix"}',
        ),
        (
            "Stream health",
            'axicon_video_status{@,measure=~"active|buffer|realtime_factor"}',
        ),
        ("Picture quality", 'axicon_video_status{@,measure=~"brightness|motion|blur"}'),
        ("Serialized state (bytes)", 'axicon_video_status{@,measure="state_bytes"}'),
        (
            "Inference batch size",
            "sum(rate(axicon_batch_sum{@}[1m])) / sum(rate(axicon_batch_count{@}[1m]))",
        ),
    ]
    panels = []
    for i, (title, expr) in enumerate(
        video_panels
        if c.video
        else [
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
    extra = [
        ("Scrape availability by pod", "min by (pod)(up{@})"),
        (
            "Inferred FPS by pod"
            if c.video
            else "Requests / second by pod and outcome",
            'sum by (pod)(rate(axicon_video_frames_total{@,event="inferred"}[1m]))'
            if c.video
            else "sum by (pod,status)(rate(axicon_requests_total{@}[5m]))",
        ),
    ]
    if c.video:
        extra.append(
            (
                "Track retention and confidence",
                'axicon_video_status{@,measure=~"track_retention|confidence"}',
            )
        )
        extra.append(("Objects per frame", 'axicon_video_status{@,measure="objects"}'))
    for q in ["0.50", "0.95", "0.99"] if c.video else ["0.50", "0.99"]:
        extra.append(
            (
                "Stage P" + q[-2:] + " (seconds)",
                "histogram_quantile("
                + q
                + ",sum by (le,stage)(rate(axicon_stage_seconds_bucket{@}[5m])))",
            )
        )
    if c.device == "cuda":
        for metric in [
            "DCGM_FI_DEV_GPU_UTIL",
            "DCGM_FI_DEV_FB_USED",
            "DCGM_FI_DEV_DEC_UTIL",
        ]:
            extra.append(
                (
                    metric,
                    metric
                    + '{namespace="$namespace",pod=~"'
                    + name
                    + '-.*",pod=~"$pod"}',
                )
            )
    for title, expr in extra:
        i = len(panels)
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
                ),
                dict(
                    name="pod",
                    type="query",
                    query="label_values(up{" + component + "},pod)",
                    refresh=2,
                    includeAll=True,
                    allValue=".*",
                    multi=True,
                    current=dict(text="All", value="$__all"),
                ),
            ]
        ),
    )
    cm = obj("ConfigMap", {})
    del cm["spec"]
    cm["metadata"]["labels"]["grafana_dashboard"] = "1"
    cm["data"] = {name + ".json": json.dumps(dash)}
    yield cm
    rules = obj(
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

    if c.video:
        rules["spec"]["groups"][0]["rules"][0] = dict(
            alert="AxiconStreamStale",
            expr='time() - axicon_video_status{axicon_component="'
            + name
            + '",measure="last_frame_unix"} > '
            + str(c.video.stale_seconds),
            labels={"severity": "warning"},
        )
    yield rules


def render(*args):
    return yaml.safe_dump_all(resources(*args), sort_keys=False)
