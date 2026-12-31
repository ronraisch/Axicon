"""Turn closed selections into environment-specific bindings and integration contracts."""

import json
import re
import subprocess
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

import yaml
from pydantic import Field, PositiveInt
from . import Config, Request, Strict
from .deploy import resources

STAGES = ("integration", "production")
QUESTIONS = {
    "team": "teams",
    "target": "targets",
    "source": "pixels",
    "broker": "brokers",
    "budget": "budgets",
    "objective": "objectives",
    "quality": "quality",
}
DNS = r"^[a-z0-9][a-z0-9.-]*$"


class Owner(Strict):
    label: str
    support: str


class History(Strict):
    gateway: str = Field(
        pattern=r"^https://[a-z0-9.-]+(:[0-9]{1,5})?/api/logs/v1/application/?$"
    )
    reader: str = Field(pattern=DNS)
    caConfigMap: str = Field(pattern=DNS)


class Target(Strict):
    history: History | None = None
    context: str = Field(pattern=r"^[a-zA-Z0-9_.:@/-]+$")
    namespace: str = Field(pattern=DNS)
    dashboardSecret: str = Field(pattern=DNS)


class Source(Strict):
    uri: str
    secret: str | None = Field(None, pattern=DNS)
    pvc: str | None = Field(None, pattern=DNS)


class Broker(Strict):
    secret: str | None = Field(None, pattern=DNS)
    prefix: str | None = Field(None, pattern=DNS)


class Budget(Strict):
    label: str
    cpu: PositiveInt
    memoryGi: PositiveInt
    replicas: PositiveInt
    gpu: Literal["none", "V100", "A100", "L4", "H100"]
    product: str | None = None


class Objective(Strict):
    label: str
    minRate: float = Field(ge=0)
    p95: PositiveInt


class Quality(Strict):
    label: str
    drop: float = Field(ge=0, le=1)


class Answers(Strict):
    team: str
    target: str
    source: str
    broker: str
    budget: str
    objective: str
    quality: str
    layout: Literal["standalone", "submodule"]
    dashboard: Literal["enabled", "internal"]


def read(p):
    return yaml.safe_load(Path(p).read_text())


def choose(data, value):
    if value in data:
        return value
    found = [k for k, v in data.items() if v["label"] == value]
    if len(found) != 1:
        raise ValueError(f"unknown or ambiguous catalog entry {value}")
    return found[0]


def resolve(config, catalog, answers):
    a = Answers.model_validate(answers)
    chosen = {
        k: catalog[g][choose(catalog[g], getattr(a, k))] for k, g in QUESTIONS.items()
    }
    owner = Owner.model_validate(chosen["team"])
    budget = Budget.model_validate(chosen["budget"])
    sla = Objective.model_validate(chosen["objective"])
    quality = Quality.model_validate(chosen["quality"])
    n = budget.replicas
    if budget.cpu % n or budget.memoryGi % n or (config.video and n > 1):
        raise ValueError("divide resources evenly or use independent video shards")
    for k in ("target", "source", "broker"):
        if set(chosen[k]) != {"label", *STAGES}:
            raise ValueError("both environments must be explicitly bound")
    plans = {}
    for stage in STAGES:
        t = Target.model_validate(chosen["target"][stage])
        source = Source.model_validate(chosen["source"][stage])
        broker = Broker.model_validate(chosen["broker"][stage])
        u = urlsplit(source.uri)
        if (
            u.username
            or u.password
            or u.query
            or u.fragment
            or (
                u.scheme not in ("s3", "https", "env")
                and not source.uri.startswith("/data/")
            )
        ):
            raise ValueError("use an approved source and a secret reference")
        if u.scheme in ("https", "s3", "env") and not source.secret:
            raise ValueError("source secret reference missing")
        if source.uri.startswith("/data/") and not source.pvc:
            raise ValueError("missing NFS claim")
        if bool(broker.prefix) != bool(broker.secret):
            raise ValueError("missing broker binding")
        if bool(config.video) != (u.scheme == "env"):
            raise ValueError("choose a matching video or raster source")
        c = config.model_copy(deep=True)
        if budget.gpu != "none" and not budget.product:
            raise ValueError("missing GPU node label")
        c.device = "cpu" if budget.gpu == "none" else "cuda"
        if c.device == "cuda" and c.engine == "onnx":
            raise ValueError("ONNX CPU service requires CPU budget")
        c.gpu = "auto" if budget.gpu == "none" else budget.gpu
        c.resources = {
            "cpu": str(budget.cpu // n),
            "memory": f"{budget.memoryGi // n}Gi",
        }
        c.p95_ms = sla.p95
        c.max_drop = quality.drop
        c.amqp = None
        q = f"{broker.prefix}.{c.name}"
        if c.video:
            if len(c.video.streams) != 1:
                raise ValueError("configure each independent camera shard separately")
            next(iter(c.video.streams.values())).uri = source.uri
            c.video.mode = "live"
            c.video.max_frames = None
            c.video.latency_ms = sla.p95
            c.video.sink = f"rabbit:{q}.out" if broker.secret else None
            c.sources = {}
        else:
            c.sources = {"pixels": source.uri}
            if broker.secret:
                c.amqp = (q + ".in", q + ".out")
        c = Config.model_validate(c.model_dump())
        bindings = {}
        if source.secret:
            keys = {
                "s3": [
                    "AWS_ACCESS_KEY_ID",
                    "AWS_SECRET_ACCESS_KEY",
                    "AWS_S3_ENDPOINT",
                    "AWS_HTTPS",
                    "AWS_VIRTUAL_HOSTING",
                    "AWS_REGION",
                    "AWS_SESSION_TOKEN",
                ],
                "https": ["AXICON_TOKEN_PIXELS"],
                "env": [u.netloc],
            }[u.scheme]
            bindings.update({key: source.secret for key in keys})
        if broker.secret:
            bindings["AMQP_URL"] = broker.secret
        bindings.update(
            AXICON_DASH_USER=t.dashboardSecret, AXICON_DASH_PASSWORD=t.dashboardSecret
        )
        plans[stage] = dict(
            stage=stage,
            history=t.history.model_dump() if t.history else None,
            context=t.context,
            namespace=t.namespace,
            bindings=bindings,
            pvc=source.pvc,
            product=budget.product,
            replicas=n,
            owner=owner.label,
            support=owner.support,
            source=chosen["source"]["label"],
            broker=chosen["broker"]["label"],
            sla=sla.model_dump(),
            dashboard=a.dashboard,
            config=c.model_dump(mode="json", exclude_none=True),
        )
    if len({(p["context"], p["namespace"]) for p in plans.values()}) != 2:
        raise ValueError("distinct integration and production targets required")
    return plans


def manifests(plan, image):
    c = Config.model_validate(plan["config"])
    stage = plan["stage"]
    docs = list(resources(c, image, "placeholder", plan["pvc"]))
    for doc in docs:
        doc["metadata"]["namespace"] = plan["namespace"]
    dep = docs[0]["spec"]
    dep["replicas"] = plan["replicas"]
    pod = dep["template"]["spec"]
    if plan["product"]:
        pod["nodeSelector"] = {"nvidia.com/gpu.product": plan["product"]}
    container = pod["containers"][0]
    container.pop("envFrom", None)
    labels = {
        "AXICON_STAGE": stage,
        "AXICON_OWNER": plan["owner"],
        "AXICON_SOURCE_LABEL": plan["source"],
        "AXICON_BROKER_LABEL": plan["broker"],
        "AXICON_SLA": plan["sla"]["label"],
    }
    container["env"] = [{"name": k, "value": str(v)} for k, v in labels.items()]
    for key, name in plan["bindings"].items():
        optional = key in {
            "AWS_S3_ENDPOINT",
            "AWS_HTTPS",
            "AWS_VIRTUAL_HOSTING",
            "AWS_REGION",
            "AWS_SESSION_TOKEN",
        }
        container["env"].append(
            {
                "name": key,
                "valueFrom": {
                    "secretKeyRef": {"name": name, "key": key, "optional": optional}
                },
            }
        )
    if plan["replicas"] > 1 or plan.get("history"):
        peer = c.name + "-live"
        ns = plan["namespace"]
        ca = peer + "-ca"
        secret = peer + "-tls"
        docs.extend(
            [
                dict(
                    apiVersion="v1",
                    kind="Service",
                    metadata=dict(
                        name=peer,
                        namespace=ns,
                        annotations={
                            "service.beta.openshift.io/serving-cert-secret-name": secret
                        },
                    ),
                    spec=dict(
                        clusterIP="None",
                        publishNotReadyAddresses=True,
                        selector=dep["selector"]["matchLabels"],
                        ports=[dict(name="https", port=8443, targetPort=8443)],
                    ),
                ),
                dict(
                    apiVersion="v1",
                    kind="ConfigMap",
                    metadata=dict(
                        name=ca,
                        namespace=ns,
                        annotations={
                            "service.beta.openshift.io/inject-cabundle": "true"
                        },
                    ),
                ),
            ]
        )
        pod["volumes"].append(
            dict(
                name="peer-tls",
                projected=dict(
                    sources=[
                        dict(secret=dict(name=secret)),
                        dict(
                            configMap=dict(
                                name=ca,
                                items=[dict(key="service-ca.crt", path="ca.crt")],
                            )
                        ),
                    ]
                ),
            )
        )
        container["ports"].append(dict(name="peer-https", containerPort=8443))
        container["volumeMounts"].append(
            dict(name="peer-tls", mountPath="/var/run/axicon-live", readOnly=True)
        )
        for k, v in dict(
            DNS=f"{peer}.{ns}.svc",
            CERT="/var/run/axicon-live",
            CA="/var/run/axicon-live/ca.crt",
            EXPECTED=str(plan["replicas"]),
        ).items():
            container["env"].append(dict(name="AXICON_LIVE_" + k, value=v))
    if history := plan.get("history"):
        h = History.model_validate(history)
        pod["serviceAccountName"] = h.reader
        pod["volumes"].append(
            dict(
                name="log-reader",
                projected=dict(
                    sources=[
                        dict(
                            serviceAccountToken=dict(
                                expirationSeconds=3600, path="token"
                            )
                        ),
                        dict(
                            configMap=dict(
                                name=h.caConfigMap,
                                items=[dict(key="service-ca.crt", path="ca.crt")],
                            )
                        ),
                    ]
                ),
            )
        )
        directory = "/var/run/axicon-logs"
        container["volumeMounts"].append(
            dict(name="log-reader", mountPath=directory, readOnly=True)
        )
        container["env"].extend(
            [
                dict(
                    name="AXICON_NAMESPACE",
                    valueFrom=dict(fieldRef=dict(fieldPath="metadata.namespace")),
                ),
                dict(name="AXICON_LOKI_URL", value=h.gateway),
                dict(name="AXICON_LOKI_TOKEN", value=directory + "/token"),
                dict(name="AXICON_LOKI_CA", value=directory + "/ca.crt"),
            ]
        )
    if plan["dashboard"] == "enabled":
        docs.append(
            dict(
                apiVersion="route.openshift.io/v1",
                kind="Route",
                metadata=dict(name=c.name + "-dashboard", namespace=plan["namespace"]),
                spec=dict(
                    path="/dashboard",
                    to=dict(kind="Service", name=c.name),
                    port=dict(targetPort="http"),
                    tls=dict(
                        termination="edge", insecureEdgeTerminationPolicy="Redirect"
                    ),
                ),
            )
        )
    return docs


def contract(plan):
    c = Config.model_validate(plan["config"])
    result = {
        "version": c.version,
        "service": f"http://{c.name}.{plan['namespace']}.svc:8080",
        "team": plan["owner"],
        "contact": plan["support"],
        "source": plan["source"],
        "broker": plan["broker"],
        "target": plan["sla"],
        "coordinates": "tile pixels, origin top left",
        "task": c.native.task if c.native else c.engine,
        "output": {},
    }
    if c.video:
        result.update(
            outputQueue=(c.video.sink or "").removeprefix("rabbit:"),
            output={
                "fields": ["stream", "epoch", "index", "timestamp", "result"],
                "alternative": "event",
            },
        )
    else:
        h, w = c.size
        body = dict(
            schema=1,
            request_id="example-1",
            model_version=c.version,
            source="pixels",
            image_id="image.png",
            revision="v1",
            window=dict(x=0, y=0, width=w, height=h),
        )
        if c.native and c.native.protocol == "prompt":
            body["prompt"] = dict(points=[[w // 2, h // 2]], labels=[1])
        if c.native and c.native.task == "dense":
            body["pair"] = {
                **{k: body[k] for k in ("source", "revision", "window")},
                "image_id": "next.png",
            }
        result.update(
            method="POST",
            path="/v1/predict",
            requestSchema=Request.model_json_schema(),
            example=body,
            queues=c.amqp,
            errors=[422, 429, 502, 503, 504],
        )
    outputs = {
        "detection": "detections[] with xyxy, score, class_id",
        "tracking": "tracks[] with track_id, xyxy, class_id, score",
        "segmentation": "masks[] or detections[].mask in compressed COCO RLE",
        "dense": "flow.data zlib-base64-f32le [height,width,2], first to second, dx dy pixels",
    }
    result["output"]["payload"] = outputs.get(
        result["task"], "model-specific JSON object"
    )
    return result


def pipeline(plans):
    jobs = {"stages": ["compare", "integration", "production"]}
    for stage, p in plans.items():
        key = stage.upper()
        name = p["config"]["name"]
        image = f"$CI_REGISTRY_IMAGE:$CI_COMMIT_SHA-{stage}"
        label = f"compare-{stage}"
        # Fixtures are mounted read-only on separate offline runners.
        run_gpu = "--device nvidia.com/gpu=all" if p["product"] else ""
        jobs[label] = dict(
            stage="compare",
            tags=[f"axicon-{stage}"],
            script=[
                f'export IMAGE="{image}"',
                f'python render.py {stage} "$IMAGE"',
                f'podman build --file component/Containerfile -t "$IMAGE" component',
                f"mkdir -p reports/{stage}",
                f'podman run --rm --env CI_COMMIT_SHA --network none --userns=keep-id --user "$(id -u):$(id -g)" {run_gpu} --cpus {p["config"]["resources"]["cpu"]} --memory {p["config"]["resources"]["memory"].replace("Gi", "g")} -v "$AXICON_{key}_SUITE:/fixtures:ro" -v "$PWD/reports:/reports:rw" "$IMAGE" axicon certify /fixtures --stage {stage} --output /reports --min-rate {p["sla"]["minRate"]} --p95 {p["sla"]["p95"]}',
                'if [ "$CI_COMMIT_REF_PROTECTED" = true ]; then podman push "$IMAGE"; fi',
            ],
            artifacts={
                "when": "always",
                "paths": [
                    f"reports/{stage}/",
                    f"manifests/{stage}.yaml",
                    f"integrations/{stage}.json",
                ],
            },
        )
        jobs["deploy-" + stage] = dict(
            stage=stage,
            environment=stage,
            resource_group=f"{name}-{stage}",
            dependencies=[label],
            rules=[
                {
                    "if": '$CI_COMMIT_REF_PROTECTED == "true"',
                    "when": "manual",
                    "allow_failure": False,
                }
            ],
            script=[f"python rollout.py {stage}"],
        )
    return jobs


RENDER = """import sys, yaml, json
from pathlib import Path
from axicon.organization import read,resolve,manifests,contract,pipeline
from axicon import Config
stage,image=sys.argv[1:]
base=Config.model_validate(read('component/axicon.yaml'))
plans=resolve(base,read('catalog.yaml'),read('answers.yaml'))
if pipeline(plans)!=read('.gitlab-ci.yml'):
    raise SystemExit('regenerate the CI resource plan before deploying')
p=plans[stage]
Path('component/axicon.yaml').write_text(yaml.safe_dump(p['config']))
Path('manifests').mkdir(exist_ok=True)
Path(f'manifests/{stage}.yaml').write_text(yaml.safe_dump_all(manifests(p,image)))
Path(f'integrations/{stage}.json').write_text(json.dumps(contract(p),indent=2,ensure_ascii=False))
"""

ROLLOUT = """import json,sys,os,subprocess
from pathlib import Path
from axicon.organization import read,resolve
from axicon import Config
stage=sys.argv[1]
p=resolve(Config.model_validate(read('component/axicon.yaml')),read('catalog.yaml'),read('answers.yaml'))[stage]
report=json.loads(Path(f'reports/{stage}/comparison.json').read_text())
if not report['passed'] or report['stage']!=stage or report['commit']!=os.environ['CI_COMMIT_SHA']:
    raise SystemExit('missing current release evidence')
oc=['oc','--context',p['context'],'-n',p['namespace']]
manifest=f'manifests/{stage}.yaml'
deployment='deployment/'+p['config']['name']
subprocess.run(oc+['apply','--dry-run=server','-f',manifest],check=True)
# Declarative apply does not restart pods for unchanged ConfigMaps or Routes.
subprocess.run(oc+['apply','-f',manifest],check=True)
if subprocess.run(oc+['rollout','status',deployment,'--timeout=300s']).returncode:
    subprocess.run(oc+['rollout','undo',deployment],check=True)
    subprocess.run(oc+['rollout','status',deployment,'--timeout=300s'],check=True)
    raise SystemExit('reverted unhealthy deployment')
if p['dashboard']=='enabled':
    host=subprocess.check_output(oc+['get','route',p['config']['name']+'-dashboard','-o','jsonpath={.spec.host}'],text=True)
    print('https://'+host+'/dashboard')
"""


def commission(c, catalog, answers, destination, remote=None, extra=()):
    from .package import package

    plans = resolve(c, catalog, answers)
    d = Path(destination).resolve()
    if d.exists():
        raise FileExistsError(d)
    if remote and (
        remote.startswith("-")
        or urlsplit(remote).password
        or (remote.startswith("https://") and urlsplit(remote).username)
        or "?" in remote
    ):
        raise ValueError("use a credential-free Git remote")

    def git(root, *args):
        return subprocess.run(
            ["git", "-C", str(root), *args], check=True, capture_output=True, text=True
        ).stdout.strip()

    sub = answers["layout"] == "submodule"
    if sub:
        if not remote:
            raise ValueError("submodule requires its own Git remote")
        parent = Path(git(d.parent, "rev-parse", "--show-toplevel"))
        rel = d.relative_to(parent)
    d.mkdir(parents=True)
    # Store only selected bindings. Never snapshot an unrelated team catalog.
    subset = {
        group: {
            choose(catalog[group], answers[k]): catalog[group][
                choose(catalog[group], answers[k])
            ]
        }
        for k, group in QUESTIONS.items()
    }
    for name, obj in [
        ("catalog.yaml", subset),
        ("answers.yaml", answers),
        (".gitlab-ci.yml", pipeline(plans)),
    ]:
        (d / name).write_text(yaml.safe_dump(obj, allow_unicode=True, sort_keys=False))
    # Remove research endpoints before packaging. Stage bindings are applied by render.py.
    clean = Config.model_validate(plans["integration"]["config"])
    package(clean, d / "component", list(extra))
    (d / "component/manifest.json").unlink()
    (d / "render.py").write_text(RENDER)
    (d / "rollout.py").write_text(ROLLOUT)
    (d / "integrations").mkdir()
    for stage, p in plans.items():
        doc = contract(p)
        (d / "integrations" / f"{stage}.json").write_text(
            json.dumps(doc, indent=2, ensure_ascii=False)
        )
    (d / "README.md").write_text(f"""# {c.name}

Owner — {plans["integration"]["owner"]} · {plans["integration"]["support"]}

[Integration contract](integrations/integration.json) · [Production contract](integrations/production.json) · [Operations](AGENTS.md)

Each contract names the pixel source, broker, queues, units, schema and target rate. Provision queues before startup. Use an immutable image revision and unique request IDs. Never send credentials or raw pixels in messages. Deduplicate redeliveries by request ID. The deployment job prints the dashboard URL.

CI needs Git LFS, an Axicon runner with the matching SDK, Podman, a trusted registry and per-stage read-only suite mounts. Deploy jobs require oc and protected environment credentials. Configure AXICON_INTEGRATION_SUITE and AXICON_PRODUCTION_SUITE on the comparison runners. Keep the two suites independent. A fresh checkout is required for each job.
""")
    (d / "AGENTS.md").write_text(f"""# Operate {c.name}

1. Read answers.yaml, catalog.yaml and integrations/<stage>.json. Confirm the environment, namespace, owner, image and contract version. The research baseline is mounted outside this repository. Never print secrets or change production to debug.
2. Trace metadata through RabbitMQ or FastAPI into the Image streamer ({plans["integration"]["source"]}), pixel preprocessing, {c.native.task if c.native else c.engine} inference, postprocessing and output. Locate the actual factory in component/axicon.yaml and the library lock in requirements.txt. Modify the source adapter or the reviewed dependency, never a compiled binary by hand.
3. Start at /dashboard. Check /ready, /live and /metrics on the internal Service. For a missing request inspect broker bindings and queue backlog. For 422 compare schema, prompt, size and revision. For 429 inspect capacity. For 502/504 check source access, latency, crop limits and upstream status before changing timeouts. For 503 inspect startup logs, weights, device compatibility and memory.
4. Reproduce with the frozen suite using axicon certify from component/. Compare per-stage reports against research. Do not replace gold to turn a failure green. Run axicon validate for recorded inputs, then compare the packaged candidate in integration. Review output coordinates and latency before promoting the same commit. Never push fixtures, access tokens or raw credentials.
5. Check rollout history before intervention. An unhealthy rollout triggers oc rollout undo. Verify readiness and confirm the image after rollback. A first release may have no prior revision. Pause traffic and escalate to {plans["integration"]["support"]} when the previous revision is unavailable. Restore configuration separately if needed.
""")
    (d / ".gitignore").write_text("reports/\nmanifests/\n.env*\n__pycache__/\n*.npz\n")
    (d / ".gitattributes").write_text(
        "".join(
            f"*.{ext} filter=lfs diff=lfs merge=lfs -text\n"
            for ext in ["pt", "pth", "onnx", "ckpt", "safetensors", "whl"]
        )
    )
    git(d, "init", "-b", "main")
    git(d, "lfs", "install", "--local")
    if remote:
        git(d, "remote", "add", "origin", remote)
    git(d, "add", "--", ".")
    git(d, "commit", "-m", f"Operational service for {c.name}")
    if sub:
        git(parent, "submodule", "add", "--", remote, str(rel))
    return {
        "repository": str(d),
        "commit": git(d, "rev-parse", "HEAD"),
        "layout": answers["layout"],
    }
