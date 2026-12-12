"""Static checks for deploy/k8s: parse, render the kustomizations, validate.

The renderer below implements only the kustomize features these manifests
use (resources, labels, images, JSON6902 patches) so the test runs without a
kustomize binary; CI additionally renders with ``kubectl kustomize``. When
``kubernetes-validate`` is installed every rendered core resource is checked
against the upstream OpenAPI schema in strict mode.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
import yaml

from fraud_detector.cli import build_parser

K8S = Path(__file__).resolve().parents[1] / "deploy" / "k8s"
BASE = K8S / "base"
OPENSHIFT = K8S / "overlays" / "openshift"

Doc = dict[str, Any]


def _load_docs(path: Path) -> list[Doc]:
    return [d for d in yaml.safe_load_all(path.read_text()) if d]


def _pod_spec(doc: Doc) -> Doc | None:
    if doc["kind"] == "Deployment":
        return doc["spec"]["template"]["spec"]  # type: ignore[no-any-return]
    if doc["kind"] == "CronJob":
        return doc["spec"]["jobTemplate"]["spec"]["template"]["spec"]  # type: ignore[no-any-return]
    return None


def _apply_json6902(doc: Doc, ops: list[Doc]) -> None:
    for op in ops:
        *parents, leaf = [p for p in op["path"].split("/") if p]
        node: Any = doc
        for key in parents:
            node = node[int(key)] if isinstance(node, list) else node[key]
        if op["op"] == "replace":
            assert leaf in node, f"replace target {op['path']} does not exist"
            node[leaf] = op["value"]
        elif op["op"] == "add":
            node[leaf] = op["value"]
        else:  # pragma: no cover - not used by our overlays
            raise NotImplementedError(op["op"])


def render(directory: Path) -> list[Doc]:
    kust = yaml.safe_load((directory / "kustomization.yaml").read_text())
    docs: list[Doc] = []
    for res in kust.get("resources", []):
        path = (directory / res).resolve()
        docs.extend(render(path) if path.is_dir() else _load_docs(path))
    docs = copy.deepcopy(docs)

    for label in kust.get("labels", []):
        for doc in docs:
            doc.setdefault("metadata", {}).setdefault("labels", {}).update(label["pairs"])

    for patch in kust.get("patches", []):
        target = patch["target"]
        matches = [d for d in docs if d["kind"] == target["kind"] and d["metadata"]["name"] == target["name"]]
        assert matches, f"patch target {target} not found"
        for doc in matches:
            _apply_json6902(doc, yaml.safe_load(patch["patch"]))

    for image in kust.get("images", []):
        for doc in docs:
            spec = _pod_spec(doc)
            for container in (spec or {}).get("containers", []):
                # kustomize matches the image name exactly (tag stripped); an
                # overlay sees images as already rewritten by its bases.
                if container["image"].rsplit(":", 1)[0] == image["name"] or container["image"] == image["name"]:
                    container["image"] = f"{image['newName']}:{image['newTag']}"
    return docs


@pytest.fixture(scope="module", params=[BASE, OPENSHIFT], ids=["base", "openshift"])
def rendered(request: pytest.FixtureRequest) -> list[Doc]:
    return render(request.param)


def _by_kind(docs: list[Doc], kind: str) -> list[Doc]:
    return [d for d in docs if d["kind"] == kind]


def test_every_yaml_file_parses() -> None:
    files = sorted(K8S.rglob("*.yaml"))
    assert len(files) >= 10
    for f in files:
        for doc in _load_docs(f):
            assert "apiVersion" in doc and "kind" in doc, f


def test_expected_resources(rendered: list[Doc]) -> None:
    kinds = sorted(d["kind"] for d in rendered)
    for kind in ("ConfigMap", "CronJob", "Deployment", "PersistentVolumeClaim", "PodDisruptionBudget",
                 "Service", "ServiceAccount"):
        assert kind in kinds
    assert len(_by_kind(rendered, "CronJob")) == 2
    names = [(d["kind"], d["metadata"]["name"]) for d in rendered]
    assert len(names) == len(set(names)), "duplicate resources"


def test_pods_are_restricted_scc_compatible(rendered: list[Doc]) -> None:
    for doc in rendered:
        spec = _pod_spec(doc)
        if spec is None:
            continue
        name = doc["metadata"]["name"]
        pod_sc = spec["securityContext"]
        assert pod_sc["runAsNonRoot"] is True, name
        assert pod_sc["seccompProfile"]["type"] == "RuntimeDefault", name
        assert "runAsUser" not in pod_sc and "fsGroup" not in pod_sc, f"{name}: fixed UID breaks OpenShift SCC"
        assert spec["automountServiceAccountToken"] is False
        volumes = {v["name"]: v for v in spec["volumes"]}
        for c in spec["containers"]:
            sc = c["securityContext"]
            assert "runAsUser" not in sc, name
            assert sc["readOnlyRootFilesystem"] is True, name
            assert sc["allowPrivilegeEscalation"] is False, name
            assert sc["capabilities"]["drop"] == ["ALL"], name
            mounts = {m["mountPath"]: m["name"] for m in c["volumeMounts"]}
            assert "emptyDir" in volumes[mounts["/tmp"]], f"{name}: /tmp must be a writable emptyDir"
            assert c["resources"]["requests"] and c["resources"]["limits"], name
            assert c["image"].endswith(":latest") and "/" in c["image"], "images transformer not applied"


def test_deployment_probes_and_service_wiring(rendered: list[Doc]) -> None:
    (deploy,) = _by_kind(rendered, "Deployment")
    (svc,) = _by_kind(rendered, "Service")
    (container,) = deploy["spec"]["template"]["spec"]["containers"]
    assert container["ports"] == [{"name": "http", "containerPort": 8080, "protocol": "TCP"}]
    assert container["livenessProbe"]["httpGet"]["path"] == "/health"
    assert container["readinessProbe"]["httpGet"]["path"] == "/ready"
    assert container["startupProbe"]["httpGet"]["path"] == "/health"
    assert svc["spec"]["selector"] == deploy["spec"]["selector"]["matchLabels"]
    assert deploy["spec"]["template"]["metadata"]["labels"].items() >= svc["spec"]["selector"].items()
    assert svc["spec"]["ports"][0]["targetPort"] == "http"
    (pdb,) = _by_kind(rendered, "PodDisruptionBudget")
    assert pdb["spec"]["selector"]["matchLabels"] == deploy["spec"]["selector"]["matchLabels"]


def test_config_wiring(rendered: list[Doc]) -> None:
    (cm,) = _by_kind(rendered, "ConfigMap")
    assert cm["data"]["FRAUD_MODEL_URI"] == "models:/customs-fraud-detector@champion"
    assert cm["data"]["MLFLOW_TRACKING_URI"].startswith("http://")
    for doc in rendered:
        spec = _pod_spec(doc)
        for c in (spec or {}).get("containers", []):
            assert {"configMapRef": {"name": cm["metadata"]["name"]}} in c["envFrom"]


def test_cronjob_commands_are_valid_cli_invocations(rendered: list[Doc]) -> None:
    parser = build_parser()
    triggers = set()
    pvc_names = {d["metadata"]["name"] for d in _by_kind(rendered, "PersistentVolumeClaim")}
    for cj in _by_kind(rendered, "CronJob"):
        assert cj["spec"]["concurrencyPolicy"] == "Forbid"
        spec = _pod_spec(cj)
        assert spec is not None and spec["restartPolicy"] == "Never"
        (c,) = spec["containers"]
        assert c["command"] == ["fraud-pipeline"]
        args = parser.parse_args(c["args"])
        assert args.command == "retrain"
        triggers.add(args.trigger)
        assert args.data.startswith("/data/")
        claims = {v["persistentVolumeClaim"]["claimName"] for v in spec["volumes"] if "persistentVolumeClaim" in v}
        assert claims <= pvc_names
    assert triggers == {"drift", "schedule"}


def test_openshift_route() -> None:
    docs = render(OPENSHIFT)
    (route,) = _by_kind(docs, "Route")
    (svc,) = _by_kind(docs, "Service")
    assert route["spec"]["to"]["name"] == svc["metadata"]["name"]
    assert route["spec"]["port"]["targetPort"] in {p["name"] for p in svc["spec"]["ports"]}
    assert route["spec"]["tls"]["termination"] == "edge"
    (cm,) = _by_kind(docs, "ConfigMap")
    assert cm["data"]["MLFLOW_TRACKING_URI"] == "http://mlflow.mlops.svc:5000"
    (deploy,) = _by_kind(docs, "Deployment")
    image = deploy["spec"]["template"]["spec"]["containers"][0]["image"]
    assert image.startswith("image-registry.openshift-image-registry.svc:5000/")


def test_schema_validation(rendered: list[Doc]) -> None:
    kv = pytest.importorskip("kubernetes_validate")
    for doc in rendered:
        if doc["apiVersion"].startswith("route.openshift.io"):
            continue  # OpenShift CRD, not in the upstream Kubernetes schema
        kv.validate(doc, kv.latest_version(), strict=True)
