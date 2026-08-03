#!/usr/bin/env python3
from __future__ import annotations

import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CHART = ROOT / "deploy" / "helm" / "piisser"
API_PATTERNS = ROOT / "api" / "internal" / "patterns" / "default.json"
CHART_PATTERNS = CHART / "files" / "patterns.json"


def _render() -> list[dict]:
    result = subprocess.run(
        [
            "helm",
            "template",
            "test",
            str(CHART),
            "--set",
            "hmac.existingSecret=piisser-hmac",
            "--set",
            "ingress.enabled=true",
            "--set",
            "route.enabled=true",
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return [doc for doc in yaml.safe_load_all(result.stdout) if doc]


def _container_ports(container: dict) -> list[int]:
    return [int(p["containerPort"]) for p in container.get("ports") or []]


def _assert_security_context(container: dict, name: str) -> None:
    ctx = container.get("securityContext") or {}
    assert ctx.get("runAsNonRoot") is True, f"{name} must set runAsNonRoot"
    assert ctx.get("readOnlyRootFilesystem") is True, (
        f"{name} must set readOnlyRootFilesystem"
    )
    assert ctx.get("allowPrivilegeEscalation") is False, (
        f"{name} must disallow privilege escalation"
    )
    drop = ((ctx.get("capabilities") or {}).get("drop")) or []
    assert "ALL" in drop, f"{name} must drop ALL capabilities"
    assert "runAsUser" not in ctx, f"{name} must not set runAsUser"


def _mount(container: dict, path: str) -> dict:
    for mount in container.get("volumeMounts") or []:
        if mount.get("mountPath") == path:
            return mount
    raise AssertionError(f"missing volume mount {path}")


def _probe_paths(container: dict) -> dict[str, tuple[str, int]]:
    out: dict[str, tuple[str, int]] = {}
    for kind in ("startupProbe", "livenessProbe", "readinessProbe"):
        probe = container.get(kind) or {}
        http = probe.get("httpGet") or {}
        assert http.get("path"), f"{container['name']} {kind} path required"
        assert http.get("port") is not None, f"{container['name']} {kind} port required"
        out[kind] = (str(http["path"]), int(http["port"]))
    return out


def main() -> None:
    assert CHART.is_dir(), "Helm chart directory is required"
    assert API_PATTERNS.is_file(), "API default patterns are required"
    assert CHART_PATTERNS.is_file(), "chart patterns.json is required"
    assert API_PATTERNS.read_bytes() == CHART_PATTERNS.read_bytes(), (
        "chart patterns.json must be byte-identical to api/internal/patterns/default.json"
    )

    docs = _render()
    by_kind: dict[str, list[dict]] = {}
    for doc in docs:
        by_kind.setdefault(doc["kind"], []).append(doc)

    deployments = by_kind.get("Deployment") or []
    assert len(deployments) == 1, "exactly one Deployment expected"
    containers = deployments[0]["spec"]["template"]["spec"]["containers"]
    names = [c["name"] for c in containers]
    assert set(names) == {"api", "ml"}, f"expected api and ml containers, got {names}"
    assert len(containers) == 2

    api = next(c for c in containers if c["name"] == "api")
    ml = next(c for c in containers if c["name"] == "ml")

    assert _container_ports(api) == [8080], "only API declares port 8080"
    assert not _container_ports(ml), "ML must declare no public port"

    for container in containers:
        _assert_security_context(container, container["name"])

    pod_ctx = deployments[0]["spec"]["template"]["spec"].get("securityContext") or {}
    assert (pod_ctx.get("seccompProfile") or {}).get("type") == "RuntimeDefault"

    volumes = deployments[0]["spec"]["template"]["spec"].get("volumes") or []
    for volume in volumes:
        assert "emptyDir" not in volume, f"writable emptyDir forbidden: {volume}"
        assert "hostPath" not in volume, f"hostPath forbidden: {volume}"

    for container in containers:
        for mount in container.get("volumeMounts") or []:
            assert mount.get("readOnly") is True, (
                f"{container['name']} mount must be read-only: {mount}"
            )

    hmac_mount = _mount(api, "/run/secrets/piisser/hmac-key.b64")
    patterns_mount = _mount(api, "/etc/piisser/patterns.json")
    assert hmac_mount.get("readOnly") is True
    assert patterns_mount.get("readOnly") is True

    api_env = {e["name"]: e["value"] for e in api.get("env") or [] if "value" in e}
    ml_env = {e["name"]: e["value"] for e in ml.get("env") or [] if "value" in e}
    assert api_env.get("PIISSER_INFERENCE_URL") == "http://127.0.0.1:8091"
    assert api_env.get("PIISSER_HMAC_KEY_FILE") == "/run/secrets/piisser/hmac-key.b64"
    assert api_env.get("PIISSER_PATTERNS_FILE") == "/etc/piisser/patterns.json"
    assert api_env.get("PIISSER_MAX_IMAGE_BYTES") == "10485760"
    assert api_env.get("PIISSER_OCR_TIMEOUT") == "10s"
    assert api_env.get("PIISSER_TESSERACT_BIN") == "/usr/bin/tesseract"
    assert api_env.get("PIISSER_TESSDATA_DIR") == "/usr/share/tesseract-ocr/5/tessdata"
    assert ml_env.get("PIISSER_ML_HOST") == "127.0.0.1"

    api_probes = _probe_paths(api)
    assert api_probes["livenessProbe"] == ("/health/live", 8080)
    assert api_probes["readinessProbe"] == ("/health/ready", 8080)
    assert api_probes["startupProbe"][0] in {"/health/live", "/health/ready"}
    assert api_probes["startupProbe"][1] == 8080

    ml_probes = _probe_paths(ml)
    assert ml_probes["livenessProbe"] == ("/health/live", 8091)
    assert ml_probes["readinessProbe"] == ("/health/ready", 8091)
    assert ml_probes["startupProbe"][0] in {"/health/live", "/health/ready"}
    assert ml_probes["startupProbe"][1] == 8091

    services = by_kind.get("Service") or []
    assert len(services) == 1
    ports = services[0]["spec"]["ports"]
    assert len(ports) == 1
    assert int(ports[0]["port"]) == 8080
    assert int(ports[0].get("targetPort", ports[0]["port"])) == 8080
    assert "8091" not in str(services[0])

    policies = by_kind.get("NetworkPolicy") or []
    assert len(policies) == 1
    ingress = policies[0]["spec"].get("ingress") or []
    allowed_ports: list[int] = []
    for rule in ingress:
        for port in rule.get("ports") or []:
            assert port.get("protocol", "TCP") == "TCP"
            allowed_ports.append(int(port["port"]))
    assert allowed_ports == [8080], f"NetworkPolicy must allow only 8080, got {allowed_ports}"

    service_name = services[0]["metadata"]["name"]

    ingresses = by_kind.get("Ingress") or []
    assert len(ingresses) == 1
    backend = ingresses[0]["spec"]["rules"][0]["http"]["paths"][0]["backend"]
    assert backend["service"]["name"] == service_name
    assert int(backend["service"]["port"]["number"]) == 8080
    assert "8091" not in str(ingresses[0])

    routes = by_kind.get("Route") or []
    assert len(routes) == 1
    assert routes[0]["spec"]["to"]["name"] == service_name
    assert int(routes[0]["spec"]["port"]["targetPort"]) == 8080
    assert "8091" not in str(routes[0])

    for secret in by_kind.get("Secret") or []:
        data = secret.get("data") or {}
        string_data = secret.get("stringData") or {}
        assert not data and not string_data, (
            "rendered Secret must not contain key material"
        )


if __name__ == "__main__":
    main()
