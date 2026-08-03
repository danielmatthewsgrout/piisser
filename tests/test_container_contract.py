#!/usr/bin/env python3
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMPOSE_FILE = ROOT / "docker-compose.yml"
API_DOCKERFILE = ROOT / "deploy" / "docker" / "api.Dockerfile"
ML_DOCKERFILE = ROOT / "deploy" / "docker" / "ml.Dockerfile"
DEV_HMAC_KEY = ROOT / "deploy" / "docker" / "dev-hmac-key.b64"

INSTALLER_RE = re.compile(
    r"\b(apt-get|apt|apk|yum|dnf|microdnf|pip(?:3)?|conda)\b",
    re.IGNORECASE,
)
REMOTE_MODEL_RE = re.compile(
    r"(huggingface\.co|tfhub\.dev|storage\.googleapis\.com/.+\.zip|"
    r"download\.tensorflow\.org|s3://|gs://)",
    re.IGNORECASE,
)
USER_RE = re.compile(r"^\s*USER\s+\S+", re.MULTILINE | re.IGNORECASE)


def _compose_config() -> dict:
    result = subprocess.run(
        ["docker", "compose", "config", "--format", "json"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(result.stdout)


def _compose_config_yaml() -> str:
    result = subprocess.run(
        ["docker", "compose", "config"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout


def _assert_core_ulimit_zero(config_yaml: str) -> None:
    matches = re.findall(
        r"ulimits:\n\s+core:\n\s+soft: 0\n\s+hard: 0",
        config_yaml,
    )
    assert len(matches) >= 2, "api and ml must set core ulimit soft/hard to 0"


def _assert_no_writable_volumes(service: dict, name: str) -> None:
    for volume in service.get("volumes") or []:
        if isinstance(volume, str):
            assert volume.endswith(":ro") or ":ro:" in volume, (
                f"{name} volume must be read-only: {volume}"
            )
            continue
        assert isinstance(volume, dict), f"{name} unexpected volume: {volume!r}"
        mode = str(volume.get("mode") or volume.get("read_only") or "")
        if volume.get("read_only") is True:
            continue
        assert mode in {"ro", "true"}, f"{name} volume must be read-only: {volume}"


def _assert_no_published_8091(service: dict, name: str) -> None:
    for port in service.get("ports") or []:
        published = str(port.get("published", ""))
        target = int(port.get("target", -1))
        assert published != "8091", f"{name} must not publish 8091"
        assert target != 8091, f"{name} must not target 8091"


def _assert_dockerfile_hardened(path: Path, *, allow_runtime_packages: bool = False) -> None:
    text = path.read_text(encoding="utf-8")
    assert USER_RE.search(text), f"{path} must set a non-root USER"
    assert "curl" not in text.lower(), f"{path} must not use curl"
    runtime = text
    if "FROM" in text:
        stages = re.split(r"(?i)^\s*FROM\s+", text, flags=re.MULTILINE)
        if len(stages) > 2:
            runtime = "FROM " + stages[-1]
    if not allow_runtime_packages:
        assert not INSTALLER_RE.search(runtime), (
            f"{path} runtime stage must not run a package installer"
        )
    assert not REMOTE_MODEL_RE.search(text), (
        f"{path} must not fetch a remote model URL"
    )


def _assert_api_ocr_runtime() -> None:
    text = API_DOCKERFILE.read_text(encoding="utf-8")
    assert "FROM debian:bookworm-slim" in text
    assert "tesseract-ocr" in text
    assert "tesseract-ocr-eng" in text
    assert "RUN test -f /usr/share/tesseract-ocr/5/tessdata/eng.traineddata" in text
    assert "PIISSER_TESSERACT_BIN=/usr/bin/tesseract" in text
    assert "PIISSER_TESSDATA_DIR=/usr/share/tesseract-ocr/5/tessdata" in text


def main() -> None:
    assert COMPOSE_FILE.is_file(), "docker-compose.yml is required"
    assert API_DOCKERFILE.is_file(), "api.Dockerfile is required"
    assert ML_DOCKERFILE.is_file(), "ml.Dockerfile is required"
    assert DEV_HMAC_KEY.is_file(), "dev-hmac-key.b64 is required"

    config = _compose_config()
    services = config["services"]
    assert set(services) == {"api", "ml"}

    assert services["api"]["read_only"] is True
    assert services["ml"]["read_only"] is True
    assert services["api"]["cap_drop"] == ["ALL"]
    assert services["ml"]["cap_drop"] == ["ALL"]
    assert services["api"]["security_opt"] == ["no-new-privileges:true"]
    assert services["ml"]["security_opt"] == ["no-new-privileges:true"]
    assert services["api"]["network_mode"] == "service:ml"
    assert "ports" not in services["api"]
    assert services["ml"]["ports"][0]["published"] == "8080"
    assert services["ml"]["ports"][0]["target"] == 8080
    assert services["ml"]["environment"]["PIISSER_ML_HOST"] == "127.0.0.1"
    assert services["api"]["environment"]["PIISSER_INFERENCE_URL"] == (
        "http://127.0.0.1:8091"
    )

    assert services["api"]["image"] == "piisser-api:local"
    assert services["ml"]["image"] == "piisser-ml:local"

    _assert_core_ulimit_zero(_compose_config_yaml())
    _assert_no_published_8091(services["api"], "api")
    _assert_no_published_8091(services["ml"], "ml")
    _assert_no_writable_volumes(services["api"], "api")
    _assert_no_writable_volumes(services["ml"], "ml")

    _assert_dockerfile_hardened(API_DOCKERFILE, allow_runtime_packages=True)
    _assert_dockerfile_hardened(ML_DOCKERFILE)
    _assert_api_ocr_runtime()


if __name__ == "__main__":
    main()
