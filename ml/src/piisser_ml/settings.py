from collections.abc import Mapping
from dataclasses import dataclass
from ipaddress import ip_address


@dataclass(frozen=True, slots=True)
class Settings:
    host: str
    port: int
    max_input_bytes: int
    confidence_threshold: float
    artifact_dir: str

    @classmethod
    def from_env(cls, environ: Mapping[str, str]) -> "Settings":
        host = environ.get("PIISSER_ML_HOST", "127.0.0.1")
        if not ip_address(host).is_loopback:
            raise ValueError("PIISSER_ML_HOST must be a loopback address")
        port = int(environ.get("PIISSER_ML_PORT", "8091"))
        max_input_bytes = int(environ.get("PIISSER_MAX_INPUT_BYTES", "1048576"))
        confidence_threshold = float(environ.get("PIISSER_MODEL_CONFIDENCE", "0.80"))
        if not 1 <= port <= 65535:
            raise ValueError("PIISSER_ML_PORT must be between 1 and 65535")
        if max_input_bytes <= 0:
            raise ValueError("PIISSER_MAX_INPUT_BYTES must be positive")
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("PIISSER_MODEL_CONFIDENCE must be between 0 and 1")
        return cls(
            host=host,
            port=port,
            max_input_bytes=max_input_bytes,
            confidence_threshold=confidence_threshold,
            artifact_dir=environ.get("PIISSER_MODEL_DIR", "artifacts"),
        )
