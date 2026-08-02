import os
import resource
from collections.abc import Callable
from pathlib import Path

import uvicorn
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from piisser_ml.artifacts import load_artifact
from piisser_ml.errors import (
    InferenceBusyError,
    InputComplexityError,
    OutputComplexityError,
)
from piisser_ml.inference import InferenceEngine
from piisser_ml.settings import Settings

_CONTENT_TYPE = "application/octet-stream"
_SUPPORTED_CONTROLS = frozenset((0x09, 0x0A, 0x0D))


def disable_core_dumps(
    set_limit: Callable[[int, tuple[int, int]], None] = resource.setrlimit,
) -> None:
    set_limit(resource.RLIMIT_CORE, (0, 0))


def create_app(engine: InferenceEngine, settings: Settings) -> Starlette:
    async def health(_: Request) -> JSONResponse:
        return JSONResponse({"status": "ok"})

    async def infer(request: Request) -> JSONResponse:
        content_type = request.headers.get("content-type", "").partition(";")[0]
        if content_type.strip().lower() != _CONTENT_TYPE:
            return JSONResponse(
                {"error": "unsupported media type"},
                status_code=415,
            )

        content = bytearray()
        try:
            async for chunk in request.stream():
                if len(content) + len(chunk) > settings.max_input_bytes:
                    return JSONResponse(
                        {"error": "request body too large"},
                        status_code=413,
                    )
                content.extend(chunk)

            if not content:
                return JSONResponse(
                    {"error": "request body is empty"},
                    status_code=400,
                )
            if any(
                value not in _SUPPORTED_CONTROLS and not 0x20 <= value <= 0x7E
                for value in content
            ):
                return JSONResponse(
                    {"error": "unsupported ASCII input"},
                    status_code=422,
                )

            if not engine.try_acquire():
                return JSONResponse(
                    {"error": "inference busy"},
                    status_code=503,
                )
            try:
                try:
                    spans = await run_in_threadpool(
                        engine.detect_reserved,
                        bytes(content),
                    )
                except InputComplexityError:
                    return JSONResponse(
                        {"error": "input too complex"},
                        status_code=422,
                    )
                except OutputComplexityError:
                    return JSONResponse(
                        {"error": "output too complex"},
                        status_code=422,
                    )
                except InferenceBusyError:
                    return JSONResponse(
                        {"error": "inference busy"},
                        status_code=503,
                    )
                except Exception:  # noqa: BLE001
                    return JSONResponse(
                        {"error": "inference failed"},
                        status_code=500,
                    )
            finally:
                engine.release()

            return JSONResponse(
                {
                    "entities": [
                        {
                            "sub_type": span.sub_type,
                            "start": span.start,
                            "end": span.end,
                            "confidence": span.confidence,
                        }
                        for span in spans
                    ]
                }
            )
        finally:
            content[:] = bytes(len(content))

    return Starlette(
        routes=[
            Route("/health/live", health, methods=["GET"]),
            Route("/health/ready", health, methods=["GET"]),
            Route("/infer", infer, methods=["POST"]),
        ]
    )


def main() -> None:
    disable_core_dumps()
    settings = Settings.from_env(os.environ)
    artifact = load_artifact(Path(settings.artifact_dir))
    engine = InferenceEngine(
        artifact,
        settings.confidence_threshold,
        settings.max_input_bytes,
    )
    uvicorn.run(
        create_app(engine, settings),
        host=settings.host,
        port=settings.port,
        access_log=False,
        log_level="warning",
    )
