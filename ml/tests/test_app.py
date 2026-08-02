from __future__ import annotations

import asyncio
import resource
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import anyio
import httpx
import pytest
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.types import Message, Scope

import piisser_ml.app as app_module
from piisser_ml.app import create_app, disable_core_dumps
from piisser_ml.domain import DetectedSpan
from piisser_ml.inference import InferenceEngine
from piisser_ml.settings import Settings


class StubEngine:
    def __init__(
        self,
        spans: tuple[DetectedSpan, ...] = (),
        failure: Exception | None = None,
    ) -> None:
        self.spans = spans
        self.failure = failure
        self.inputs: list[bytes] = []
        self.reserved = False

    def try_acquire(self) -> bool:
        if self.reserved:
            return False
        self.reserved = True
        return True

    def release(self) -> None:
        self.reserved = False

    def detect(self, text: bytes) -> tuple[DetectedSpan, ...]:
        self.inputs.append(text)
        if self.failure is not None:
            raise self.failure
        return self.spans

    def detect_reserved(self, text: bytes) -> tuple[DetectedSpan, ...]:
        return self.detect(text)


def make_settings(max_input_bytes: int = 1_048_576) -> Settings:
    return Settings(
        host="127.0.0.1",
        port=8091,
        max_input_bytes=max_input_bytes,
        confidence_threshold=0.80,
        artifact_dir="artifacts",
    )


def request_for(
    engine: StubEngine,
    method: str,
    path: str,
    *,
    content: bytes | None = None,
    headers: Mapping[str, str] | None = None,
    max_input_bytes: int = 1_048_576,
) -> httpx.Response:
    app = create_app(engine, make_settings(max_input_bytes))
    return asyncio.run(request_app(app, method, path, content=content, headers=headers))


async def request_app(
    app: Starlette,
    method: str,
    path: str,
    *,
    content: bytes | None = None,
    headers: Mapping[str, str] | None = None,
) -> httpx.Response:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://testserver",
    ) as client:
        return await client.request(
            method,
            path,
            content=content,
            headers=headers,
        )


def test_main_uses_configured_limit_for_service_and_engine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    configured_limit = 1_048_577
    settings = make_settings(max_input_bytes=configured_limit)
    response: httpx.Response | None = None

    class BoundaryEngine:
        def __init__(
            self,
            _: object,
            __: float,
            max_input_bytes: int = 1_048_576,
        ) -> None:
            self.max_input_bytes = max_input_bytes

        def detect(self, text: bytes) -> tuple[DetectedSpan, ...]:
            if len(text) > self.max_input_bytes:
                raise ValueError("input exceeds engine limit")
            return ()

        def try_acquire(self) -> bool:
            return True

        def release(self) -> None:
            return None

        def detect_reserved(self, text: bytes) -> tuple[DetectedSpan, ...]:
            return self.detect(text)

    def from_env(
        _: type[Settings],
        __: Mapping[str, str],
    ) -> Settings:
        return settings

    def run(app: Starlette, **_: Any) -> None:
        nonlocal response
        response = asyncio.run(
            request_app(
                app,
                "POST",
                "/infer",
                content=b"x" * configured_limit,
                headers={"content-type": "application/octet-stream"},
            )
        )

    monkeypatch.setattr(app_module, "disable_core_dumps", lambda: None)
    monkeypatch.setattr(app_module.Settings, "from_env", classmethod(from_env))
    monkeypatch.setattr(app_module, "load_artifact", lambda _: object())
    monkeypatch.setattr(app_module, "InferenceEngine", BoundaryEngine)
    monkeypatch.setattr(app_module.uvicorn, "run", run)

    app_module.main()

    assert response is not None
    assert response.status_code == 200


def test_engine_rejects_input_above_custom_limit() -> None:
    engine = InferenceEngine(
        object(),
        0.80,
        max_input_bytes=3,
    )

    with pytest.raises(ValueError, match="input limit"):
        engine.detect(b"xxxx")


@pytest.mark.parametrize("max_input_bytes", (0, -1))
def test_engine_rejects_non_positive_input_limit(max_input_bytes: int) -> None:
    with pytest.raises(ValueError, match="positive"):
        InferenceEngine(
            object(),
            0.80,
            max_input_bytes=max_input_bytes,
        )


@pytest.mark.parametrize("max_input_bytes", (True, 1.5, "1024"))
def test_engine_rejects_non_integer_input_limit(max_input_bytes: object) -> None:
    with pytest.raises(TypeError, match="integer"):
        InferenceEngine(
            object(),
            0.80,
            max_input_bytes=max_input_bytes,
        )


def test_health_remains_responsive_during_blocking_inference() -> None:
    class BlockingEngine:
        def __init__(self) -> None:
            self.started = threading.Event()
            self.unblock = threading.Event()
            self.reserved = False

        def try_acquire(self) -> bool:
            if self.reserved:
                return False
            self.reserved = True
            return True

        def release(self) -> None:
            self.reserved = False

        def detect(self, _: bytes) -> tuple[DetectedSpan, ...]:
            self.started.set()
            self.unblock.wait(3.0)
            return ()

        def detect_reserved(self, text: bytes) -> tuple[DetectedSpan, ...]:
            return self.detect(text)

    async def send() -> httpx.Response:
        engine = BlockingEngine()
        app = create_app(engine, make_settings())
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            release_timer = threading.Timer(2.0, engine.unblock.set)
            started_at = time.monotonic()
            release_timer.start()
            infer_task = asyncio.create_task(
                client.post(
                    "/infer",
                    content=b"Ada",
                    headers={"content-type": "application/octet-stream"},
                )
            )
            try:
                while not engine.started.is_set():
                    await asyncio.sleep(0)
                response = await client.get("/health/live")
                elapsed = time.monotonic() - started_at

                assert response.status_code == 200
                assert elapsed < 1.0
                assert not infer_task.done()
            finally:
                release_timer.cancel()
                engine.unblock.set()
                await infer_task
            return response

    asyncio.run(send())


def test_busy_response_precedes_saturated_thread_pool_release() -> None:
    class PoolBlockingEngine:
        def __init__(self) -> None:
            self.started = threading.Event()
            self.unblock = threading.Event()
            self.reserved = False

        def try_acquire(self) -> bool:
            if self.reserved:
                return False
            self.reserved = True
            return True

        def release(self) -> None:
            self.reserved = False

        def detect(self, _: bytes) -> tuple[DetectedSpan, ...]:
            self.started.set()
            self.unblock.wait(3.0)
            return ()

        def detect_reserved(self, text: bytes) -> tuple[DetectedSpan, ...]:
            return self.detect(text)

    async def send() -> None:
        engine = PoolBlockingEngine()
        app = create_app(engine, make_settings())
        limiter = anyio.to_thread.current_default_thread_limiter()
        previous_tokens = limiter.total_tokens
        limiter.total_tokens = 1
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            first_task = asyncio.create_task(
                client.post(
                    "/infer",
                    content=b"first",
                    headers={"content-type": "application/octet-stream"},
                )
            )
            while not engine.started.is_set():
                await asyncio.sleep(0)
            second_task = asyncio.create_task(
                client.post(
                    "/infer",
                    content=b"second",
                    headers={"content-type": "application/octet-stream"},
                )
            )
            try:
                second_response = await asyncio.wait_for(
                    asyncio.shield(second_task),
                    0.25,
                )
                assert second_response.status_code == 503
                assert second_response.json() == {"error": "inference busy"}
                assert not first_task.done()
            finally:
                engine.unblock.set()
                await first_task
                if not second_task.done():
                    await second_task
                limiter.total_tokens = previous_tokens

    asyncio.run(send())


def test_disable_core_dumps_sets_both_limits_to_zero() -> None:
    calls: list[tuple[int, tuple[int, int]]] = []

    disable_core_dumps(lambda limit, value: calls.append((limit, value)))

    assert calls == [(resource.RLIMIT_CORE, (0, 0))]


def test_disable_core_dumps_propagates_failure() -> None:
    def fail(_: int, __: tuple[int, int]) -> None:
        raise OSError("limit denied")

    with pytest.raises(OSError, match="limit denied"):
        disable_core_dumps(fail)


@pytest.mark.parametrize("path", ("/health/live", "/health/ready"))
def test_health_endpoint_is_available(path: str) -> None:
    response = request_for(StubEngine(), "GET", path)

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


@pytest.mark.parametrize(
    "content_type",
    (None, "text/plain", "application/json"),
)
def test_infer_requires_octet_stream(content_type: str | None) -> None:
    headers = {} if content_type is None else {"content-type": content_type}

    response = request_for(
        StubEngine(),
        "POST",
        "/infer",
        content=b"PRIVATE",
        headers=headers,
    )

    assert response.status_code == 415
    assert "PRIVATE" not in response.text


def test_infer_rejects_empty_input() -> None:
    engine = StubEngine()

    response = request_for(
        engine,
        "POST",
        "/infer",
        content=b"",
        headers={"content-type": "application/octet-stream"},
    )

    assert response.status_code == 400
    assert engine.inputs == []


def test_infer_accepts_input_at_configured_boundary() -> None:
    engine = StubEngine()
    content = b"x" * 1_048_576

    response = request_for(
        engine,
        "POST",
        "/infer",
        content=content,
        headers={"content-type": "application/octet-stream"},
    )

    assert response.status_code == 200
    assert len(engine.inputs) == 1
    assert len(engine.inputs[0]) == 1_048_576


def test_infer_rejects_input_above_configured_boundary() -> None:
    engine = StubEngine()

    response = request_for(
        engine,
        "POST",
        "/infer",
        content=b"x" * (1_048_576 + 1),
        headers={"content-type": "application/octet-stream"},
    )

    assert response.status_code == 413
    assert engine.inputs == []


def test_infer_stops_streaming_as_soon_as_limit_is_crossed() -> None:
    app = create_app(StubEngine(), make_settings(max_input_bytes=4))
    messages: list[Message] = [
        {"type": "http.request", "body": b"ABCD", "more_body": True},
        {"type": "http.request", "body": b"EPRIVATE", "more_body": True},
        {"type": "http.request", "body": b"UNREAD", "more_body": False},
    ]

    sent, receive_calls = run_request(app, messages)

    start = next(
        message for message in sent if message["type"] == "http.response.start"
    )
    assert start["status"] == 413
    assert receive_calls == 2


def test_infer_does_not_use_unbounded_body_helper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fail(_: Request) -> bytes:
        raise AssertionError("Request.body must not be called")

    monkeypatch.setattr(Request, "body", fail)

    response = request_for(
        StubEngine(),
        "POST",
        "/infer",
        content=b"Ada",
        headers={"content-type": "application/octet-stream"},
    )

    assert response.status_code == 200


def test_infer_rejects_unsupported_ascii_without_echoing_input() -> None:
    marker = b"PRIVATE-\xff"
    engine = StubEngine()

    response = request_for(
        engine,
        "POST",
        "/infer",
        content=marker,
        headers={"content-type": "application/octet-stream"},
    )

    assert response.status_code == 422
    assert engine.inputs == []
    assert "PRIVATE" not in response.text


def test_infer_accepts_complete_supported_ascii_set() -> None:
    content = b"\t\n\r" + bytes(range(0x20, 0x7F))
    engine = StubEngine()

    response = request_for(
        engine,
        "POST",
        "/infer",
        content=content,
        headers={"content-type": "application/octet-stream"},
    )

    assert response.status_code == 200
    assert engine.inputs == [content]


def test_infer_returns_generic_error_without_echoing_input() -> None:
    marker = b"PRIVATE"
    engine = StubEngine(failure=RuntimeError("PRIVATE model failure"))

    response = request_for(
        engine,
        "POST",
        "/infer",
        content=marker,
        headers={"content-type": "application/octet-stream"},
    )

    assert response.status_code == 500
    assert response.json() == {"error": "inference failed"}
    assert "PRIVATE" not in response.text


def test_infer_maps_input_complexity_to_generic_422() -> None:
    error_type = app_module.InputComplexityError
    engine = StubEngine(failure=error_type("PRIVATE request is too complex"))

    response = request_for(
        engine,
        "POST",
        "/infer",
        content=b"PRIVATE",
        headers={"content-type": "application/octet-stream"},
    )

    assert response.status_code == 422
    assert response.json() == {"error": "input too complex"}
    assert "PRIVATE" not in response.text


def test_infer_maps_output_complexity_to_generic_422() -> None:
    engine = StubEngine(
        failure=app_module.OutputComplexityError("PRIVATE output is too complex")
    )

    response = request_for(
        engine,
        "POST",
        "/infer",
        content=b"PRIVATE",
        headers={"content-type": "application/octet-stream"},
    )

    assert response.status_code == 422
    assert response.json() == {"error": "output too complex"}
    assert "PRIVATE" not in response.text


def test_infer_maps_busy_inference_to_generic_503() -> None:
    engine = StubEngine(failure=app_module.InferenceBusyError("PRIVATE busy"))

    response = request_for(
        engine,
        "POST",
        "/infer",
        content=b"PRIVATE",
        headers={"content-type": "application/octet-stream"},
    )

    assert response.status_code == 503
    assert response.json() == {"error": "inference busy"}
    assert "PRIVATE" not in response.text


def test_infer_returns_metadata_only() -> None:
    marker = b"PRIVATE Ada Lovelace"
    engine = StubEngine((DetectedSpan("person", 8, 20, 0.99),))

    response = request_for(
        engine,
        "POST",
        "/infer",
        content=marker,
        headers={"content-type": "application/octet-stream"},
    )

    assert response.status_code == 200
    assert response.json() == {
        "entities": [
            {
                "sub_type": "person",
                "start": 8,
                "end": 20,
                "confidence": 0.99,
            }
        ]
    }
    assert "PRIVATE" not in response.text


@pytest.mark.parametrize(
    ("engine", "content", "max_input_bytes", "expected_status"),
    (
        (StubEngine(), b"PRIVATE", 1_048_576, 200),
        (StubEngine(), b"", 1_048_576, 400),
        (StubEngine(), b"PRIVATE", 3, 413),
        (StubEngine(), b"\xff", 1_048_576, 422),
        (
            StubEngine(failure=RuntimeError("failed")),
            b"PRIVATE",
            1_048_576,
            500,
        ),
        (
            StubEngine(failure=app_module.OutputComplexityError("failed")),
            b"PRIVATE",
            1_048_576,
            422,
        ),
        (
            StubEngine(failure=app_module.InferenceBusyError("busy")),
            b"PRIVATE",
            1_048_576,
            503,
        ),
    ),
)
def test_infer_clears_request_bytearray_on_every_exit_path(
    monkeypatch: pytest.MonkeyPatch,
    engine: StubEngine,
    content: bytes,
    max_input_bytes: int,
    expected_status: int,
) -> None:
    buffers: list[bytearray] = []
    cleared: list[bytearray] = []

    class TrackingBytearray(bytearray):
        def __init__(self, source: bytes = b"") -> None:
            super().__init__(source)
            buffers.append(self)

        def __setitem__(self, key: object, value: object) -> None:
            if key == slice(None, None, None):
                cleared.append(self)
            super().__setitem__(key, value)

    monkeypatch.setattr(
        app_module,
        "bytearray",
        TrackingBytearray,
        raising=False,
    )

    response = request_for(
        engine,
        "POST",
        "/infer",
        content=content,
        headers={"content-type": "application/octet-stream"},
        max_input_bytes=max_input_bytes,
    )

    assert response.status_code == expected_status
    assert len(buffers) == 1
    assert cleared == buffers
    assert buffers[0] == bytes(len(buffers[0]))
    assert engine.reserved is False


def test_main_loads_artifact_before_serving_on_validated_host(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    settings = Settings(
        host="::1",
        port=9001,
        max_input_bytes=321,
        confidence_threshold=0.91,
        artifact_dir=str(tmp_path),
    )
    artifact = object()
    engine = StubEngine()
    server_app = object()
    events: list[str] = []
    run_arguments: dict[str, Any] = {}

    def from_env(
        _: type[Settings],
        environ: Mapping[str, str],
    ) -> Settings:
        assert environ is app_module.os.environ
        events.append("settings")
        return settings

    def load(path: Path) -> object:
        assert path == tmp_path
        events.append("artifact")
        return artifact

    def build_engine(
        loaded: object,
        threshold: float,
        max_input_bytes: int,
    ) -> StubEngine:
        assert loaded is artifact
        assert threshold == 0.91
        assert max_input_bytes == 321
        events.append("engine")
        return engine

    def build_app(received_engine: StubEngine, received_settings: Settings) -> object:
        assert received_engine is engine
        assert received_settings is settings
        events.append("app")
        return server_app

    def run(received_app: object, **kwargs: Any) -> None:
        assert received_app is server_app
        events.append("serve")
        run_arguments.update(kwargs)

    monkeypatch.setattr(
        app_module,
        "disable_core_dumps",
        lambda: events.append("core"),
    )
    monkeypatch.setattr(app_module.Settings, "from_env", classmethod(from_env))
    monkeypatch.setattr(app_module, "load_artifact", load)
    monkeypatch.setattr(app_module, "InferenceEngine", build_engine)
    monkeypatch.setattr(app_module, "create_app", build_app)
    monkeypatch.setattr(app_module.uvicorn, "run", run)

    app_module.main()

    assert events == ["core", "settings", "artifact", "engine", "app", "serve"]
    assert run_arguments == {
        "host": "::1",
        "port": 9001,
        "access_log": False,
        "log_level": "warning",
    }


def test_main_stops_when_core_dumps_cannot_be_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail() -> None:
        raise OSError("limit denied")

    def unexpected(_: type[Settings], __: Mapping[str, str]) -> Settings:
        raise AssertionError("settings must not be parsed")

    monkeypatch.setattr(app_module, "disable_core_dumps", fail)
    monkeypatch.setattr(app_module.Settings, "from_env", classmethod(unexpected))

    with pytest.raises(OSError, match="limit denied"):
        app_module.main()


def run_request(
    app: Starlette,
    messages: list[Message],
) -> tuple[list[Message], int]:
    async def invoke() -> tuple[list[Message], int]:
        sent: list[Message] = []
        receive_calls = 0
        scope: Scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "server": ("127.0.0.1", 8091),
            "client": ("127.0.0.1", 12345),
            "scheme": "http",
            "method": "POST",
            "root_path": "",
            "path": "/infer",
            "raw_path": b"/infer",
            "query_string": b"",
            "headers": [(b"content-type", b"application/octet-stream")],
        }

        async def receive() -> Message:
            nonlocal receive_calls
            message = messages[receive_calls]
            receive_calls += 1
            return message

        async def send(message: Message) -> None:
            sent.append(message)

        await app(scope, receive, send)
        return sent, receive_calls

    return asyncio.run(invoke())
