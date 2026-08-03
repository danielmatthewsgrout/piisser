FROM python:3.13-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.9.5 /uv /bin/uv
WORKDIR /build
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0 \
    UV_PROJECT_ENVIRONMENT=/opt/venv
COPY ml/pyproject.toml ml/uv.lock ml/README.md ./
COPY ml/src ./src
RUN uv sync --frozen --no-dev --no-editable

FROM python:3.13-slim
COPY --from=build /opt/venv /opt/venv
COPY ml/artifacts /opt/piisser/artifacts
ENV PATH="/opt/venv/bin:$PATH" \
    HOME="/nonexistent" \
    PYTHONDONTWRITEBYTECODE="1" \
    PYTHONUNBUFFERED="1" \
    TF_CPP_MIN_LOG_LEVEL="2" \
    PIISSER_MODEL_DIR="/opt/piisser/artifacts"
USER 65532:65532
ENTRYPOINT ["piisser-ml"]
