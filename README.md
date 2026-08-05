# PiiSSER

PiiSSER (PII, Sensitive, and Secret Entity Recognition) accepts bounded ASCII text and
returns byte ranges for personal information, secrets, and profanity. It never returns
matched values.

Each deployment runs two containers: a Go API gateway on port 8080 and a private
TensorFlow sidecar bound to loopback (`127.0.0.1:8091`). Regex rules, a
fine-tuned BERT Small model, and a word-list profanity detector run in the gateway
merge path.

**Model PII subtypes:** `person`, `address`, `email`, `phone`, `ip_address`,
`payment_card`, `ssn`, `date_of_birth`, `passport`, `drivers_license`, `iban`,
`username`, and `url`.

**Regex also covers:** `email`, `phone`, `ip_address`, `payment_card`, and
`api_secret` (`type: secret`). Validated regex spans win on overlap with the
model. See
[docs/superpowers/specs/2026-08-03-faker-kitchen-sink-pii-design.md](docs/superpowers/specs/2026-08-03-faker-kitchen-sink-pii-design.md).

**Profanity:** `type: profanity` with severity subtypes `mild`, `strong`, and `slur`.
Uses a checked-in word list with separator/leet normalization and small edit-distance
matching. See
[docs/superpowers/specs/2026-08-05-profanity-detection-design.md](docs/superpowers/specs/2026-08-05-profanity-detection-design.md).

Every detected entity includes `confidence` in `[0.0, 1.0]`.

The gateway also accepts images at `POST /api/v1/find/image` (PNG, JPEG, WebP):
English Tesseract OCR runs in-process, then the same detection pipeline runs on
the OCR text. Responses use image-space boxes and digests — never OCR plaintext
or matched values. See
[docs/superpowers/specs/2026-08-03-find-image-ocr-design.md](docs/superpowers/specs/2026-08-03-find-image-ocr-design.md).

## Data handling

PiiSSER does not intentionally persist, cache, log, return, or reuse request content.
Request data stays in memory only for the duration of processing. Neither service writes
request bodies to disk, environment variables, or command arguments.

**Physical-memory erasure limitation:** The gateway overwrites mutable request buffers
when practical, but Python strings, TensorFlow tensors, allocator copies, garbage
collectors, the kernel, and the host can retain memory after a request ends. PiiSSER
cannot promise immediate physical erasure of every byte. Operators who require that
threat model must also disable node swap and crash capture and control host-level memory
inspection. See [docs/superpowers/specs/2026-08-02-piisser-platform-design.md](docs/superpowers/specs/2026-08-02-piisser-platform-design.md)
for the full data-handling boundary.

## Prerequisites

- Go 1.26.5
- Python 3.13 and [uv](https://docs.astral.sh/uv/)
- Docker with Compose
- Helm 4 (for chart checks and cluster installs)
- [Git LFS](https://git-lfs.com/) (release model weights under `ml/artifacts/model/`)

## Setup

```bash
git lfs install
git lfs pull
cd ml && uv sync
cd ../api && go mod download
```

## Model training and metrics

Train a candidate model into `ml/artifacts.next` (the checked-in `ml/artifacts`
directory is not overwritten):

```bash
make model
```

This runs `uv run piisser-train --output artifacts.next --seed 20260802`. Training
uses deterministic synthetic data only; example text is generated in memory and never
written to disk.

Validate the checked-in release artifact:

```bash
make model-check
```

The release gate (enforced by `piisser_ml.metrics.gate_metrics`) requires on the held-out
synthetic test set:

| Metric | Minimum |
| --- | --- |
| Macro precision | 0.90 |
| Macro recall | 0.85 |
| Macro F1 | 0.88 |
| Per-entity precision (each model subtype) | 0.80 |
| Per-entity recall (each model subtype) | 0.80 |

Metrics use exact span and subtype matches. These numbers show the pipeline can learn
its synthetic task; they do not measure performance on real-world personal data. See
[ml/artifacts/model-card.md](ml/artifacts/model-card.md) for the checked-in model's
training settings, evaluation results, and known limitations.

Training generates examples with the Faker library (`en_US`) embedded in document
templates and free prose. The training code targets artifact `schema_version` 3 for
the kitchen-sink tag set. Confirm the checked-in
[ml/artifacts/manifest.json](ml/artifacts/manifest.json) before promoting a new
release model.

## Docker Compose

Start the local stack (builds images, exposes only port 8080):

```bash
make compose-up
```

Wait for readiness:

```bash
curl -sf http://127.0.0.1:8080/health/ready
```

Submit ASCII text (exactly one multipart part named `input`):

```bash
printf 'Contact ada@example.com for details.' |
  curl --silent --show-error --fail-with-body \
    --form 'input=<-' \
    http://127.0.0.1:8080/api/v1/find/ascii
```

Submit an image for OCR then detection:

```bash
curl --silent --show-error --fail-with-body \
  --form 'input=@./sample.png;type=image/png' \
  http://127.0.0.1:8080/api/v1/find/image
```

Stop the stack:

```bash
make compose-down
```

Compose mounts `deploy/docker/dev-hmac-key.b64` at
`/run/secrets/piisser/hmac-key.b64`. **This development key is public test material
checked into the repository. Never use it outside local development.**

## HMAC key

Production requires a base64-encoded key of at least 32 random bytes:

```bash
openssl rand -base64 32 > hmac-key.b64
```

Mount the file at `/run/secrets/piisser/hmac-key.b64` and set `PIISSER_HMAC_KEY_FILE`
to that path. Rotating the key changes subsequent `input_hash` and `entity_hash` values.

## API

| Endpoint | Purpose |
| --- | --- |
| `POST /api/v1/find/ascii` | Detect PII/secrets in ASCII text (byte offsets) |
| `POST /api/v1/find/image` | OCR an image, then detect PII/secrets (image boxes) |

Swagger UI: `/api/v1/docs`. OpenAPI document: `/api/v1/openapi.json`.

### `POST /api/v1/find/ascii`

| Item | Value |
| --- | --- |
| Request | `multipart/form-data` with exactly one part named `input` |
| Part content types | `text/plain`, `application/octet-stream`, or omitted |
| Max input size | 1 MiB (1,048,576 bytes) default |
| Multipart overhead | 64 KiB (65,536 bytes) added to body limit |
| Accepted bytes | Tab, line feed, carriage return, and `0x20`–`0x7e` |
| Offsets | Zero-based, half-open byte ranges (`start` inclusive, `end` exclusive) |
| Entity order | Sorted by `start`, then `end`, then `sub_type` |
| Digests | Lowercase 64-character HMAC-SHA-256 hex (`input_hash`, `entity_hash`) |

Example response:

```json
{
  "input_hash": "9fc40c9c0dfcae81d89d8f23f56ca240d8f284920887d087822aa623f5608bdf",
  "bytes_processed": 24,
  "elapsed_time_ms": 12,
  "detected_entities": [
    {
      "type": "pii",
      "sub_type": "email",
      "start": 8,
      "end": 24,
      "entity_hash": "c61a5cf20f65f4fcff145d3f6db9d51a9d72f0548e747609d863f31ef9212954",
      "confidence": 1.0
    }
  ]
}
```

### `POST /api/v1/find/image`

| Item | Value |
| --- | --- |
| Request | `multipart/form-data` with exactly one part named `input` |
| Part content types | `image/png`, `image/jpeg`, `image/webp`, or omitted when magic sniff matches |
| Max image size | 10 MiB (10,485,760 bytes) default |
| OCR | English Tesseract CLI in the API process (stdin image; no temp file) |
| Detection | Same regex + model merge as ascii find, on OCR ASCII text |
| Digests | `ocr_hash` (HMAC of OCR text) and per-entity `entity_hash` |
| Geometry | `box` with integer `x`, `y`, `width`, `height` (image top-left origin) |
| Privacy | Never returns OCR plaintext or matched entity values |

Entities without overlapping OCR word boxes are omitted from the image response.
There are no `start`/`end` fields on image entities; location is the `box` only.

Example response:

```json
{
  "ocr_hash": "9fc40c9c0dfcae81d89d8f23f56ca240d8f284920887d087822aa623f5608bdf",
  "bytes_processed": 24,
  "elapsed_time_ms": 45,
  "detected_entities": [
    {
      "type": "pii",
      "sub_type": "email",
      "entity_hash": "c61a5cf20f65f4fcff145d3f6db9d51a9d72f0548e747609d863f31ef9212954",
      "confidence": 1.0,
      "box": { "x": 10, "y": 20, "width": 120, "height": 18 }
    }
  ]
}
```

### Errors

All errors use `application/problem+json` and never quote submitted content.

| Status | Condition |
| --- | --- |
| `400` | Empty input, missing part, extra part, or malformed multipart body |
| `413` | Input, image, OCR text, or complete multipart body exceeds configured limits |
| `415` | Unsupported request or part content type |
| `422` | ASCII find input or OCR text contains a byte outside the accepted ASCII set |
| `429` | Rate limit or concurrency limit reached |
| `502` | Sidecar returns an invalid response |
| `503` | Inference unavailable, or OCR binary missing / hard failure |
| `504` | Inference or OCR exceeds its deadline |

## Kubernetes and OpenShift

Create a Secret with the HMAC key before installing the chart. The chart does not
generate key material.

```bash
kubectl create secret generic piisser-hmac \
  --from-file=hmac-key.b64=./hmac-key.b64
```

Install (set image repositories to your registry as needed):

```bash
helm install piisser deploy/helm/piisser \
  --set hmac.existingSecret=piisser-hmac \
  --set api.image.repository=<registry>/piisser-api \
  --set api.image.tag=0.1.0 \
  --set ml.image.repository=<registry>/piisser-ml \
  --set ml.image.tag=0.1.0
```

Optional Ingress:

```bash
helm upgrade piisser deploy/helm/piisser \
  --reuse-values \
  --set ingress.enabled=true \
  --set ingress.hosts[0].host=piisser.example.com
```

OpenShift Route (edge TLS, insecure traffic redirected):

```bash
helm upgrade piisser deploy/helm/piisser \
  --reuse-values \
  --set route.enabled=true \
  --set route.host=piisser.apps.example.com
```

The pod runs both containers with read-only root filesystems. Image OCR feeds
Tesseract via stdin so the API needs no writable scratch volume. Only port 8080 is
exposed through the Service, Ingress, or Route. The ML sidecar binds to loopback only.

## Configuration

### API gateway (`PIISSER_*`)

| Variable | Default | Description |
| --- | --- | --- |
| `PIISSER_LISTEN_ADDRESS` | `:8080` | HTTP listen address |
| `PIISSER_INFERENCE_URL` | `http://127.0.0.1:8091` | Loopback sidecar URL (must be `http` on loopback) |
| `PIISSER_PATTERNS_FILE` | embedded default | Path to regex rules JSON (optional) |
| `PIISSER_PROFANITY_LIST` | embedded default | Path to profanity word-list JSON (optional; missing file disables list) |
| `PIISSER_PROFANITY_MIN_CONFIDENCE` | `0.70` | Minimum confidence to emit a fuzzy profanity match |
| `PIISSER_HMAC_KEY_FILE` | *(required)* | Path to base64 HMAC key file |
| `PIISSER_MAX_INPUT_BYTES` | `1048576` | Maximum ASCII / OCR-text size in bytes |
| `PIISSER_MAX_IMAGE_BYTES` | `10485760` | Maximum image part size for `/find/image` |
| `PIISSER_MULTIPART_OVERHEAD_BYTES` | `65536` | Extra bytes allowed for multipart framing |
| `PIISSER_INFERENCE_TIMEOUT` | `5s` | Sidecar call deadline |
| `PIISSER_OCR_TIMEOUT` | `10s` | Tesseract OCR subprocess deadline |
| `PIISSER_TESSERACT_BIN` | `tesseract` | Tesseract CLI path |
| `PIISSER_TESSDATA_DIR` | *(image default)* | Directory containing `eng.traineddata` |
| `PIISSER_INFERENCE_READY_TIMEOUT` | `120s` | Startup wait for sidecar `/health/ready` |
| `PIISSER_REQUESTS_PER_MINUTE` | `60` | Per-source rate limit |
| `PIISSER_RATE_BURST` | `10` | Rate-limit burst size |
| `PIISSER_RATE_MAX_ENTRIES` | `10000` | Rate-limiter capacity |
| `PIISSER_RATE_ENTRY_TTL` | `10m` | Inactivity expiry for rate-limit entries |
| `PIISSER_MAX_CONCURRENT` | `32` | Maximum in-flight requests per replica |
| `PIISSER_TRUSTED_PROXY_CIDRS` | *(empty)* | Comma-separated CIDRs; forwarding headers honored only from these peers |

The API container installs Debian `tesseract-ocr` and English tessdata. See
[deploy/tessdata/README.md](deploy/tessdata/README.md).

Helm values under `api.*` in `deploy/helm/piisser/values.yaml` map to these variables.

### ML sidecar (`PIISSER_*`)

| Variable | Default | Description |
| --- | --- | --- |
| `PIISSER_ML_HOST` | `127.0.0.1` | Bind address (must be loopback) |
| `PIISSER_ML_PORT` | `8091` | Inference port (not exposed externally) |
| `PIISSER_MAX_INPUT_BYTES` | `1048576` | Maximum inference body size |
| `PIISSER_MODEL_CONFIDENCE` | `0.80` | Minimum model confidence for a span |
| `PIISSER_MODEL_DIR` | `artifacts` | Model artifact directory (`/opt/piisser/artifacts` in the image) |

Helm values under `ml.*` in `deploy/helm/piisser/values.yaml` map to these variables.

## Tests and verification

```text
make format          # format Go and Python sources
make format-check    # verify formatting
make lint            # go vet and Ruff
make test            # Go race tests and pytest
make test-go
make test-ml
make model           # train candidate model
make model-check     # validate checked-in artifacts
make images          # build Docker images
make compose-up      # start local stack
make compose-down    # stop local stack
make helm-check      # Helm lint and chart contract test
make e2e             # end-to-end security and API smoke test
make verify          # all of the above checks in order
```

`make verify` runs format checks, lint, unit tests, artifact checks, image builds, Helm
checks, and end-to-end tests. Run it from a clean checkout after installing prerequisites.
