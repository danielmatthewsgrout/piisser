# PiiSSER

PiiSSER (PII, Sensitive, and Secret Entity Recognition) accepts bounded ASCII text
or images and returns **where** personal information, secrets, and profanity appear.
It never returns matched values—only offsets or image boxes, digests, and confidence.

Each deployment runs two containers:

1. **Go API gateway** (port `8080`) — request validation, limits, HMAC digests, regex
   rules, word-list profanity detection, OCR, merge, and responses.
2. **Python TensorFlow sidecar** (loopback `127.0.0.1:8091` only) — BERT Small token
   classifier for kitchen-sink PII spans.

## Features

| Capability | What it does |
| --- | --- |
| ASCII find | `POST /api/v1/find/ascii` — detect entities in ASCII text (byte offsets) |
| Image find | `POST /api/v1/find/image` — English Tesseract OCR, then the same detectors (image boxes) |
| Model PII | Thirteen kitchen-sink subtypes from the checked-in schema v3 artifact |
| Regex PII / secrets | High-precision patterns for email, phone, IP, payment card, API secrets |
| Profanity | Severity-tagged word list with separator/leet normalization and fuzzy matching |
| Confidence | Every entity includes `confidence` in `[0.0, 1.0]` |
| Privacy | Matched text and OCR plaintext never appear in responses or intentional logs |
| Packaging | Docker Compose, Helm (Kubernetes / OpenShift), hardened read-only containers |

Design specs:

- [Platform design](docs/superpowers/specs/2026-08-02-piisser-platform-design.md)
- [Kitchen-sink Faker PII](docs/superpowers/specs/2026-08-03-faker-kitchen-sink-pii-design.md)
- [Image find OCR](docs/superpowers/specs/2026-08-03-find-image-ocr-design.md)
- [Profanity detection](docs/superpowers/specs/2026-08-05-profanity-detection-design.md)

## Entity taxonomy

| `type` | `sub_type` | Detector |
| --- | --- | --- |
| `pii` | `person`, `address`, `email`, `phone`, `ip_address`, `payment_card`, `ssn`, `date_of_birth`, `passport`, `drivers_license`, `iban`, `username`, `url` | TensorFlow model |
| `pii` | `email`, `phone`, `ip_address`, `payment_card` | Regex (also covered by the model) |
| `secret` | `api_secret` | Regex only (AWS-style access key / GitHub PAT patterns) |
| `profanity` | `mild`, `strong`, `slur` | Word-list detector in the gateway |

### Detection pipeline and merge

```text
input (ASCII bytes or OCR text)
  -> regex detector
  -> model detector (loopback sidecar)
  -> profanity word-list detector
  -> merge overlapping spans
  -> HMAC digests + response
```

Winner rules on overlap:

1. **Regex beats model** for the same overlapping span.
2. **PII and secret beat profanity** when spans overlap.
3. Otherwise higher priority, then higher confidence, then longer span, then subtype order.
4. Final entities are sorted by `start`, then `end`, then `sub_type`.

### Confidence

| Source | `confidence` |
| --- | --- |
| Regex / pattern hit | `1.0` |
| Model hit | Sidecar score (subject to `PIISSER_MODEL_CONFIDENCE`, default `0.80`) |
| Profanity exact normalized match | `1.0` |
| Profanity fuzzy match | Decays with edit distance (`1.0 - 0.15 * distance`), floored by `PIISSER_PROFANITY_MIN_CONFIDENCE` (default `0.70`) |

Profanity matching normalizes candidates by stripping separators (`f-u-ck`, `d*amn`) and
folding basic leetspeak, then allows a small Damerau-Levenshtein distance. It does **not**
match inside other words and does not fold Unicode/homoglyphs. Override the list with
`PIISSER_PROFANITY_LIST` (JSON array of `{ "word", "severity" }`). Missing override file
disables custom list loading; empty env uses the embedded default seed list.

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

The checked-in release under `ml/artifacts/` is **schema version 3** (27 BIO tags for the
kitchen-sink PII set). See [ml/artifacts/manifest.json](ml/artifacts/manifest.json) and
[ml/artifacts/model-card.md](ml/artifacts/model-card.md).

Train a candidate model into `ml/artifacts.next` (does not overwrite the release tree):

```bash
make model
```

This runs `uv run piisser-train --output artifacts.next --seed 20260802`. Training uses
deterministic Faker (`en_US`) synthetic data only; example text is generated in memory
and never written to disk.

Validate the checked-in release artifact:

```bash
make model-check
```

Release gate (`piisser_ml.metrics.gate_metrics`) on the held-out synthetic test set:

| Metric | Minimum |
| --- | --- |
| Macro precision | 0.90 |
| Macro recall | 0.85 |
| Macro F1 | 0.88 |
| Per-entity precision (each model subtype) | 0.80 |
| Per-entity recall (each model subtype) | 0.80 |

Metrics use exact span and subtype matches. These numbers show the pipeline can learn
its synthetic task; they do **not** measure performance on real-world personal data.

Promote a candidate only after gates pass, then replace `ml/artifacts/` and re-run
`make model-check`.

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
printf 'Contact ada@example.com about that d*amn invoice.' |
  curl --silent --show-error --fail-with-body \
    --form 'input=<-' \
    http://127.0.0.1:8080/api/v1/find/ascii
```

Submit an image for OCR then detection (PNG, JPEG, or WebP):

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
to that path. Rotating the key changes subsequent `input_hash`, `ocr_hash`, and
`entity_hash` values.

## API

| Endpoint | Purpose |
| --- | --- |
| `GET /health/live` | Liveness |
| `GET /health/ready` | Readiness (includes inference sidecar) |
| `POST /api/v1/find/ascii` | Detect PII, secrets, and profanity in ASCII text |
| `POST /api/v1/find/image` | OCR an image, then run the same detectors |
| `GET /api/v1/openapi.json` | OpenAPI document |
| `GET /api/v1/docs` | Swagger UI (redirects to `/api/v1/docs/`) |

### `POST /api/v1/find/ascii`

| Item | Value |
| --- | --- |
| Request | `multipart/form-data` with exactly one part named `input` |
| Part content types | `text/plain`, `application/octet-stream`, or omitted |
| Max input size | 1 MiB (1,048,576 bytes) default |
| Multipart overhead | 64 KiB (65,536 bytes) added to body limit |
| Accepted bytes | Tab, line feed, carriage return, and `0x20`–`0x7e` |
| Offsets | Zero-based, half-open byte ranges (`start` inclusive, `end` exclusive) |
| Entity fields | `type`, `sub_type`, `start`, `end`, `entity_hash`, `confidence` |
| Entity order | Sorted by `start`, then `end`, then `sub_type` |
| Digests | Lowercase 64-character HMAC-SHA-256 hex (`input_hash`, `entity_hash`) |

Example response:

```json
{
  "input_hash": "9fc40c9c0dfcae81d89d8f23f56ca240d8f284920887d087822aa623f5608bdf",
  "bytes_processed": 48,
  "elapsed_time_ms": 12,
  "detected_entities": [
    {
      "type": "pii",
      "sub_type": "email",
      "start": 8,
      "end": 24,
      "entity_hash": "c61a5cf20f65f4fcff145d3f6db9d51a9d72f0548e747609d863f31ef9212954",
      "confidence": 1.0
    },
    {
      "type": "profanity",
      "sub_type": "mild",
      "start": 36,
      "end": 41,
      "entity_hash": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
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
| Detection | Same regex + model + profanity merge as ASCII find, on OCR ASCII text |
| Entity fields | `type`, `sub_type`, `entity_hash`, `confidence`, `box` |
| Digests | `ocr_hash` (HMAC of OCR text) and per-entity `entity_hash` |
| Geometry | `box` with integer `x`, `y`, `width`, `height` (image top-left origin) |
| Privacy | Never returns OCR plaintext or matched entity values |

Entities without overlapping OCR word boxes are omitted from the image response.
There are no `start`/`end` fields on image entities; location is the `box` only.
If OCR mangles obfuscated profanity, misses are expected.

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
| `PIISSER_PROFANITY_LIST` | embedded default | Path to profanity word-list JSON (optional; missing file ⇒ empty list / no-op) |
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

Default regex rules: `api/internal/patterns/default.json`.  
Default profanity list: `api/internal/profanity/default.json` (also embedded in the binary).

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
make model           # train candidate model into ml/artifacts.next
make model-check     # validate checked-in schema v3 artifacts
make images          # build Docker images
make compose-up      # start local stack
make compose-down    # stop local stack
make helm-check      # Helm lint and chart contract test
make e2e             # compose e2e suite (bash): build/up, API, hardening, cleanup
make e2e-ps          # same suite via PowerShell (pwsh -File tests/e2e.ps1)
make verify          # all of the above checks in order (uses bash e2e)
```

`make verify` runs format checks, lint, unit tests, artifact checks, image builds, Helm
checks, and end-to-end tests. Run it from a clean checkout after installing prerequisites
and fetching Git LFS model weights.

### Compose end-to-end suite

Both drivers exercise the same checks against a throwaway Compose project:

1. `docker compose up -d --build`
2. Wait for `GET /health/ready`
3. Happy-path ASCII find (PII, secret, masked mild profanity) + response assertions
4. Error cases: empty `400`, oversized `413`, non-ASCII `422`, malformed multipart `400`
5. Container log leak checks (matched values and digests)
6. Hardening inspect (read-only rootfs, drop ALL caps, non-root user)
7. Confirm ML port `8091` is not reachable on the host
8. `docker compose down --volumes --remove-orphans` on exit

| Shell | Command |
| --- | --- |
| Bash | `bash tests/e2e.sh` or `make e2e` |
| PowerShell | `pwsh -File tests/e2e.ps1` or `make e2e-ps` |

Shared assertion helpers live in `tests/e2e_assert_*.py` so bash and PowerShell stay in sync.
Requires Docker Compose, `curl` / `curl.exe`, and Python 3.
