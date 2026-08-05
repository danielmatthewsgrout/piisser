# PiiSSER

### PII, Sensitive & Secret Entity Recognition

**Find where sensitive content lives — without ever seeing the content itself.**

PiiSSER accepts bounded ASCII text or images and returns **locations** of personal
information, secrets, and profanity: byte offsets or image boxes, keyed digests, and
confidence scores. Matched values and OCR plaintext never leave the request path.

[![CI](https://github.com/danielmatthewsgrout/piisser/actions/workflows/ci.yml/badge.svg)](https://github.com/danielmatthewsgrout/piisser/actions/workflows/ci.yml)
[![Go](https://img.shields.io/badge/Go-1.26.5-00ADD8?logo=go&logoColor=white)](https://go.dev/)
[![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#what-it-detects">What it detects</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#api">API</a> ·
  <a href="#deploy">Deploy</a> ·
  <a href="#configuration">Configuration</a> ·
  <a href="#verify">Verify</a>
</p>

---

## Why PiiSSER

| Principle | What you get |
| --- | --- |
| **Locate, don't leak** | Responses carry hashes and spans — never the matched text |
| **Defence in depth** | Regex + BERT Small model + word-list profanity, merged with clear winner rules |
| **Hardened by default** | Read-only rootfs, dropped capabilities, non-root users, loopback-only ML |
| **Ship-ready packaging** | Docker Compose for local, Helm for Kubernetes / OpenShift |

---

## Quick start

```bash
git lfs install && git lfs pull
cd ml && uv sync && cd ../api && go mod download && cd ..

make compose-up
curl -sf http://127.0.0.1:8080/health/ready

printf 'Contact ada@example.com about that d*amn invoice.' |
  curl --silent --show-error --fail-with-body \
    --form 'input=<-' \
    http://127.0.0.1:8080/api/v1/find/ascii
```

Swagger UI once the stack is up: [http://127.0.0.1:8080/api/v1/docs](http://127.0.0.1:8080/api/v1/docs)

> **Dev HMAC key:** Compose mounts `deploy/docker/dev-hmac-key.b64`. That key is public
> test material. Never use it outside local development.

<details>
<summary><strong>Prerequisites</strong></summary>

- Go **1.26.5**
- Python **3.13** and [uv](https://docs.astral.sh/uv/)
- Docker with Compose
- Helm 4 (chart checks / cluster installs)
- [Git LFS](https://git-lfs.com/) for release weights under `ml/artifacts/model/`

</details>

---

## What it detects

| `type` | `sub_type` | Detector |
| --- | --- | --- |
| `pii` | `person`, `address`, `email`, `phone`, `ip_address`, `payment_card`, `ssn`, `date_of_birth`, `passport`, `drivers_license`, `iban`, `username`, `url` | TensorFlow model (schema v3) |
| `pii` | `email`, `phone`, `ip_address`, `payment_card` | Regex (second opinion; wins on overlap) |
| `secret` | `api_secret` | Regex only (e.g. AWS-style keys / GitHub PATs) |
| `profanity` | `mild`, `strong`, `slur` | Gateway word list + obfuscation-resistant matching |

Every entity includes `confidence` in `[0.0, 1.0]`.

| Source | Confidence |
| --- | --- |
| Regex / pattern | `1.0` |
| Model | Sidecar score (`PIISSER_MODEL_CONFIDENCE`, default `0.80`) |
| Profanity (exact after normalize) | `1.0` |
| Profanity (fuzzy) | `1.0 - 0.15 × distance`, floored by `PIISSER_PROFANITY_MIN_CONFIDENCE` (default `0.70`) |

Profanity matching strips separators (`f-u-ck`, `d*amn`), folds basic leetspeak, and allows
a small edit distance. It does **not** match inside other words and does not fold Unicode
homoglyphs.

### Surfaces

| Capability | Endpoint | Result shape |
| --- | --- | --- |
| ASCII find | `POST /api/v1/find/ascii` | Byte offsets (`start` / `end`) |
| Image find | `POST /api/v1/find/image` | OCR → same detectors → image `box` |
| Live / ready | `GET /health/live`, `GET /health/ready` | Probe inference sidecar on ready |
| Contract | `GET /api/v1/openapi.json`, `GET /api/v1/docs` | OpenAPI + Swagger UI |

---

## Architecture

```mermaid
flowchart LR
  Client([Client]) -->|":8080"| GW[Go gateway]
  GW --> Regex[Regex rules]
  GW --> Prof[Profanity word list]
  GW -->|loopback :8091| ML[Python TensorFlow sidecar]
  GW --> OCR[Tesseract OCR]
  Regex --> Merge[Span merge]
  Prof --> Merge
  ML --> Merge
  OCR -->|ASCII text| Regex
  OCR --> Prof
  OCR --> ML
  Merge --> Out[Hashes · offsets/boxes · confidence]
```

Two containers per pod / Compose project:

1. **Go API gateway** (`:8080`) — validation, limits, HMAC digests, regex, profanity, OCR, merge, responses  
2. **ML sidecar** (`127.0.0.1:8091` only) — BERT Small token classifier for kitchen-sink PII  

```text
input (ASCII bytes or OCR text)
  → regex detector
  → model detector (loopback)
  → profanity word-list detector
  → merge overlapping spans
  → HMAC digests + response
```

**Overlap winners:** regex beats model → PII/secret beat profanity → else priority,
confidence, span length, subtype. Final order: `start`, `end`, `sub_type`.

<details>
<summary><strong>Design documents</strong></summary>

- [Platform design](docs/superpowers/specs/2026-08-02-piisser-platform-design.md)
- [Kitchen-sink Faker PII](docs/superpowers/specs/2026-08-03-faker-kitchen-sink-pii-design.md)
- [Image find OCR](docs/superpowers/specs/2026-08-03-find-image-ocr-design.md)
- [Profanity detection](docs/superpowers/specs/2026-08-05-profanity-detection-design.md)

</details>

---

## Data handling

PiiSSER does not intentionally persist, cache, log, return, or reuse request content.
Data stays in memory for the duration of processing only.

**Physical-memory erasure limitation:** mutable buffers are overwritten when practical,
but language runtimes, TensorFlow, allocators, the kernel, and the host can retain copies.
Operators who need a stronger threat model must also control swap, crash capture, and
host memory inspection. Full boundary:
[platform design](docs/superpowers/specs/2026-08-02-piisser-platform-design.md).

---

## API

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health/live` | Liveness |
| `GET` | `/health/ready` | Readiness (includes inference) |
| `POST` | `/api/v1/find/ascii` | Detect in ASCII text |
| `POST` | `/api/v1/find/image` | OCR image, then detect |
| `GET` | `/api/v1/openapi.json` | OpenAPI document |
| `GET` | `/api/v1/docs` | Swagger UI |

### `POST /api/v1/find/ascii`

| Item | Value |
| --- | --- |
| Request | `multipart/form-data`, exactly one part named `input` |
| Part types | `text/plain`, `application/octet-stream`, or omitted |
| Max input | 1 MiB default (+ 64 KiB multipart overhead) |
| Alphabet | Tab, LF, CR, and `0x20`–`0x7e` |
| Offsets | Zero-based, half-open |
| Entity fields | `type`, `sub_type`, `start`, `end`, `entity_hash`, `confidence` |

```bash
printf 'Contact ada@example.com about that d*amn invoice.' |
  curl --silent --show-error --fail-with-body \
    --form 'input=<-' \
    http://127.0.0.1:8080/api/v1/find/ascii
```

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
| Formats | PNG, JPEG, WebP (or sniffable magic) |
| Max image | 10 MiB default |
| OCR | English Tesseract via stdin (no temp files) |
| Detection | Same regex + model + profanity merge on OCR ASCII |
| Entity fields | `type`, `sub_type`, `entity_hash`, `confidence`, `box` |

```bash
curl --silent --show-error --fail-with-body \
  --form 'input=@./sample.png;type=image/png' \
  http://127.0.0.1:8080/api/v1/find/image
```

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

Entities without overlapping OCR word boxes are omitted. Obfuscated profanity may be
lost if OCR mangles the glyphs.

### Errors

All errors use `application/problem+json` and never quote submitted content.

| Status | Condition |
| --- | --- |
| `400` | Empty / missing / extra part, or malformed multipart |
| `413` | Input, image, OCR text, or body exceeds limits |
| `415` | Unsupported content type |
| `422` | Byte outside the accepted ASCII set |
| `429` | Rate or concurrency limit |
| `502` | Invalid sidecar response |
| `503` | Inference unavailable, or OCR hard failure |
| `504` | Inference or OCR deadline exceeded |

---

## Model

Checked-in release: **`ml/artifacts/`**, schema version **3** (27 BIO tags).

| Doc | Path |
| --- | --- |
| Manifest | [`ml/artifacts/manifest.json`](ml/artifacts/manifest.json) |
| Model card | [`ml/artifacts/model-card.md`](ml/artifacts/model-card.md) |

```bash
make model         # train candidate → ml/artifacts.next (seed 20260802)
make model-check   # verify checked-in artifacts
```

Training uses in-memory Faker (`en_US`) synthetic data only — never written to disk.

| Gate (synthetic holdout) | Minimum |
| --- | --- |
| Macro precision | 0.90 |
| Macro recall | 0.85 |
| Macro F1 | 0.88 |
| Per-subtype precision / recall | 0.80 each |

These gates measure learning on synthetic data. They do **not** claim real-world accuracy.

Promote only after gates pass: replace `ml/artifacts/`, then re-run `make model-check`.

---

## Deploy

<a id="deploy"></a>

### Docker Compose

```bash
make compose-up      # build + start (host port 8080 only)
make compose-down
```

### HMAC key (production)

```bash
openssl rand -base64 32 > hmac-key.b64
```

Mount at `/run/secrets/piisser/hmac-key.b64` and set `PIISSER_HMAC_KEY_FILE`.
Rotating the key changes `input_hash`, `ocr_hash`, and `entity_hash`.

### Helm (Kubernetes / OpenShift)

```bash
kubectl create secret generic piisser-hmac \
  --from-file=hmac-key.b64=./hmac-key.b64

helm install piisser deploy/helm/piisser \
  --set hmac.existingSecret=piisser-hmac \
  --set api.image.repository=<registry>/piisser-api \
  --set api.image.tag=0.1.0 \
  --set ml.image.repository=<registry>/piisser-ml \
  --set ml.image.tag=0.1.0
```

```bash
# Ingress
helm upgrade piisser deploy/helm/piisser --reuse-values \
  --set ingress.enabled=true \
  --set ingress.hosts[0].host=piisser.example.com

# OpenShift Route (edge TLS)
helm upgrade piisser deploy/helm/piisser --reuse-values \
  --set route.enabled=true \
  --set route.host=piisser.apps.example.com
```

Pods use read-only root filesystems. Only port **8080** is exposed; the ML sidecar
stays on loopback.

---

## Configuration

<details open>
<summary><strong>API gateway — <code>PIISSER_*</code></strong></summary>

| Variable | Default | Description |
| --- | --- | --- |
| `PIISSER_LISTEN_ADDRESS` | `:8080` | HTTP listen address |
| `PIISSER_INFERENCE_URL` | `http://127.0.0.1:8091` | Loopback sidecar (`http` only) |
| `PIISSER_PATTERNS_FILE` | embedded default | Regex rules JSON |
| `PIISSER_PROFANITY_LIST` | embedded default | Word-list JSON (missing file ⇒ no-op list) |
| `PIISSER_PROFANITY_MIN_CONFIDENCE` | `0.70` | Fuzzy profanity floor |
| `PIISSER_HMAC_KEY_FILE` | *(required)* | Base64 HMAC key file |
| `PIISSER_MAX_INPUT_BYTES` | `1048576` | Max ASCII / OCR text |
| `PIISSER_MAX_IMAGE_BYTES` | `10485760` | Max image part |
| `PIISSER_MULTIPART_OVERHEAD_BYTES` | `65536` | Multipart framing budget |
| `PIISSER_INFERENCE_TIMEOUT` | `5s` | Sidecar deadline |
| `PIISSER_OCR_TIMEOUT` | `10s` | Tesseract deadline |
| `PIISSER_TESSERACT_BIN` | `tesseract` | OCR binary |
| `PIISSER_TESSDATA_DIR` | *(image default)* | `eng.traineddata` directory |
| `PIISSER_INFERENCE_READY_TIMEOUT` | `120s` | Startup wait for sidecar |
| `PIISSER_REQUESTS_PER_MINUTE` | `60` | Per-source rate limit |
| `PIISSER_RATE_BURST` | `10` | Burst size |
| `PIISSER_RATE_MAX_ENTRIES` | `10000` | Limiter capacity |
| `PIISSER_RATE_ENTRY_TTL` | `10m` | Idle entry expiry |
| `PIISSER_MAX_CONCURRENT` | `32` | In-flight requests per replica |
| `PIISSER_TRUSTED_PROXY_CIDRS` | *(empty)* | CIDRs allowed to set forwarding headers |

Defaults: [`api/internal/patterns/default.json`](api/internal/patterns/default.json),
[`api/internal/profanity/default.json`](api/internal/profanity/default.json) (embedded).  
Tessdata notes: [`deploy/tessdata/README.md`](deploy/tessdata/README.md).  
Helm maps: `api.*` in [`deploy/helm/piisser/values.yaml`](deploy/helm/piisser/values.yaml).

</details>

<details>
<summary><strong>ML sidecar — <code>PIISSER_*</code></strong></summary>

| Variable | Default | Description |
| --- | --- | --- |
| `PIISSER_ML_HOST` | `127.0.0.1` | Bind address (loopback required) |
| `PIISSER_ML_PORT` | `8091` | Inference port (not exposed) |
| `PIISSER_MAX_INPUT_BYTES` | `1048576` | Max inference body |
| `PIISSER_MODEL_CONFIDENCE` | `0.80` | Minimum span confidence |
| `PIISSER_MODEL_DIR` | `artifacts` | Artifact dir (`/opt/piisser/artifacts` in image) |

Helm maps: `ml.*` in [`deploy/helm/piisser/values.yaml`](deploy/helm/piisser/values.yaml).

</details>

---

## Verify

<a id="verify"></a>

```text
make format          # gofmt + ruff format
make format-check
make lint            # go vet + ruff
make test            # go test -race + pytest
make model-check     # schema v3 artifact verify
make images
make helm-check
make e2e             # bash compose suite
make e2e-ps          # PowerShell compose suite
make verify          # full gate (uses bash e2e)
```

### Compose e2e suite

Throwaway Compose project, then:

1. `up -d --build` and wait for `/health/ready`
2. Happy-path ASCII find (PII, secret, masked mild profanity)
3. Errors: empty `400`, oversized `413`, non-ASCII `422`, malformed `400`
4. Log-leak checks (values + digests)
5. Hardening inspect (read-only rootfs, `cap_drop: ALL`, non-root)
6. Assert ML `:8091` is not on the host
7. `down --volumes --remove-orphans`

| Shell | Command |
| --- | --- |
| Bash | `make e2e` or `bash tests/e2e.sh` |
| PowerShell | `make e2e-ps` or `pwsh -File tests/e2e.ps1` |

Shared helpers: `tests/e2e_assert_*.py`. Needs Docker Compose, `curl` / `curl.exe`, Python 3.

---

## License

Apache License 2.0 — see [LICENSE](LICENSE).
