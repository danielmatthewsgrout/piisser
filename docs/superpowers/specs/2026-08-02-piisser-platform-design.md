# PiiSSER platform design

Date: 2026-08-02
Status: Draft for written review

## Purpose

PiiSSER accepts bounded ASCII text and reports the byte ranges that contain personal information or secrets. It never returns the matched values.

The first release includes:

- A public Go API.
- Configurable regular-expression detection.
- A private Python and TensorFlow inference service.
- A deterministic synthetic-data training and evaluation pipeline.
- Docker, Kubernetes, and OpenShift packaging.

## Scope

The initial entity set is:

| Type | Subtype | Detector |
| --- | --- | --- |
| `pii` | `person` | TensorFlow model |
| `pii` | `address` | TensorFlow model |
| `pii` | `email` | TensorFlow model and regular expression |
| `pii` | `phone` | TensorFlow model and regular expression |
| `pii` | `ip_address` | TensorFlow model and regular expression with parser validation |
| `pii` | `payment_card` | TensorFlow model and regular expression with Luhn validation |
| `pii` | `ssn` | TensorFlow model |
| `pii` | `date_of_birth` | TensorFlow model |
| `pii` | `passport` | TensorFlow model |
| `pii` | `drivers_license` | TensorFlow model |
| `pii` | `iban` | TensorFlow model |
| `pii` | `username` | TensorFlow model |
| `pii` | `url` | TensorFlow model |
| `secret` | `api_secret` | Regular expression |
| `profanity` | `mild` / `strong` / `slur` | Word-list detector (gateway) |

The model emits all thirteen PII subtypes. Regex rules remain a second detection
path for `email`, `phone`, `ip_address`, `payment_card`, and `api_secret`; a
validated regex span wins when it overlaps a model span. `api_secret` remains
regex-only and is not a model label. The kitchen-sink model taxonomy, synthetic
generation design, and artifact migration are defined in
[the Faker kitchen-sink PII detection design](2026-08-03-faker-kitchen-sink-pii-design.md).
Profanity detection (severity-tagged word list, obfuscation-resistant matching,
and `confidence` on all entities) is defined in
[the profanity detection design](2026-08-05-profanity-detection-design.md).

The first release does not support Unicode, PDF/TIFF documents, authentication, user-provided training data, distributed rate limits, or storing and redacting submitted text. It does not claim real-world model accuracy from synthetic evaluation results. PNG/JPEG/WebP image ingest via OCR is supported; see [the image find OCR design](2026-08-03-find-image-ocr-design.md).

## Architecture

Each production pod contains two containers:

1. The Go gateway listens on the pod's public port. It validates requests, applies limits, calculates keyed hashes, runs regex rules, calls inference, merges spans, and produces the response.
2. The Python sidecar binds only to the pod loopback interface. It loads the TensorFlow model at startup and returns model spans to the gateway.

Kubernetes containers in one pod share a network namespace, so the gateway reaches the sidecar through `127.0.0.1`. The Service exposes only the gateway.

Training is an offline Python command. It generates synthetic examples in memory, trains and evaluates the model, then writes only model artifacts, metrics, and a model card. API requests never enter the training path.

### Why use a Python sidecar

The trainer and inference service share preprocessing, vocabulary, chunking, and BIO decoding code. This avoids implementing those rules twice.

TensorFlow Serving remains a possible later deployment target, but it would require preprocessing and span decoding inside the exported model. Direct Go bindings require the TensorFlow C library, and TensorFlow does not give its non-Python API the same stability promises as its Python API.

## Repository layout

```text
api/
  cmd/piisser/
  internal/
  patterns/
  openapi/
ml/
  piisser_ml/
  tests/
  artifacts/
deploy/
  docker/
  helm/piisser/
docs/
  model-card.md
docker-compose.yml
Makefile
```

The Go and Python code remain separate modules. The repository includes the small demo model so a clean checkout can build the inference image. The training command regenerates this artifact. Its manifest records the schema version, input limits, vocabulary checksum, tag set, and training seed.

## Public API

### Endpoint

`POST /api/v1/find/ascii`

The request uses `multipart/form-data` and contains exactly one part named `input`. The part may be a form field or file upload. Its content type, when supplied, must be `text/plain` or `application/octet-stream`.

The gateway reads the multipart stream directly. It must not call helpers that can spill multipart content to a temporary file. It limits the complete HTTP body to the configured input limit plus 64 KiB for multipart framing and headers.

Defaults:

- Maximum input size: 1 MiB.
- Accepted bytes: horizontal tab, line feed, carriage return, and bytes `0x20` through `0x7e`.
- Rate limit: 60 requests per minute for each source address, with a burst of 10.
- Inference timeout: 5 seconds.
- Model confidence threshold: 0.80.

The input-size, rate, burst, timeout, and confidence values are configurable at startup.

Forwarding headers are ignored unless the direct peer belongs to an explicitly configured trusted-proxy CIDR. Rate limits are in memory and apply per replica. A cluster-wide quota belongs at the ingress layer.

### Image ingest

`POST /api/v1/find/image` accepts supported images and runs English Tesseract OCR
before the existing detection pipeline. Its request and deployment design is
defined in [the image find OCR design](2026-08-03-find-image-ocr-design.md).

### Response

Offsets are zero-based, half-open byte ranges. ASCII makes byte and character offsets identical. Entities are sorted by `start`, then `end`, then `sub_type`.

```json
{
  "input_hash": "9fc40c9c0dfcae81d89d8f23f56ca240d8f284920887d087822aa623f5608bdf",
  "bytes_processed": 1024,
  "elapsed_time_ms": 17,
  "detected_entities": [
    {
      "type": "pii",
      "sub_type": "address",
      "start": 20,
      "end": 40,
      "entity_hash": "c61a5cf20f65f4fcff145d3f6db9d51a9d72f0548e747609d863f31ef9212954"
    }
  ]
}
```

`input_hash` and `entity_hash` are lowercase HMAC-SHA-256 digests, not plain hashes. The service requires a key of at least 32 random bytes at startup. Keyed digests reduce offline guessing of short values such as phone numbers. Rotating the key changes subsequent digests.

`elapsed_time_ms` covers validation, detection, inference, merging, and response construction. It does not include sending the response body to the client.

### Errors

Errors use `application/problem+json` and never quote submitted content.

| Status | Condition |
| --- | --- |
| `400` | Empty input, missing part, extra part, or malformed multipart body |
| `413` | Input exceeds the configured limit |
| `415` | Unsupported request or part content type |
| `422` | Input contains a byte outside the accepted ASCII set |
| `429` | Rate limit or concurrency limit reached |
| `502` | The sidecar returns an invalid response |
| `503` | Inference is unavailable |
| `504` | Inference exceeds its deadline |

The gateway fails the whole request when model inference fails. It does not return unmarked partial regex results.

### Documentation and health

- Swagger UI: `/api/v1/docs`
- OpenAPI document: `/api/v1/openapi.json`
- Liveness: `/health/live`
- Readiness: `/health/ready`

The OpenAPI document and Swagger UI assets are embedded in the Go binary. Readiness succeeds only after the regex configuration is valid and the sidecar reports that its model is loaded.

## Detection flow

The gateway performs these steps for every accepted request:

1. Read the single multipart part into a bounded byte slice while calculating its keyed digest.
2. Validate ASCII bytes.
3. Run compiled regex rules and rule-specific validators.
4. Send the raw bounded bytes to the loopback inference endpoint.
5. Validate the sidecar's response against the input length and allowed model labels.
6. Merge regex and model spans.
7. Calculate entity digests from the original byte ranges.
8. Build the response and release request references.

The internal inference request uses `POST /infer` with `application/octet-stream`. The response contains only subtype, start, end, and confidence. The sidecar enforces the same body limit and ASCII rules as the gateway and removes decoded entities below the configured confidence threshold.

### Span merging

Exact duplicate spans collapse to one result. When spans overlap, a validated regex match wins over a model match. Rules define explicit priorities for overlaps between regex matches. Model overlaps use confidence, then span length, then subtype name as deterministic tie breakers.

The gateway rejects sidecar spans with negative offsets, inverted ranges, out-of-bounds ranges, unsupported labels, or non-finite confidence values.

## Regex rules

The repository contains a default JSON rule file. The gateway embeds it and may load a read-only replacement path at startup. It compiles every pattern before becoming ready and exits on invalid configuration.

```json
[
  {
    "name": "email",
    "type": "pii",
    "sub_type": "email",
    "pattern": "[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\.[A-Za-z]{2,}",
    "priority": 50,
    "validator": "none"
  }
]
```

Supported validators in the first release are `none`, `ip`, and `luhn`. Patterns use Go's RE2 syntax. Rule names and subtype pairs must be unique. Priority is an integer from 0 through 1000, and a larger value wins.

The loader rejects unknown fields, unknown validators, invalid type and subtype pairs, duplicate names, duplicate subtype pairs, empty patterns, and priorities outside the documented range.

## Model and training

### Model

The TensorFlow model is a fine-tuned BERT Small token classifier
(`keras-hub` preset `bert_small_en_uncased`) with a dense 27-tag BIO head: `O`
plus `B-` and `I-` labels for each of the thirteen PII subtypes in the entity
table. It does not label `api_secret`.

Training uses the preset tokenizer. The release artifact ships an offline
`vocabulary.txt` so inference never downloads a tokenizer or model at runtime.
Inference tokenizes ASCII input into overlapping windows of 128 WordPiece tokens
with 32-token overlap, runs the SavedModel, maps token tags back to byte spans,
repairs invalid BIO transitions, and emits any model-labelled PII subtype.
Artifact manifests use `schema_version: 3`.

The checked-in release artifact runs on CPU inside the inference image. An earlier
character-level BiLSTM candidate failed the synthetic release gates; BERT Small is
the shipped architecture.

### Synthetic generator

The generator creates ASCII-only examples from deterministic seeds using Faker
`en_US` pools. It fills document templates and splices PII values into free
prose, with punctuation variants, multiline text, and hard negatives that
resemble entities. Split-specific pools and template partitions reduce direct
leakage between training, validation, and test splits.

Training, validation, and test splits use separate value pools and template partitions. This reduces direct leakage between splits. Generation feeds `tf.data` in memory and does not write example text to disk.

The training command writes:

- A TensorFlow SavedModel.
- The vocabulary and label manifest.
- Aggregate and per-entity metrics.
- A model card with generation settings, limits, and known weaknesses.

### Evaluation gate

The held-out synthetic test set must meet all of these conditions:

- Macro precision of at least 0.90.
- Macro recall of at least 0.85.
- Macro F1 of at least 0.88.
- Per-entity precision and recall of at least 0.80.

Metrics use exact span and subtype matches. Fixed seeds make failures reproducible.

These numbers show that the pipeline can learn its synthetic task. They do not measure performance on real PII. The model card states this plainly.

## Data handling and security

The production path makes no intentional persistent copy of request content.

- Neither service logs request bodies, response bodies, entity values, keyed digests, source addresses, or inference payloads.
- Metrics contain bounded counters and latency histograms without content-derived labels.
- Access logs contain method, route template, status, byte count, duration, and a random request ID.
- Core dumps are disabled.
- Container root filesystems are read-only.
- The services create no request caches, temporary files, or writable volumes.
- Runtime model and regex files are read-only and contain no request data.
- The in-memory rate limiter expires source-address entries after inactivity and has a fixed capacity.
- Tracing may record timing and status only. Payload capture is disabled.

The gateway overwrites mutable request buffers before releasing them when practical. Python strings, TensorFlow tensors, allocator copies, garbage collectors, the kernel, and the host can retain memory after the request ends. The service therefore cannot promise immediate physical erasure of every byte. Operators who require that threat model must also disable node swap and crash capture and control host-level memory inspection.

The enforceable guarantee is that PiiSSER does not intentionally persist, cache, log, return, or reuse request content and retains live references only for request processing.

## Deployment

### Containers

Both images run without root privileges, drop Linux capabilities, use the runtime default seccomp profile, disable privilege escalation, and support an arbitrary OpenShift UID. The images contain no request-data write path.

The Go image includes the API binary, embedded OpenAPI assets, and default patterns. The Python image includes the inference package and versioned model artifact.

Docker Compose starts both services for local development and end-to-end tests. It exposes only the Go port.

### Helm chart

The chart creates:

- A two-container Deployment.
- A Service that targets the Go container.
- Optional Ingress and OpenShift Route resources.
- A ConfigMap for regex rules.
- A Secret reference for the HMAC key.
- Liveness, readiness, and startup probes.
- CPU and memory requests and limits.
- A NetworkPolicy that permits configured ingress to the Go port and no direct sidecar ingress.

The pod uses a read-only root filesystem and mounts no writable volume. Operators inject the HMAC key through a Secret and may replace the default rule file with a read-only ConfigMap mount.

## Verification

### Go tests

- Strict regex configuration parsing and startup failure.
- Every default regex rule and validator with positive and hard-negative cases.
- ASCII validation and byte offsets.
- Multipart streaming, missing and extra parts, empty input, and bounded reads.
- HMAC output and key validation.
- Deterministic overlap resolution and sidecar-response validation.
- Rate limits, concurrency limits, trusted-proxy handling, and expiry.
- Every status code and problem response.
- OpenAPI response examples against Go response types.

### Python tests

- Reproducible synthetic generation.
- Split isolation for values and templates.
- BIO encoding, repair, decoding, and exact offsets.
- Window overlap and cross-window entities.
- Model manifest validation.
- Inference body limits and malformed input.
- Training smoke test and metric calculation.

### Integration and security tests

- A real gateway-to-sidecar request detects each supported subtype.
- The response never contains matched text.
- The synthetic metric gate passes from a clean training run.
- Oversized multipart input creates no temporary file.
- Known marker text does not appear in service logs.
- Both images run with read-only filesystems and arbitrary non-root UIDs.
- Docker Compose startup, readiness, request handling, and shutdown work without network model downloads.
- Helm templates pass schema and Kubernetes validation.

## Acceptance criteria

The first release is ready when:

1. A clean checkout can train and evaluate the demo model with one documented command.
2. A clean checkout can build both images without downloading a model at runtime.
3. Docker Compose serves the documented endpoint and all fourteen initial subtypes.
4. The API returns only metadata, byte spans, and keyed digests.
5. Size, rate, concurrency, and inference deadlines are enforced.
6. Tests show that request content is not written to temporary files or emitted in logs.
7. The Helm chart runs under restricted Kubernetes and OpenShift security settings.
8. Unit, integration, model, OpenAPI, container, and chart checks pass.
