# High Level Design

## Objective

Provide an API for applications to send bounded ASCII text or supported images and
receive locations of sensitive and personal information. ASCII find returns byte
spans and keyed digests. Image find returns image-space boxes and keyed digests.
The API never returns matched values or OCR plaintext.

The system must not persist request content. Data exists in memory only for the
duration of processing.

For the full architecture, API contract, detection flow, deployment model, and
acceptance criteria, see the approved platform design:
[docs/superpowers/specs/2026-08-02-piisser-platform-design.md](superpowers/specs/2026-08-02-piisser-platform-design.md).

Operator setup, configuration, and cluster installation are documented in the
repository [README.md](../README.md).

## Technology

| Layer | Choice |
| --- | --- |
| Deployment | Docker, Kubernetes, OpenShift (Helm chart) |
| API gateway | Go |
| Inference | Python, TensorFlow |
| Training | Python (offline) |

## Safety

- Rate and concurrency limits per replica
- Configurable ASCII input size (default 1 MiB) and image size (default 10 MiB)
- Minimal lifespan of request data in memory; no intentional persistence
- Physical-memory erasure is not guaranteed (see approved design)

## Detection

Two phases run on every accepted request:

1. Regular expressions — configured in a JSON rule file (`api/internal/patterns/default.json`; overridable at startup)
2. Model inference — detects thirteen PII subtypes via a loopback TensorFlow sidecar

The model emits `person`, `address`, `email`, `phone`, `ip_address`,
`payment_card`, `ssn`, `date_of_birth`, `passport`, `drivers_license`, `iban`,
`username`, and `url`. Regex independently covers `email`, `phone`,
`ip_address`, `payment_card`, and `api_secret`; validated regex matches win on
overlap. The synthetic data and model design is documented in the
[Faker kitchen-sink PII detection design](superpowers/specs/2026-08-03-faker-kitchen-sink-pii-design.md).

## API summary

| Item | Value |
| --- | --- |
| ASCII detection | `POST /api/v1/find/ascii` |
| Image detection | `POST /api/v1/find/image` (OCR then detect) |
| Request | `multipart/form-data` with one part named `input` |
| Swagger UI | `/api/v1/docs` |
| OpenAPI | `/api/v1/openapi.json` |
| Liveness | `/health/live` |
| Readiness | `/health/ready` |

Image ingest runs English Tesseract OCR in the Go process, then the same regex and
model merge as ascii find. The image response returns `ocr_hash`, entity digests,
and pixel `box` geometry — never OCR plaintext or matched values. See
[the image find OCR design](superpowers/specs/2026-08-03-find-image-ocr-design.md).

### ASCII response shape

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

Offsets are zero-based, half-open byte ranges. `input_hash` and `entity_hash` are
lowercase HMAC-SHA-256 digests.
