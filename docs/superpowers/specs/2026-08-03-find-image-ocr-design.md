# Image find (OCR → detect) design

**Date:** 2026-08-03  
**Status:** Approved for planning  
**Amends:** `docs/superpowers/specs/2026-08-02-piisser-platform-design.md` (new ingest path)

## Goal

Add `POST /api/v1/find/image` that accepts an image, runs English OCR in the API process via the Tesseract CLI, runs the existing ASCII detection pipeline (regex + model merge) on the OCR text, and returns entity metadata with image-space bounding boxes — without ever returning OCR plaintext or matched PII values.

## Decisions

| Topic | Choice |
|---|---|
| OCR location | In the Go API process |
| OCR engine | Tesseract CLI (not CGO/gosseract) |
| Geometry | Image-space axis-aligned boxes from OCR word boxes |
| Formats | PNG, JPEG, WebP |
| Size limit | 10 MiB image bytes (separate from ASCII limit) |
| Response | Entity type/sub_type/hash + box; plus `ocr_hash` and `bytes_processed` |
| Language / tessdata | English only; `eng.traineddata` vendored in the container |
| Go build | Keep `CGO_ENABLED=0`; exec `tesseract` binary |

## API contract

### Request

- **Method/path:** `POST /api/v1/find/image`
- **Content-Type:** `multipart/form-data`
- **Part:** exactly one part named `input`
- **Accepted part media types:** `image/png`, `image/jpeg`, `image/webp`
- **Omitted part Content-Type:** allowed when magic-byte sniff identifies PNG, JPEG, or WebP
- **Max image bytes:** `10_485_760` (configurable)

Same rate limiting, readiness, and no-body-logging posture as `/api/v1/find/ascii`.

### Success response (`200`)

```json
{
  "ocr_hash": "lowercase HMAC-SHA-256 of OCR ASCII bytes",
  "bytes_processed": 1234,
  "elapsed_time_ms": 45,
  "detected_entities": [
    {
      "type": "pii",
      "sub_type": "email",
      "entity_hash": "lowercase HMAC-SHA-256 of entity OCR bytes",
      "box": { "x": 10, "y": 20, "width": 120, "height": 18 }
    }
  ]
}
```

- `ocr_hash` covers the full OCR ASCII string used for detection (empty string if OCR finds no text).
- `bytes_processed` is the byte length of that OCR ASCII string (not the image size).
- `box` uses integer pixel coordinates with origin at the image top-left.
- `width` and `height` are positive when a box is emitted.
- Matched values and OCR plaintext are never returned.
- Entity list uses the same type/sub_type vocabulary as ascii find (including kitchen-sink model subtypes once shipped).

### Errors (`application/problem+json`)

| Condition | Status | Notes |
|---|---|---|
| Missing/empty/malformed multipart | 400 | Same family as ascii |
| Image exceeds configured max | 413 | |
| Unsupported media type / not PNG/JPEG/WebP | 415 | |
| OCR text contains bytes outside platform ASCII | 422 | HT, LF, CR, `0x20`–`0x7E` only |
| Tesseract binary missing or OCR hard failure | 503 | |
| OCR or detection deadline exceeded | 504 | |
| Inference invalid / unavailable | 502 / 503 | Existing mapping |
| Empty OCR text | 200 | Empty `detected_entities`; `ocr_hash` of empty input |

## Processing pipeline

```text
multipart image
  -> validate type + size (magic sniff)
  -> tesseract CLI (eng, TSV stdout, bundled tessdata)
  -> parse tokens (text, box, confidence)
  -> build ASCII OCR string + per-token byte spans
  -> ASCII validate
  -> Detector.Detect (existing regex + model merge)
  -> map each entity [start,end) onto overlapping token boxes
  -> HMAC digests (ocr_hash + entity_hash)
  -> JSON response
  -> wipe temps / clear buffers
```

### OCR execution

- Invoke configurable binary (`PIISSER_TESSERACT_BIN`, default `tesseract`) with `--tessdata-dir` pointing at vendored English data (`PIISSER_TESSDATA_DIR`).
- Request TSV output to obtain word-level bounding boxes.
- Apply an OCR-specific timeout (config), independent of but composable with inference timeout.
- Never log image bytes, temp paths containing content, OCR text, or entity values.

### Span → box mapping

1. While joining OCR tokens into the detection string, record each token’s half-open byte range `[start,end)` in that string and its image box `(x, y, w, h)`.
2. For each detected entity span, select tokens whose ranges overlap the entity span.
3. Emit the axis-aligned union of those token boxes.
4. If no token overlaps the entity span, **omit** that entity from the image response (do not invent geometry).

### ASCII contract

Detection input remains the platform ASCII set. If OCR yields unsupported bytes, fail with 422 rather than silently stripping (avoids shifting spans / hashes).

## Configuration

| Env | Default | Purpose |
|---|---|---|
| `PIISSER_MAX_IMAGE_BYTES` | `10485760` | Max raw image part size |
| `PIISSER_TESSERACT_BIN` | `tesseract` | CLI path |
| `PIISSER_TESSDATA_DIR` | bundled path | Directory containing `eng.traineddata` |
| `PIISSER_OCR_TIMEOUT` | e.g. `10s` | OCR subprocess deadline |

ASCII `PIISSER_MAX_INPUT_BYTES` remains unchanged and does not govern images. After OCR, the OCR string must still fit whatever detection path limits apply (if OCR text exceeds ASCII max input, treat as 413 or 422 — **prefer 413** with a clear problem detail that OCR text exceeded the detection input limit).

## Deploy

- API container moves off `distroless/static` to a Debian slim (or equivalent) runtime image.
- Install `tesseract-ocr` (and dependencies).
- Vendor `eng.traineddata` into the image; do not download at runtime.
- Go binary may remain statically built with `CGO_ENABLED=0` because OCR is via exec, not linked libtesseract.
- Document the Tesseract runtime requirement in API/README and Dockerfile comments only where necessary for operators.

Local/dev: docker-compose API service must include the same tessdata + binary.

## Code shape (intended packages)

- `api/internal/ingest` — image multipart reader + magic sniff (or sibling `ingest/image.go`)
- `api/internal/ocr` — Tesseract runner interface, TSV parser, token→text builder (fakeable for tests)
- `api/internal/httpapi` — `findImage` handler, OpenAPI path, response DTO with `box`
- `api/internal/domain` — image response / box types (keep ascii `Response` intact; shared entity hash helpers)
- `deploy/docker/api.Dockerfile` — Debian + tesseract + tessdata
- Helm/values — new env knobs when applicable

Detection service (`Detect`) is reused unchanged.

## Testing

- Unit: TSV fixtures → text + token spans + box unions; no real Tesseract required (inject fake runner).
- Handler: format/limit/media-type errors; empty OCR; mapping with stub detector; ensure response never contains OCR plaintext.
- OpenAPI contract for `/api/v1/find/image` and box schema.
- Optional build-tagged integration test that runs only when `tesseract` + tessdata are present.

## Non-goals

- Multi-language OCR or runtime language packs beyond English.
- Returning OCR plaintext or image-coordinate heatmaps.
- CGO / gosseract linkage.
- PDF or TIFF ingest in this pass.
- Client-side image decoding for detection (OCR text only).

## Risks and mitigations

| Risk | Mitigation |
|---|---|
| Heavier API image | Accept Debian slim; document size |
| OCR span/box mismatch | Conservative overlap union; drop unmapped entities |
| Temp file leakage | Private dirs, defer wipe, clear buffers |
| Tesseract not installed in some envs | Fake runner in unit tests; 503 when binary missing in prod |
| Non-ASCII OCR | Hard 422 |

## Implementation follow-up

After this spec is accepted, produce an implementation plan under `docs/superpowers/plans/` covering ingest, OCR package, handler/OpenAPI, Dockerfile/compose, and tests.
