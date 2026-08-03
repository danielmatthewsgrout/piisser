# Find Image OCR Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ship `POST /api/v1/find/image` that OCRs PNG/JPEG/WebP via the Tesseract CLI, runs the existing ASCII detection pipeline on the OCR text, and returns privacy-preserving entity hashes with image-space bounding boxes.

**Architecture:** Add an image multipart ingest path and a fakeable `ocr` package that execs `tesseract` for TSV word boxes, builds ASCII text with byte spans, then reuses `Detector.Detect`. Map entity spans onto unioned OCR token boxes. Keep Go `CGO_ENABLED=0`; move the API container to Debian slim with vendored `eng.traineddata`.

**Tech Stack:** Go 1.26, stdlib `os/exec`, Tesseract OCR CLI, existing detection/HMAC stack, OpenAPI 3.1, Docker/Helm.

## Global Constraints

- Spec: `docs/superpowers/specs/2026-08-03-find-image-ocr-design.md`
- Endpoint: `POST /api/v1/find/image` multipart part `input`
- Formats: PNG, JPEG, WebP (magic sniff if Content-Type omitted)
- Max image bytes default: `10485760`
- OCR: English only; Tesseract CLI; vendored `eng.traineddata`; no CGO/gosseract
- Never return OCR plaintext or matched PII values
- Response includes `ocr_hash`, `bytes_processed` (OCR text length), `elapsed_time_ms`, entities with `type`/`sub_type`/`entity_hash`/`box`
- Box: integer pixels, origin top-left, positive width/height
- Unmapped entities (no overlapping OCR tokens) are omitted
- Platform ASCII for OCR text: HT, LF, CR, `0x20`–`0x7E`; else 422
- Empty OCR → 200 empty entities + hash of empty bytes
- OCR text longer than `MaxInputBytes` → 413
- No body/OCR/image logging; clear buffers; wipe temps
- Do not add explanatory code comments unless required
- Commit only when a task step says to commit

## File map

```text
api/internal/domain/entity.go              Box + ImageResponse (+ ImageDetectedEntity)
api/internal/config/settings.go            MaxImageBytes, TesseractBin, TessdataDir, OCRTimeout
api/internal/config/settings_test.go       Defaults/validation
api/internal/ingest/image.go               ReadImage multipart + magic sniff
api/internal/ingest/image_test.go
api/internal/ocr/types.go                  Token, Result, Runner interface
api/internal/ocr/tsv.go                    Parse TSV + build text/spans
api/internal/ocr/tsv_test.go
api/internal/ocr/tesseract.go              CLI runner
api/internal/ocr/map.go                    Span→box union
api/internal/ocr/map_test.go
api/internal/httpapi/handler.go            findImage
api/internal/httpapi/handler_test.go       Image handler tests
api/internal/httpapi/router.go             Route registration
api/internal/httpapi/openapi.json          Path + schemas
api/internal/httpapi/openapi_test.go
api/cmd/piisser/main.go                    Wire OCR runner into handler
deploy/docker/api.Dockerfile               Debian + tesseract + tessdata
deploy/tessdata/eng.traineddata            Vendored English model (or fetch script in Dockerfile COPY from known path)
deploy/helm/piisser/values.yaml            New env knobs
deploy/helm/piisser/templates/deployment.yaml
docker-compose.yml                         Ensure API image has OCR deps
docs/superpowers/specs/2026-08-02-piisser-platform-design.md  Short amendment note
```

---

### Task 1: Domain types for image responses

**Files:**
- Modify: `api/internal/domain/entity.go`
- Create: `api/internal/domain/image_test.go`

**Interfaces:**
- Produces:
  - `type Box struct { X, Y, Width, Height int }` with JSON tags `x`,`y`,`width`,`height`
  - `type ImageDetectedEntity struct { Type, SubType, EntityHash string fields + Box Box }` — use same `EntityType`/`SubType` types as ascii; **no** `start`/`end` in JSON
  - `type ImageResponse struct { OCRHash string; BytesProcessed int; ElapsedTimeMs int64; DetectedEntities []ImageDetectedEntity }`

- [ ] **Step 1: Write failing domain JSON shape test**

Create `api/internal/domain/image_test.go`:

```go
package domain_test

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/danielmatthewsgrout/piisser/api/internal/domain"
)

func TestImageResponseJSONOmitsTextOffsetsAndValues(t *testing.T) {
	resp := domain.ImageResponse{
		OCRHash:        "aa",
		BytesProcessed: 4,
		ElapsedTimeMs:  1,
		DetectedEntities: []domain.ImageDetectedEntity{{
			Type:       domain.EntityTypePII,
			SubType:    domain.SubTypeEmail,
			EntityHash: "bb",
			Box:        domain.Box{X: 1, Y: 2, Width: 3, Height: 4},
		}},
	}
	raw, err := json.Marshal(resp)
	if err != nil {
		t.Fatal(err)
	}
	s := string(raw)
	for _, leak := range []string{`"start"`, `"end"`, "ada@", "plaintext"} {
		if strings.Contains(s, leak) {
			t.Fatalf("unexpected %q in %s", leak, s)
		}
	}
	if !strings.Contains(s, `"ocr_hash"`) || !strings.Contains(s, `"box"`) {
		t.Fatalf("missing fields: %s", s)
	}
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd api && go test ./internal/domain -count=1`

Expected: FAIL (types missing).

- [ ] **Step 3: Add types to `entity.go`**

```go
type Box struct {
	X      int `json:"x"`
	Y      int `json:"y"`
	Width  int `json:"width"`
	Height int `json:"height"`
}

type ImageDetectedEntity struct {
	Type       EntityType `json:"type"`
	SubType    SubType    `json:"sub_type"`
	EntityHash string     `json:"entity_hash"`
	Box        Box        `json:"box"`
}

type ImageResponse struct {
	OCRHash          string                `json:"ocr_hash"`
	BytesProcessed   int                   `json:"bytes_processed"`
	ElapsedTimeMs    int64                 `json:"elapsed_time_ms"`
	DetectedEntities []ImageDetectedEntity `json:"detected_entities"`
}
```

Keep existing `Response` / `DetectedEntity` unchanged.

- [ ] **Step 4: Run test to verify it passes**

Run: `cd api && go test ./internal/domain -count=1`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add api/internal/domain/entity.go api/internal/domain/image_test.go
git commit -m "Add image detection response domain types"
```

---

### Task 2: Config knobs for image OCR

**Files:**
- Modify: `api/internal/config/settings.go`
- Modify: `api/internal/config/settings_test.go`

**Interfaces:**
- Produces on `Settings`: `MaxImageBytes int64`, `TesseractBin string`, `TessdataDir string`, `OCRTimeout time.Duration`
- Defaults: `10485760`, `tesseract`, empty tessdata dir (runner resolves), `10 * time.Second`
- Env: `PIISSER_MAX_IMAGE_BYTES`, `PIISSER_TESSERACT_BIN`, `PIISSER_TESSDATA_DIR`, `PIISSER_OCR_TIMEOUT`

- [ ] **Step 1: Extend settings tests**

```go
func TestImageOCRSettingsDefaults(t *testing.T) {
	// use existing Load harness with temp HMAC key file as other tests do
	settings, err := Load(envWithHMAC(t, map[string]string{}))
	if err != nil {
		t.Fatal(err)
	}
	if settings.MaxImageBytes != 10_485_760 {
		t.Fatalf("MaxImageBytes %d", settings.MaxImageBytes)
	}
	if settings.TesseractBin != "tesseract" {
		t.Fatalf("TesseractBin %q", settings.TesseractBin)
	}
	if settings.OCRTimeout != 10*time.Second {
		t.Fatalf("OCRTimeout %v", settings.OCRTimeout)
	}
}

func TestImageOCRSettingsRejectNonPositiveMaxImageBytes(t *testing.T) {
	_, err := Load(envWithHMAC(t, map[string]string{"PIISSER_MAX_IMAGE_BYTES": "0"}))
	if err == nil || !strings.Contains(err.Error(), "PIISSER_MAX_IMAGE_BYTES") {
		t.Fatalf("got %v", err)
	}
}
```

Adapt `envWithHMAC` to whatever helper already exists in `settings_test.go` (create a small helper if missing).

- [ ] **Step 2: Run tests to verify failure**

Run: `cd api && go test ./internal/config -run ImageOCR -count=1`

Expected: FAIL (fields missing).

- [ ] **Step 3: Implement settings fields + validation**

Add fields and parsing mirroring existing int/duration patterns. Validate `MaxImageBytes > 0` and `OCRTimeout > 0`. Allow empty `TessdataDir` (means rely on process environment / tesseract defaults in non-container runs).

- [ ] **Step 4: Run config tests**

Run: `cd api && go test ./internal/config -count=1`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add api/internal/config/settings.go api/internal/config/settings_test.go
git commit -m "Add image OCR configuration settings"
```

---

### Task 3: Image multipart ingest + magic sniff

**Files:**
- Create: `api/internal/ingest/image.go`
- Create: `api/internal/ingest/image_test.go`
- Modify: `api/internal/ingest/multipart.go` only if needed to share `readRequest` helpers (prefer reuse without breaking `ReadASCII`)

**Interfaces:**
- Produces: `func ReadImage(w http.ResponseWriter, r *http.Request, maxImage, overhead int64) ([]byte, error)`
- Errors: existing `ErrMalformed`, `ErrEmpty`, `ErrTooLarge`, `ErrUnsupportedMediaType`
- Accepts part types `image/png`, `image/jpeg`, `image/webp`, or empty type when sniff matches

- [ ] **Step 1: Write failing ingest tests**

Use tiny valid file headers:

```go
var (
	pngHeader  = []byte{0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a}
	jpegHeader = []byte{0xff, 0xd8, 0xff, 0xd9} // minimal for sniff of SOI; pad if needed
	webpHeader = []byte("RIFF....WEBP")         // set size bytes correctly in test helper
)

func TestReadImageAcceptsPNG(t *testing.T) { /* multipart part input image/png */ }
func TestReadImageSniffsJPEGWhenTypeOmitted(t *testing.T) { /* empty Content-Type on part */ }
func TestReadImageRejectsGIF(t *testing.T) { /* expect ErrUnsupportedMediaType */ }
func TestReadImageRejectsTooLarge(t *testing.T) { /* maxImage small */ }
```

Build multipart bodies the same way as `multipart_test.go`.

- [ ] **Step 2: Run tests to verify failure**

Run: `cd api && go test ./internal/ingest -run ReadImage -count=1`

Expected: FAIL (`ReadImage` undefined).

- [ ] **Step 3: Implement `ReadImage` + sniff**

```go
func sniffImage(data []byte) (string, bool) {
	switch {
	case len(data) >= 8 && bytes.Equal(data[:8], []byte{0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a}):
		return "image/png", true
	case len(data) >= 3 && data[0] == 0xff && data[1] == 0xd8 && data[2] == 0xff:
		return "image/jpeg", true
	case len(data) >= 12 && string(data[:4]) == "RIFF" && string(data[8:12]) == "WEBP":
		return "image/webp", true
	default:
		return "", false
	}
}
```

Validate declared Content-Type against sniff when both present; if they disagree, return `ErrUnsupportedMediaType`.

- [ ] **Step 4: Run ingest tests**

Run: `cd api && go test ./internal/ingest -count=1`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add api/internal/ingest/image.go api/internal/ingest/image_test.go
git commit -m "Add multipart image ingest with magic sniffing"
```

---

### Task 4: OCR TSV parse, text build, and box mapping

**Files:**
- Create: `api/internal/ocr/types.go`
- Create: `api/internal/ocr/tsv.go`
- Create: `api/internal/ocr/map.go`
- Create: `api/internal/ocr/tsv_test.go`
- Create: `api/internal/ocr/map_test.go`

**Interfaces:**
- Produces:
  - `type Box` — either re-export/use `domain.Box` (prefer `domain.Box` to avoid drift)
  - `type Token struct { Text string; Start, End int; Box domain.Box }`
  - `type Result struct { Text []byte; Tokens []Token }`
  - `func ParseTSV(tsv []byte) (Result, error)`
  - `func MapEntities(tokens []Token, entities []domain.DetectedEntity) []domain.ImageDetectedEntity` — drops unmapped; copies type/sub_type/hash; unions boxes
  - Errors: `var ErrInvalidTSV = errors.New("invalid tsv")` and ensure caller can ASCII-check `Result.Text`

- [ ] **Step 1: Write failing TSV + mapping tests**

```go
const sampleTSV = `level	page_num	block_num	par_num	line_num	word_num	left	top	width	height	conf	text
5	1	1	1	1	1	10	20	40	12	95	Ada
5	1	1	1	1	2	55	20	70	12	96	Lovelace
`

func TestParseTSVBuildsTextAndSpans(t *testing.T) {
	result, err := ParseTSV([]byte(sampleTSV))
	if err != nil {
		t.Fatal(err)
	}
	if string(result.Text) != "Ada Lovelace" {
		t.Fatalf("text %q", result.Text)
	}
	if result.Tokens[0].Start != 0 || result.Tokens[0].End != 3 {
		t.Fatalf("token0 %#v", result.Tokens[0])
	}
	if result.Tokens[1].Start != 4 || result.Tokens[1].End != 12 {
		t.Fatalf("token1 %#v", result.Tokens[1])
	}
}

func TestMapEntitiesUnionsOverlappingBoxes(t *testing.T) {
	tokens := []Token{
		{Text: "Ada", Start: 0, End: 3, Box: domain.Box{X: 10, Y: 20, Width: 40, Height: 12}},
		{Text: "Lovelace", Start: 4, End: 12, Box: domain.Box{X: 55, Y: 20, Width: 70, Height: 12}},
	}
	entities := []domain.DetectedEntity{{
		Type: domain.EntityTypePII, SubType: domain.SubTypePerson,
		Start: 0, End: 12, EntityHash: "hh",
	}}
	got := MapEntities(tokens, entities)
	if len(got) != 1 {
		t.Fatalf("%#v", got)
	}
	if got[0].Box != (domain.Box{X: 10, Y: 20, Width: 115, Height: 12}) {
		t.Fatalf("box %#v", got[0].Box)
	}
}

func TestMapEntitiesDropsUnmapped(t *testing.T) {
	got := MapEntities(nil, []domain.DetectedEntity{{Start: 0, End: 1, EntityHash: "x"}})
	if len(got) != 0 {
		t.Fatalf("%#v", got)
	}
}
```

Join words on the same line with a single space; insert `\n` when `line_num` increases (keep deterministic and documented in code via clear naming, not comments).

- [ ] **Step 2: Run tests to verify failure**

Run: `cd api && go test ./internal/ocr -count=1`

Expected: FAIL

- [ ] **Step 3: Implement parse + map**

Skip TSV rows with empty `text` or `level != 5` (word level). Ignore `conf` of `-1` if present. Validate OCR text with `ingest.IsASCII` in a helper `func ValidateASCII(text []byte) error` returning `ingest.ErrUnsupportedASCII`, called by the handler (or by `ParseTSV` — prefer handler so ParseTSV stays pure).

Union box algorithm:

```go
minX, minY := first.X, first.Y
maxX, maxY := first.X+first.Width, first.Y+first.Height
// expand with each overlapping token
```

- [ ] **Step 4: Run OCR package tests**

Run: `cd api && go test ./internal/ocr -count=1`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add api/internal/ocr
git commit -m "Add OCR TSV parsing and entity box mapping"
```

---

### Task 5: Tesseract CLI runner

**Files:**
- Create: `api/internal/ocr/runner.go` (interface)
- Create: `api/internal/ocr/tesseract.go`
- Create: `api/internal/ocr/tesseract_test.go` (fake command / stub)

**Interfaces:**
- Produces:
  - `type Runner interface { Run(ctx context.Context, image []byte) (Result, error) }`
  - `type Tesseract struct { Bin, TessdataDir string; Timeout time.Duration; Exec execFunc }`
  - `func (t Tesseract) Run(ctx context.Context, image []byte) (Result, error)`
  - Errors: `var ErrUnavailable = errors.New("ocr unavailable")` for missing binary / non-zero exit

- [ ] **Step 1: Write failing runner unit test with stub exec**

Inject an `execFunc` that asserts args contain `tsv`, `-l`, `eng`, `--tessdata-dir`, and returns sample TSV on stdout.

```go
func TestTesseractRunParsesStdoutTSV(t *testing.T) {
	runner := Tesseract{
		Bin: "tesseract", TessdataDir: "/tessdata", Timeout: time.Second,
		Exec: func(ctx context.Context, name string, args []string) (stdout []byte, err error) {
			return []byte(sampleTSV), nil
		},
	}
	result, err := runner.Run(context.Background(), pngHeader)
	if err != nil {
		t.Fatal(err)
	}
	if string(result.Text) != "Ada Lovelace" {
		t.Fatalf("%q", result.Text)
	}
}

func TestTesseractRunMissingBinary(t *testing.T) {
	runner := Tesseract{Bin: "tesseract", Exec: func(ctx context.Context, name string, args []string) ([]byte, error) {
		return nil, os.ErrNotExist
	}}
	_, err := runner.Run(context.Background(), pngHeader)
	if !errors.Is(err, ErrUnavailable) {
		t.Fatalf("got %v", err)
	}
}
```

- [ ] **Step 2: Run tests to verify failure**

Run: `cd api && go test ./internal/ocr -run Tesseract -count=1`

Expected: FAIL

- [ ] **Step 3: Implement runner**

Write image bytes to a temp file under `os.MkdirTemp`, run:

`tesseract <img> stdout tsv -l eng --tessdata-dir <dir>`

when `TessdataDir != ""`. Honor `ctx` + timeout. Always remove temp file/`Clear` image buffer copies in `defer`. On failure return `ErrUnavailable` (or wrap context deadline separately so handler maps 504).

Prefer:

```go
if errors.Is(ctx.Err(), context.DeadlineExceeded) {
  return Result{}, context.DeadlineExceeded
}
```

- [ ] **Step 4: Run OCR tests**

Run: `cd api && go test ./internal/ocr -count=1`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add api/internal/ocr
git commit -m "Add fakeable Tesseract CLI OCR runner"
```

---

### Task 6: HTTP handler, router, OpenAPI

**Files:**
- Modify: `api/internal/httpapi/handler.go`
- Modify: `api/internal/httpapi/handler_test.go`
- Modify: `api/internal/httpapi/router.go`
- Modify: `api/internal/httpapi/openapi.json`
- Modify: `api/internal/httpapi/openapi_test.go`
- Modify: `api/cmd/piisser/main.go` (wire runner)

**Interfaces:**
- Consumes: `ingest.ReadImage`, `ocr.Runner`, `Detector.Detect`, digester via detection service response hashes
- Handler builds `domain.ImageResponse`:
  - `OCRHash` = digester over OCR text (detection service already hashes input as `InputHash` — for images set `ocr_hash` from that or re-hash; prefer use `resp.InputHash` renamed in image DTO as `ocr_hash`)
  - Map `resp.DetectedEntities` through `ocr.MapEntities`
  - If OCR text length > `settings.MaxInputBytes`, return 413 before detect

Note: `detection.Service` returns ascii `Response` with `start`/`end`. Image handler must not JSON-encode those; convert via `MapEntities` using tokens from OCR result.

Extend `handler` struct:

```go
type handler struct {
	settings  config.Settings
	detector  Detector
	readiness ReadinessChecker
	ocr       ocr.Runner
}
```

- [ ] **Step 1: Write failing handler + OpenAPI tests**

```go
type stubOCR struct{ result ocr.Result; err error }
func (s stubOCR) Run(ctx context.Context, image []byte) (ocr.Result, error) {
	return s.result, s.err
}

func TestFindImageReturnsBoxesWithoutPlaintext(t *testing.T) {
	// stub OCR text "Ada Lovelace" with tokens/boxes
	// stub detector returns person 0:12 with hash
	// POST multipart PNG
	// assert 200, ocr_hash set, box present, body lacks "Ada" and "Lovelace"
}

func TestFindImageUnavailableOCR(t *testing.T) {
	// ocr.ErrUnavailable → 503
}
```

OpenAPI test: `doc.Paths.Find("/api/v1/find/image")` exists; response schema has `box` and `ocr_hash`; no requirement to return OCR text.

- [ ] **Step 2: Run tests to verify failure**

Run: `cd api && go test ./internal/httpapi -run 'FindImage|OpenAPI' -count=1`

Expected: FAIL

- [ ] **Step 3: Implement handler + route + OpenAPI + main wiring**

```go
func (h *handler) findImage(w http.ResponseWriter, r *http.Request) {
	started := time.Now()
	image, err := ingest.ReadImage(w, r, h.settings.MaxImageBytes, h.settings.MultipartOverheadBytes)
	if err != nil { writeProblem(w, mapError(err)); return }
	defer security.Clear(image)

	ocrCtx, cancel := context.WithTimeout(r.Context(), h.settings.OCRTimeout)
	defer cancel()
	ocrResult, err := h.ocr.Run(ocrCtx, image)
	if err != nil { writeProblem(w, mapOCRError(err)); return }
	defer security.Clear(ocrResult.Text)

	if !ingest.IsASCII(ocrResult.Text) {
		writeProblem(w, mapError(ingest.ErrUnsupportedASCII)); return
	}
	if int64(len(ocrResult.Text)) > h.settings.MaxInputBytes {
		writeProblem(w, mapError(ingest.ErrTooLarge)); return
	}

	detectCtx, cancelDetect := context.WithTimeout(r.Context(), h.settings.InferenceTimeout)
	defer cancelDetect()
	resp, err := h.detector.Detect(detectCtx, ocrResult.Text)
	if err != nil { writeProblem(w, mapError(err)); return }

	out := domain.ImageResponse{
		OCRHash:          resp.InputHash,
		BytesProcessed:   len(ocrResult.Text),
		ElapsedTimeMs:    time.Since(started).Milliseconds(),
		DetectedEntities: ocr.MapEntities(ocrResult.Tokens, resp.DetectedEntities),
	}
	if out.DetectedEntities == nil {
		out.DetectedEntities = []domain.ImageDetectedEntity{}
	}
	writeJSON(w, http.StatusOK, out)
}
```

Add `mapOCRError` for `ocr.ErrUnavailable` → 503 and deadlines → 504.

Register: `mux.Handle("POST /api/v1/find/image", findImage)`.

- [ ] **Step 4: Run httpapi + related tests**

Run: `cd api && go test ./internal/httpapi ./internal/ocr ./internal/ingest ./internal/config ./internal/domain -count=1`

Expected: PASS (skip packages that fail on Windows unix limits if unrelated).

- [ ] **Step 5: Commit**

```bash
git add api/internal/httpapi api/cmd/piisser/main.go
git commit -m "Add POST /api/v1/find/image OCR detection endpoint"
```

---

### Task 7: Docker, tessdata, Helm, compose

**Files:**
- Modify: `deploy/docker/api.Dockerfile`
- Create: `deploy/tessdata/README.md` explaining `eng.traineddata` must be present (and add the file via Dockerfile `ADD` from Tessdata release **or** commit a fetch step at build time that is pinned)
- Modify: `deploy/helm/piisser/values.yaml`, `templates/deployment.yaml`, `values.schema.json` if present
- Modify: `docker-compose.yml` if env passthrough needed
- Modify: `docs/superpowers/specs/2026-08-02-piisser-platform-design.md` — short note pointing at find/image design

**Pinned tessdata approach (required):** In Dockerfile, download a **pinned** `eng.traineddata` checksummed URL during build into `/usr/share/tessdata/eng.traineddata` (do not rely on mutable “latest”). Record URL + sha256 in the Dockerfile.

- [ ] **Step 1: Rewrite API Dockerfile**

```dockerfile
FROM golang:1.26.5-bookworm AS build
WORKDIR /src
COPY api/go.mod api/go.sum ./
RUN go mod download
COPY api/ ./
RUN CGO_ENABLED=0 go build -trimpath -ldflags="-s -w" -o /out/piisser ./cmd/piisser

FROM debian:bookworm-slim
RUN apt-get update \
 && apt-get install -y --no-install-recommends tesseract-ocr ca-certificates \
 && rm -rf /var/lib/apt/lists/*
# pin + verify eng.traineddata (fill exact URL and sha256 in implementation)
COPY --from=build /out/piisser /piisser
ENV PIISSER_TESSERACT_BIN=/usr/bin/tesseract \
    PIISSER_TESSDATA_DIR=/usr/share/tesseract-ocr/5/tessdata
USER nobody
EXPOSE 8080
ENTRYPOINT ["/piisser"]
```

If Debian’s `tesseract-ocr` package already ships `eng.traineddata`, prefer that path and document it — still verify file exists in image build (`RUN test -f ...`).

- [ ] **Step 2: Helm/env wiring**

Add values:

```yaml
api:
  env:
    PIISSER_MAX_IMAGE_BYTES: "10485760"
    PIISSER_OCR_TIMEOUT: "10s"
    PIISSER_TESSERACT_BIN: "/usr/bin/tesseract"
    PIISSER_TESSDATA_DIR: "/usr/share/tesseract-ocr/5/tessdata"
```

Wire into deployment env from values.

- [ ] **Step 3: Update platform design note**

Add a short subsection: image ingest via `/api/v1/find/image`; link to `2026-08-03-find-image-ocr-design.md`.

- [ ] **Step 4: Validate helm templates if tests exist**

Run: `python -m pytest tests/test_helm_contract.py -q` from repo root if that suite is available; otherwise `helm template` when helm exists.

- [ ] **Step 5: Commit**

```bash
git add deploy docker-compose.yml docs/superpowers/specs/2026-08-02-piisser-platform-design.md
git commit -m "Ship Tesseract runtime for find/image API"
```

---

### Task 8: End-to-end verification notes + optional integration test

**Files:**
- Create: `api/internal/ocr/tesseract_integration_test.go` with `//go:build tesseract`
- Modify: `README.md` only if it documents API endpoints (keep minimal)

**Interfaces:**
- Integration test runs only with `-tags tesseract` when binary exists

- [ ] **Step 1: Add build-tagged integration test**

```go
//go:build tesseract

func TestTesseractBinaryOCRSmoke(t *testing.T) {
	if _, err := exec.LookPath("tesseract"); err != nil {
		t.Skip("tesseract not installed")
	}
	// load a tiny fixture PNG with printed ASCII "Ada"
	// run real Tesseract runner
	// assert text contains Ada (ASCII) and at least one token box
}
```

- [ ] **Step 2: Run default unit tests (no tag)**

Run: `cd api && go test ./internal/ocr ./internal/httpapi ./internal/ingest ./internal/config ./internal/domain ./internal/detection ./internal/inference -count=1`

Expected: PASS without requiring Tesseract installed.

- [ ] **Step 3: Commit**

```bash
git add api/internal/ocr/tesseract_integration_test.go README.md
git commit -m "Add optional Tesseract integration smoke test"
```

---

## Spec coverage checklist

| Spec requirement | Task |
|---|---|
| `POST /api/v1/find/image` multipart | 6 |
| PNG/JPEG/WebP + 10 MiB | 2, 3 |
| Tesseract CLI eng + tessdata | 5, 7 |
| Image boxes from OCR tokens | 4, 6 |
| `ocr_hash` / no plaintext | 1, 6 |
| Error mapping 400/413/415/422/503/504 | 6 |
| Empty OCR 200 | 6 |
| OCR text > MaxInputBytes → 413 | 6 |
| CGO_ENABLED=0 + Debian image | 7 |
| Fakeable unit tests | 4, 5, 6 |
| Helm/compose env | 7 |

## Self-review notes

- No TBD placeholders; tessdata pin must be filled with a concrete URL/sha or package path during Task 7 implementation (Debian package path preferred when present).
- Image response deliberately omits `start`/`end`; ascii `Response` unchanged.
- Detection service reused; hashing via existing digester through `InputHash` → `ocr_hash`.
