# PiiSSER Go API implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the stateless Go gateway that accepts bounded multipart ASCII, runs regex and model detection, and returns only spans and keyed digests.

**Architecture:** The gateway uses focused internal packages for configuration, ingestion, regex rules, inference, merging, limits, security, and HTTP. It streams multipart input without disk-spilling helpers and sends raw bytes to the loopback ML service from the preceding plan.

**Tech stack:** Go 1.26.5, standard `net/http`, `golang.org/x/time/rate`, embedded Swagger UI from `github.com/swaggest/swgui/v5emb`, and `github.com/getkin/kin-openapi` for contract tests.

## Global constraints

- Expose `POST /api/v1/find/ascii`.
- Require exactly one multipart part named `input`.
- Accept `text/plain`, `application/octet-stream`, or an omitted part content type.
- Limit content to 1 MiB and complete multipart bodies to that limit plus 64 KiB.
- Accept horizontal tab, line feed, carriage return, and bytes `0x20` through `0x7e`.
- Return zero-based half-open byte ranges.
- Use lowercase HMAC-SHA-256 digests with a key of at least 32 decoded bytes.
- Apply 60 requests per minute per source, burst 10, bounded source entries, bounded concurrency, and a 5-second inference timeout by default.
- Ignore forwarding headers unless the direct peer is in a configured trusted-proxy CIDR.
- Return no partial regex result when model inference fails.
- Never log request bodies, response bodies, entity values, digests, source addresses, or inference payloads.
- Keep imports at module scope.
- Do not add explanatory code comments unless the code cannot be understood without one.
- Do not create git commits unless the user separately requests them.

## File map

```text
api/
  go.mod
  go.sum
  cmd/piisser/main.go
  internal/config/settings.go
  internal/config/settings_test.go
  internal/domain/entity.go
  internal/patterns/config.go
  internal/patterns/detector.go
  internal/patterns/validators.go
  internal/patterns/default.json
  internal/patterns/patterns_test.go
  internal/ingest/ascii.go
  internal/ingest/multipart.go
  internal/ingest/multipart_test.go
  internal/security/digest.go
  internal/security/digest_test.go
  internal/inference/client.go
  internal/inference/client_test.go
  internal/detection/merge.go
  internal/detection/service.go
  internal/detection/service_test.go
  internal/limits/source.go
  internal/limits/limiter.go
  internal/limits/middleware.go
  internal/limits/limits_test.go
  internal/httpapi/problem.go
  internal/httpapi/handler.go
  internal/httpapi/router.go
  internal/httpapi/logging.go
  internal/httpapi/openapi.json
  internal/httpapi/handler_test.go
  internal/httpapi/openapi_test.go
```

---

### Task 1: Create the Go module, domain types, and strict settings

**Files:**
- Create: `api/go.mod`
- Create: `api/go.sum`
- Create: `api/internal/domain/entity.go`
- Create: `api/internal/config/settings.go`
- Create: `api/internal/config/settings_test.go`

**Interfaces:**
- Produces: `domain.Candidate`, `domain.DetectedEntity`, `domain.Response`, and enum constants.
- Produces: `config.Load(getenv func(string) string) (Settings, error)`.
- `Settings` provides parsed durations, limits, URLs, decoded HMAC key bytes, and trusted proxy networks.

- [ ] **Step 1: Initialize the module and add current dependencies**

Run:

```bash
mkdir -p api
cd api
go mod init github.com/danielmatthewsgrout/piisser/api
go get golang.org/x/time/rate
go get golang.org/x/sys/unix
go get github.com/swaggest/swgui/v5emb
go get github.com/getkin/kin-openapi/openapi3
```

Expected: `go.mod` declares Go 1.26 and `go.sum` contains resolved current releases.

- [ ] **Step 2: Write failing settings tests**

Cover defaults, a valid base64 key file, a missing key file, decoded keys shorter than 32 bytes, malformed integers and durations, invalid inference URLs, non-loopback inference hosts, invalid CIDRs, and invalid limit relationships:

```go
func TestLoadUsesSecureDefaults(t *testing.T) {
	keyFile := writeKeyFile(t, bytes.Repeat([]byte{1}, 32))
	settings, err := Load(env(map[string]string{
		"PIISSER_HMAC_KEY_FILE": keyFile,
	}))
	if err != nil {
		t.Fatal(err)
	}
	if settings.ListenAddress != ":8080" {
		t.Fatalf("unexpected listen address %q", settings.ListenAddress)
	}
	if settings.MaxInputBytes != 1_048_576 {
		t.Fatalf("unexpected input limit %d", settings.MaxInputBytes)
	}
	if settings.MultipartOverheadBytes != 65_536 {
		t.Fatalf("unexpected multipart overhead %d", settings.MultipartOverheadBytes)
	}
	if settings.InferenceTimeout != 5*time.Second {
		t.Fatalf("unexpected timeout %s", settings.InferenceTimeout)
	}
	if settings.RequestsPerMinute != 60 || settings.RateBurst != 10 {
		t.Fatalf("unexpected rate settings: %#v", settings)
	}
	if settings.MaxConcurrent != 32 {
		t.Fatalf("unexpected concurrency limit %d", settings.MaxConcurrent)
	}
}

func TestLoadRejectsNonLoopbackInferenceURL(t *testing.T) {
	keyFile := writeKeyFile(t, bytes.Repeat([]byte{1}, 32))
	_, err := Load(env(map[string]string{
		"PIISSER_HMAC_KEY_FILE": keyFile,
		"PIISSER_INFERENCE_URL": "http://10.0.0.8:8091",
	}))
	if err == nil || !strings.Contains(err.Error(), "loopback") {
		t.Fatalf("expected loopback error, got %v", err)
	}
}
```

Use only the standard library in this package's tests. Small local assertion helpers may call `t.Helper`.

- [ ] **Step 3: Run tests and verify failure**

Run: `cd api && go test ./internal/config`

Expected: FAIL because the settings package does not exist.

- [ ] **Step 4: Implement domain types**

Define string enums:

```go
type EntityType string
type SubType string
type Source string

const (
	EntityTypePII    EntityType = "pii"
	EntityTypeSecret EntityType = "secret"
)

const (
	SubTypePerson      SubType = "person"
	SubTypeAddress     SubType = "address"
	SubTypeEmail       SubType = "email"
	SubTypePhone       SubType = "phone"
	SubTypeIPAddress   SubType = "ip_address"
	SubTypePaymentCard SubType = "payment_card"
	SubTypeAPISecret   SubType = "api_secret"
)

const (
	SourceRegex Source = "regex"
	SourceModel Source = "model"
)
```

`Candidate` contains type, subtype, start, end, source, priority, and confidence. `DetectedEntity` contains only JSON fields `type`, `sub_type`, `start`, `end`, and `entity_hash`. `Response` contains `input_hash`, `bytes_processed`, `elapsed_time_ms`, and `detected_entities`.

- [ ] **Step 5: Implement strict environment settings**

`Load` must parse these names:

```text
PIISSER_LISTEN_ADDRESS=:8080
PIISSER_INFERENCE_URL=http://127.0.0.1:8091
PIISSER_MAX_INPUT_BYTES=1048576
PIISSER_MULTIPART_OVERHEAD_BYTES=65536
PIISSER_INFERENCE_TIMEOUT=5s
PIISSER_REQUESTS_PER_MINUTE=60
PIISSER_RATE_BURST=10
PIISSER_RATE_MAX_ENTRIES=10000
PIISSER_RATE_ENTRY_TTL=10m
PIISSER_MAX_CONCURRENT=32
PIISSER_TRUSTED_PROXY_CIDRS=
PIISSER_PATTERNS_FILE=
PIISSER_HMAC_KEY_FILE=
```

Require the HMAC file. Trim surrounding ASCII whitespace, decode standard base64, require at least 32 bytes, and retain only decoded bytes. Require an HTTP inference URL whose hostname parses as loopback. Reject unknown URL components such as user info and fragments. Parse comma-separated CIDRs.

- [ ] **Step 6: Run tests and checks**

Run:

```bash
cd api
go test ./internal/config
go test ./...
go vet ./...
gofmt -l .
```

Expected: tests and vet pass, and `gofmt -l` prints nothing.

---

### Task 2: Implement strict regex configuration and detection

**Files:**
- Create: `api/internal/patterns/config.go`
- Create: `api/internal/patterns/detector.go`
- Create: `api/internal/patterns/validators.go`
- Create: `api/internal/patterns/default.json`
- Create: `api/internal/patterns/patterns_test.go`

**Interfaces:**
- Consumes: domain enums and candidate type.
- Produces: `Load(data []byte) (*Detector, error)`.
- Produces: `LoadDefault() (*Detector, error)`.
- Produces: `(*Detector).Find(input []byte) []domain.Candidate`.

- [ ] **Step 1: Write failing loader and detector tests**

Test unknown JSON fields, duplicate names, duplicate type and subtype pairs, unsupported pairs, invalid RE2 patterns, unsupported validators, priorities outside 0 through 1000, and trailing JSON.

Add table tests with positive and hard-negative input for email, phone, IPv4, IPv6, payment cards, and API secrets. Include invalid IPv4 octets and invalid Luhn numbers. Assert exact byte offsets.

```go
func TestPaymentCardRequiresLuhn(t *testing.T) {
	detector := mustDefaultDetector(t)
	valid := detector.Find([]byte("card 4111 1111 1111 1111 now"))
	assertCandidate(t, valid, domain.SubTypePaymentCard, 5, 24)
	invalid := detector.Find([]byte("card 4111 1111 1111 1112 now"))
	assertNoSubtype(t, invalid, domain.SubTypePaymentCard)
}

func TestLoadRejectsUnknownField(t *testing.T) {
	_, err := Load([]byte(`[
		{"name":"x","type":"pii","sub_type":"email","pattern":"x",
		"priority":1,"validator":"none","extra":true}
	]`))
	if err == nil || !strings.Contains(err.Error(), "unknown field") {
		t.Fatalf("expected unknown field error, got %v", err)
	}
}
```

- [ ] **Step 2: Run tests and verify failure**

Run: `cd api && go test ./internal/patterns`

Expected: FAIL because the patterns package does not exist.

- [ ] **Step 3: Implement strict rule loading**

Use:

```go
type Rule struct {
	Name      string            `json:"name"`
	Type      domain.EntityType `json:"type"`
	SubType   domain.SubType    `json:"sub_type"`
	Pattern   string            `json:"pattern"`
	Priority  int               `json:"priority"`
	Validator string            `json:"validator"`
}
```

Decode with `json.Decoder.DisallowUnknownFields`, require exactly one JSON value, validate each field, compile patterns at startup, and map validator names to package-scope functions. Keep compiled rules private.

- [ ] **Step 4: Implement validators**

`ip` strips no characters and uses `net.ParseIP`. `luhn` accepts spaces and hyphens, requires 13 through 19 digits, and validates the checksum. `none` always returns true. Validators receive only the matched byte slice and never convert request content into an error.

- [ ] **Step 5: Add default rules**

Create JSON rules for:

- email with priority 50;
- phone with priority 30;
- IPv4 and IPv6 as one `ip_address` subtype rule with priority 60;
- payment card with priority 80 and `luhn`;
- API secret with priority 90, including AWS access-key and GitHub token shapes.

The loader normally forbids duplicate subtype pairs. The combined IP expression therefore remains one rule.

- [ ] **Step 6: Implement detection**

Run `FindAllIndex` for every rule, validate each matched slice, and return candidates without matched values. Candidate source is `regex`, confidence is 1.0, and priority comes from the rule. Sort by start, end, and subtype for deterministic tests.

- [ ] **Step 7: Run tests and checks**

Run:

```bash
cd api
go test ./internal/patterns
go test ./...
go vet ./...
gofmt -w internal/patterns
git diff --check
```

Expected: all checks pass.

---

### Task 3: Implement bounded multipart ingestion and keyed digests

**Files:**
- Create: `api/internal/ingest/ascii.go`
- Create: `api/internal/ingest/multipart.go`
- Create: `api/internal/ingest/multipart_test.go`
- Create: `api/internal/security/digest.go`
- Create: `api/internal/security/digest_test.go`

**Interfaces:**
- Produces: `ingest.ReadASCII(w http.ResponseWriter, r *http.Request, maxInput, overhead int64) ([]byte, error)`.
- Produces: typed sentinel errors for malformed, empty, too large, unsupported media type, and unsupported ASCII.
- Produces: `security.NewDigester(key []byte) (*Digester, error)`.
- Produces: `(*Digester).Sum(data []byte) string`, `(*Digester).Close()`, and `security.Clear(data []byte)`.

- [ ] **Step 1: Write failing ingestion tests**

Build multipart requests with `multipart.NewWriter`. Test form fields and file parts, omitted and allowed part media types, wrong request media type, wrong part name, missing part, extra part, empty part, non-ASCII, each accepted control character, exactly 1 MiB, 1 MiB plus one byte, excessive multipart headers, and a chunked body.

Set `TMPDIR` to `t.TempDir()` and assert the directory remains empty after every large request.

- [ ] **Step 2: Write failing digest tests**

Use a published HMAC-SHA-256 test vector, reject short keys, assert lowercase 64-character hex, assert equal inputs produce equal output, verify `Close` clears the private key, and verify `Clear` sets every byte to zero.

- [ ] **Step 3: Run tests and verify failure**

Run:

```bash
cd api
go test ./internal/ingest ./internal/security
```

Expected: FAIL because the packages do not exist.

- [ ] **Step 4: Implement ASCII validation**

```go
func IsASCII(input []byte) bool {
	for _, value := range input {
		if value == '\t' || value == '\n' || value == '\r' {
			continue
		}
		if value < 0x20 || value > 0x7e {
			return false
		}
	}
	return true
}
```

- [ ] **Step 5: Implement streaming multipart reads**

Parse the request media type with `mime.ParseMediaType`, construct `multipart.NewReader`, and wrap the entire body in `http.MaxBytesReader` with `maxInput + overhead`. Iterate parts with `NextPart`; accept exactly one named `input`; reject any second part. Read the part through `io.LimitReader(part, maxInput+1)`. Never call `ParseMultipartForm`, `FormFile`, or `ReadForm`.

Close every part. Convert `MaxBytesError` and an input length above the limit into the typed too-large error. Validate the optional part media type and ASCII only after the bounded read.

- [ ] **Step 6: Implement HMAC and clearing**

Copy the supplied key in `NewDigester`. `Sum` creates a fresh HMAC and returns `hex.EncodeToString`. `Close` clears the private key and prevents subsequent sums. `Clear` uses `clear(data)`.

- [ ] **Step 7: Run tests and checks**

Run:

```bash
cd api
go test ./internal/ingest ./internal/security
go test ./...
go vet ./...
gofmt -w internal/ingest internal/security
```

Expected: all checks pass and no test temporary directory contains a multipart file.

---

### Task 4: Implement the loopback inference client

**Files:**
- Create: `api/internal/inference/client.go`
- Create: `api/internal/inference/client_test.go`

**Interfaces:**
- Consumes: model candidate types.
- Produces: `NewClient(baseURL *url.URL, client *http.Client, maxResponseBytes int64) *Client`.
- Produces: `(*Client).Detect(ctx context.Context, input []byte) ([]domain.Candidate, error)`.
- Produces: `(*Client).Ready(ctx context.Context) error`.

- [ ] **Step 1: Write failing client tests**

Use `httptest.Server` and verify method, path, content type, exact bytes, context cancellation, non-200 responses, oversized response, trailing JSON, unknown fields, unsupported subtype, negative and inverted spans, out-of-range spans, NaN or infinite confidence, and successful conversion.

```go
func TestDetectSendsRawBytesAndReturnsCandidates(t *testing.T) {
	input := []byte("Meet Ada Lovelace")
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		if !bytes.Equal(body, input) {
			t.Fatalf("received %q", body)
		}
		w.Header().Set("Content-Type", "application/json")
		io.WriteString(w, `{"entities":[{"sub_type":"person","start":5,"end":17,"confidence":0.99}]}`)
	}))
	defer server.Close()

	candidates, err := clientFor(t, server.URL).Detect(context.Background(), input)
	if err != nil {
		t.Fatal(err)
	}
	if len(candidates) != 1 || candidates[0].Start != 5 || candidates[0].End != 17 {
		t.Fatalf("unexpected candidates: %#v", candidates)
	}
}
```

- [ ] **Step 2: Run tests and verify failure**

Run: `cd api && go test ./internal/inference`

Expected: FAIL because the inference package does not exist.

- [ ] **Step 3: Implement bounded strict decoding**

Send `POST /infer` with `application/octet-stream`. Limit the response body to 1 MiB plus one byte. Decode with `DisallowUnknownFields` and require EOF after the response object.

Map `person` and `address` to PII model candidates with priority 0. Validate every span against `len(input)` and every confidence with `math.IsNaN`, `math.IsInf`, and the range 0 through 1. Return generic sentinel errors that contain no response body.

- [ ] **Step 4: Implement readiness**

Send `GET /health/ready`, accept only 200, read and discard at most 4 KiB, and close the body. Use the caller's context.

- [ ] **Step 5: Run tests and checks**

Run:

```bash
cd api
go test ./internal/inference
go test ./...
go vet ./...
gofmt -w internal/inference
```

Expected: all checks pass.

---

### Task 5: Merge detections and build response metadata

**Files:**
- Create: `api/internal/detection/merge.go`
- Create: `api/internal/detection/service.go`
- Create: `api/internal/detection/service_test.go`

**Interfaces:**
- Consumes: pattern detector, inference client, digester, and domain types.
- Produces: `Merge(candidates []domain.Candidate) []domain.Candidate`.
- Produces: `NewService(regex RegexDetector, model ModelDetector, digester *security.Digester) *Service`.
- Produces: `(*Service).Detect(ctx context.Context, input []byte) (domain.Response, error)`.

- [ ] **Step 1: Write failing merge tests**

Cover exact duplicates, regex over model, larger regex priority, larger model confidence, longer model span, subtype lexical tie breaking, adjacent non-overlapping spans, deterministic ordering, and invalid candidates.

```go
func TestMergePrefersRegexOverModel(t *testing.T) {
	got := Merge([]domain.Candidate{
		{Type: domain.EntityTypePII, SubType: domain.SubTypePerson, Start: 5, End: 17, Source: domain.SourceModel, Confidence: 0.99},
		{Type: domain.EntityTypePII, SubType: domain.SubTypeEmail, Start: 8, End: 20, Source: domain.SourceRegex, Priority: 50, Confidence: 1},
	})
	if len(got) != 1 || got[0].SubType != domain.SubTypeEmail {
		t.Fatalf("unexpected merge: %#v", got)
	}
}
```

- [ ] **Step 2: Write failing service tests**

Assert regex runs before model, model errors return no response, entity values never enter JSON output, hashes use exact original ranges, byte counts are correct, and output sorting is stable.

- [ ] **Step 3: Run tests and verify failure**

Run: `cd api && go test ./internal/detection`

Expected: FAIL because the detection package does not exist.

- [ ] **Step 4: Implement deterministic overlap merging**

Sort candidates by winner precedence before selecting non-overlapping spans:

1. regex before model;
2. larger regex priority;
3. larger model confidence;
4. longer span;
5. subtype lexical order;
6. smaller start.

After selection, sort results by start, end, and subtype. Exact duplicates collapse before overlap resolution.

- [ ] **Step 5: Implement service orchestration**

Define narrow interfaces:

```go
type RegexDetector interface {
	Find(input []byte) []domain.Candidate
}

type ModelDetector interface {
	Detect(ctx context.Context, input []byte) ([]domain.Candidate, error)
}
```

Call both detectors, fail on a model error, merge candidates, compute the input digest and each selected entity digest, and return no matched values. The HTTP layer supplies elapsed time because it owns the complete request lifecycle.

- [ ] **Step 6: Run tests and checks**

Run:

```bash
cd api
go test ./internal/detection
go test ./...
go vet ./...
gofmt -w internal/detection
```

Expected: all checks pass.

---

### Task 6: Implement source resolution and bounded limits

**Files:**
- Create: `api/internal/limits/source.go`
- Create: `api/internal/limits/limiter.go`
- Create: `api/internal/limits/middleware.go`
- Create: `api/internal/limits/limits_test.go`

**Interfaces:**
- Produces: `Resolver.Resolve(remoteAddr, forwardedFor string) (netip.Addr, error)`.
- Produces: `NewSourceLimiter(requestsPerMinute, burst, capacity, ttl, clock) *SourceLimiter`.
- Produces: `(*SourceLimiter).Allow(source netip.Addr) bool`.
- Produces: HTTP middleware for source limits and concurrency.

- [ ] **Step 1: Write failing source-resolution tests**

Test direct peers, malformed remote addresses, ignored spoofed headers, trusted proxies, multiple forwarding hops read from right to left, malformed forwarded addresses, IPv4-mapped IPv6 normalization, and configured IPv6 CIDRs.

- [ ] **Step 2: Write failing limiter and middleware tests**

Use a fake clock. Test 60-per-minute refill behavior, burst 10, independent sources, TTL expiry, fixed capacity eviction of the oldest entry, concurrent access under `go test -race`, 429 problem responses, and concurrency slots released after panic-safe completion.

- [ ] **Step 3: Run tests and verify failure**

Run: `cd api && go test -race ./internal/limits`

Expected: FAIL because the limits package does not exist.

- [ ] **Step 4: Implement trusted-proxy source resolution**

Parse `RemoteAddr` with `net.SplitHostPort`. When the direct peer is not trusted, ignore `X-Forwarded-For`. When trusted, walk comma-separated addresses from right to left and return the first address outside the trusted CIDRs. Return the leftmost address if every hop is trusted.

- [ ] **Step 5: Implement the bounded token-bucket map**

Store `*rate.Limiter` and `lastSeen` by normalized `netip.Addr` under one mutex. Expire entries older than TTL before insertion. At capacity, remove the oldest entry. Construct each token bucket with `rate.Limit(requestsPerMinute)/60` and the configured burst.

- [ ] **Step 6: Implement middleware**

Resolve and rate-limit before reading the body. Use a buffered channel for concurrency. Return an RFC 9457 problem response with 429 when either limit rejects a request. Never place the source address in logs, errors, headers, or metrics.

- [ ] **Step 7: Run tests and checks**

Run:

```bash
cd api
go test -race ./internal/limits
go test ./...
go vet ./...
gofmt -w internal/limits
```

Expected: all checks pass.

---

### Task 7: Implement HTTP handlers, OpenAPI, docs, health, and safe logs

**Files:**
- Create: `api/internal/httpapi/problem.go`
- Create: `api/internal/httpapi/handler.go`
- Create: `api/internal/httpapi/router.go`
- Create: `api/internal/httpapi/logging.go`
- Create: `api/internal/httpapi/openapi.json`
- Create: `api/internal/httpapi/handler_test.go`
- Create: `api/internal/httpapi/openapi_test.go`

**Interfaces:**
- Consumes: settings, detection service, readiness client, and limit middleware.
- Produces: `NewRouter(dependencies Dependencies) http.Handler`.
- HTTP: documented endpoint, docs, OpenAPI, liveness, and readiness.

- [ ] **Step 1: Write failing handler tests**

Cover every success field and every specified status:

- 400 for missing, extra, empty, and malformed parts;
- 413 for input and complete-body limits;
- 415 for request and part media types;
- 422 for unsupported ASCII;
- 429 for rate or concurrency limits;
- 502 for invalid model responses;
- 503 for unavailable inference;
- 504 for inference deadline;
- 200 for liveness;
- 200 or 503 for readiness.

Use a marker such as `PRIVATE-MARKER-7391` and assert it does not appear in the response body, captured logs, problem details, or headers.

- [ ] **Step 2: Write a failing OpenAPI test**

Load `openapi.json` through `openapi3.Loader`, validate it, and assert paths, methods, multipart schema, response schema, status codes, half-open offset descriptions, HMAC wording, and all seven subtype enum values.

- [ ] **Step 3: Run tests and verify failure**

Run: `cd api && go test ./internal/httpapi`

Expected: FAIL because the HTTP package does not exist.

- [ ] **Step 4: Implement RFC 9457 problems**

Use:

```go
type Problem struct {
	Type   string `json:"type"`
	Title  string `json:"title"`
	Status int    `json:"status"`
	Detail string `json:"detail"`
}
```

Set `Content-Type: application/problem+json`, use stable problem type URIs under `https://piisser.dev/problems/`, and map only typed errors to public details. Unknown errors return a generic 500 problem without including `err.Error()`.

- [ ] **Step 5: Implement the detection handler**

Start the elapsed timer before ingestion. Apply a context timeout only to inference through the service call. Defer `security.Clear(input)` immediately after a successful read. Set `bytes_processed`, then set `elapsed_time_ms` immediately before encoding the response.

Use `application/json`, disable content sniffing, and set `Cache-Control: no-store`.

- [ ] **Step 6: Implement safe request logging**

Generate a random 128-bit request ID with `crypto/rand`. Log only request ID, method, route template, status, response byte count, and duration. Do not log query strings, headers, source addresses, errors from request handling, or response content.

- [ ] **Step 7: Implement routes and embedded docs**

Use Go 1.26 `http.ServeMux`. Serve:

```text
POST /api/v1/find/ascii
GET /api/v1/openapi.json
GET /api/v1/docs
GET /api/v1/docs/
GET /health/live
GET /health/ready
```

Embed `openapi.json` with `//go:embed`, redirect `/api/v1/docs` to the trailing-slash path, and serve embedded Swagger UI. Import `github.com/swaggest/swgui/v5emb` as `swaggerui` and use:

```go
swaggerui.New(
	"PiiSSER API",
	"/api/v1/openapi.json",
	"/api/v1/docs/",
)
```

Liveness has no dependency checks. Readiness calls the sidecar with a one-second child context.

- [ ] **Step 8: Write the complete OpenAPI 3.1 document**

Describe the multipart `input` field, corrected response names, HMAC digests, byte units, half-open offsets, no returned values, every subtype, every error response, and docs and health routes. Use examples that contain no plausible personal data or secrets.

- [ ] **Step 9: Run tests and checks**

Run:

```bash
cd api
go test ./internal/httpapi
go test -race ./...
go vet ./...
gofmt -w internal/httpapi
git diff --check
```

Expected: all tests and checks pass with no marker content in logs.

---

### Task 8: Wire the production process

**Files:**
- Create: `api/cmd/piisser/main.go`
- Create: `api/cmd/piisser/main_test.go`

**Interfaces:**
- Consumes: all preceding Go packages and the ML sidecar contract.
- Produces: the `piisser` binary.

- [ ] **Step 1: Write failing wiring tests**

Extract `run(ctx context.Context, getenv func(string) string, stdout, stderr io.Writer, disableCoreDumps func() error) error`. Test a core-limit failure, invalid settings, invalid pattern override, missing sidecar readiness, canceled context, and graceful HTTP shutdown using ephemeral listeners.

- [ ] **Step 2: Run tests and verify failure**

Run: `cd api && go test ./cmd/piisser`

Expected: FAIL because the command does not exist.

- [ ] **Step 3: Implement dependency wiring**

Load settings and patterns, disable process core dumps with `unix.Setrlimit(unix.RLIMIT_CORE, &unix.Rlimit{})`, build the digester, HTTP inference client, detection service, source resolver, source limiter, concurrency middleware, logger, router, and `http.Server`. Treat a core-dump configuration failure as a startup failure.

Use server settings:

```go
ReadHeaderTimeout: 5 * time.Second
IdleTimeout:       60 * time.Second
MaxHeaderBytes:    64 << 10
```

Handle `SIGINT` and `SIGTERM` with `signal.NotifyContext`. On cancellation, allow 10 seconds for `Server.Shutdown`, close the digester, then clear the settings copy of the decoded HMAC key.

- [ ] **Step 4: Run the complete Go verification**

Run:

```bash
cd api
go test -race ./...
go vet ./...
gofmt -w .
test -z "$(gofmt -l .)"
git diff --check
go build ./cmd/piisser
```

Expected: all checks pass and the binary builds without CGo.

## Plan verification

Before treating this plan as executed:

- Every production function has a test that failed first.
- `go test -race ./...` passes.
- `go vet ./...` passes.
- `gofmt -l .` prints nothing.
- OpenAPI validates and matches handler behavior.
- The API returns no entity values or model-only partial results.
- Multipart tests prove no temporary files are created.
- Marker content appears in neither logs nor errors.
