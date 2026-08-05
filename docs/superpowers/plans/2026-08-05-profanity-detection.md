# Profanity Detection Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a Go word-list profanity detector with severity subtypes and obfuscation-resistant matching, expose `confidence` on all ASCII/image entities, and wire it through merge for `/find/ascii` and `/find/image`.

**Architecture:** Gateway-only detector in `api/internal/profanity` loads a severity-tagged JSON list, normalizes candidate spans (separator strip + leet fold), exact/fuzzy matches with confidence decay, emits `Candidate`s with `SourceWordlist`. Detection service merges regex + model + profanity and preserves confidence into responses. Image path reuses OCR text detection and `MapEntities`.

**Tech Stack:** Go 1.26 API module, existing `domain` / `detection` / `ocr` / `httpapi`, JSON word list, no new third-party deps.

## Global Constraints

- ASCII-only input (platform existing rule); no Unicode homoglyph folding in v1.
- Never return matched plaintext; hashes + offsets/box + confidence only.
- No inside-another-word substring matching.
- PII/secret spans beat overlapping profanity via priority.
- Missing/empty profanity list ⇒ detector no-ops; process still starts.
- Invalid list content (dupes, bad severity, non-letter words) fails load/startup when a list path is present and non-empty.
- Default min confidence `0.70`; decay `1.0 - 0.15 * distance`.
- Wordlist priority `20` (below regex PII/secret priorities in `default.json`).
- Unit tests prefer synthetic fixture words (`zzmild`, `zzstrong`, `zzslur`) over real slur strings in test names.

## File map

| Path | Responsibility |
|---|---|
| `api/internal/domain/entity.go` | `EntityTypeProfanity`, severity subtypes, `SourceWordlist`, `Confidence` on entities |
| `api/internal/profanity/normalize.go` | Leet fold, separator strip, normalize |
| `api/internal/profanity/distance.go` | Damerau-Levenshtein + distance budget |
| `api/internal/profanity/list.go` | Load/validate JSON word list |
| `api/internal/profanity/detector.go` | `Find([]byte) []domain.Candidate` |
| `api/internal/profanity/default.json` | Small curated seed list |
| `api/internal/profanity/*_test.go` | Detector unit tests |
| `api/internal/config/settings.go` | `ProfanityList`, `ProfanityMinConfidence` |
| `api/internal/detection/service.go` | Third finder + confidence on response |
| `api/internal/ocr/map.go` | Pass confidence through |
| `api/internal/httpapi/openapi.json` | Schema updates |
| `api/cmd/piisser/main.go` | Load list, wire detector |
| `deploy/helm/...` | Optional mount/env for word list |
| `tests/e2e.sh`, `README.md`, platform design | Contract + docs |

---

### Task 1: Domain types and confidence fields

**Files:**
- Modify: `api/internal/domain/entity.go`
- Modify: `api/internal/domain/image_test.go` (if structs constructed)
- Test: `api/internal/domain/entity_test.go` (create if needed) or extend existing

**Interfaces:**
- Produces: `EntityTypeProfanity`, `SubTypeMild`, `SubTypeStrong`, `SubTypeSlur`, `SourceWordlist`, `DetectedEntity.Confidence float64`, `ImageDetectedEntity.Confidence float64`

- [ ] **Step 1: Extend domain constants and structs**

Add to `entity.go`:

```go
EntityTypeProfanity EntityType = "profanity"

SubTypeMild   SubType = "mild"
SubTypeStrong SubType = "strong"
SubTypeSlur   SubType = "slur"

SourceWordlist Source = "wordlist"
```

Add `Confidence float64 \`json:"confidence"\`` to `DetectedEntity` and `ImageDetectedEntity`.

- [ ] **Step 2: Compile**

Run: `cd api && go test ./internal/domain/...`
Expected: PASS (or fix call sites that need confidence zero-value).

- [ ] **Step 3: Commit**

```bash
git add api/internal/domain
git commit -m "Add profanity domain types and confidence fields on entities."
```

---

### Task 2: OpenAPI contract

**Files:**
- Modify: `api/internal/httpapi/openapi.json`
- Modify: `api/internal/httpapi/openapi_test.go`

**Interfaces:**
- Consumes: domain enum strings from Task 1
- Produces: OpenAPI requiring `confidence` on ASCII and image entities; `type` enum includes `profanity`; `sub_type` includes `mild`, `strong`, `slur`

- [ ] **Step 1: Update OpenAPI schemas**

In `DetectedEntity` and `ImageDetectedEntity`:
- Add `"profanity"` to `type.enum`
- Add `"mild"`, `"strong"`, `"slur"` to ASCII `sub_type.enum`
- Add required property `confidence` with `"type": "number", "minimum": 0, "maximum": 1`
- Add `confidence` to `required` arrays

- [ ] **Step 2: Extend openapi_test.go**

Assert `confidence` required; type enum contains `profanity`; subtype enums include severity values; image entity has `confidence`.

- [ ] **Step 3: Run tests**

Run: `cd api && go test ./internal/httpapi/ -run OpenAPI -count=1`
Expected: PASS

- [ ] **Step 4: Commit**

```bash
git add api/internal/httpapi/openapi.json api/internal/httpapi/openapi_test.go
git commit -m "Expose profanity types and confidence in OpenAPI."
```

---

### Task 3: Normalize and distance helpers

**Files:**
- Create: `api/internal/profanity/normalize.go`
- Create: `api/internal/profanity/distance.go`
- Create: `api/internal/profanity/normalize_test.go`
- Create: `api/internal/profanity/distance_test.go`

**Interfaces:**
- Produces:
  - `func Normalize(s string) string`
  - `func IsSeparator(b byte) bool`
  - `func DamerauLevenshtein(a, b string) int`
  - `func MaxDistance(wordLen int) int` — `0` if len < 3; `1` if len < 6; else `2`
  - `func ConfidenceForDistance(distance int) float64` — `1.0 - 0.15*float64(distance)`

- [ ] **Step 1: Write failing tests** for normalize (`F-u_ck` → `fuck` with fixture spelling via mapping only on letters after strip), leet (`sh1t` → `shit`), distance (`fuuck` vs `fuck` = 1), budget, confidence decay.

- [ ] **Step 2: Implement helpers**

Normalize algorithm:
1. Lowercase ASCII
2. Drop bytes in separator set: space, `-`, `_`, `.`, `*`, `#`, `@` when used as separator — note `@` is also leet for `a`; apply leet **after** deciding separators: treat `@` between letters as separator first when adjacent to separators/spaces pattern OR map `@→a` always as leet (spec: map `@→a`). Prefer: strip listed separators including `@` only when not... Spec says drop `@` as separator AND map `@→a`. Use: if byte is separator set `[-_. *#]` or space, drop; if `@`, map to `a`; leet digits as specified; keep `a-z` only in output (drop other punctuation).

- [ ] **Step 3: Run tests**

Run: `cd api && go test ./internal/profanity/ -count=1`
Expected: PASS

- [ ] **Step 4: Commit**

```bash
git add api/internal/profanity/
git commit -m "Add profanity normalize and edit-distance helpers."
```

---

### Task 4: Word list loader + default.json

**Files:**
- Create: `api/internal/profanity/list.go`
- Create: `api/internal/profanity/list_test.go`
- Create: `api/internal/profanity/default.json`

**Interfaces:**
- Produces:
  - `type Entry struct { Word string; Severity domain.SubType }`
  - `func LoadList(data []byte) ([]Entry, error)`
  - `func LoadListFile(path string) ([]Entry, error)` — missing file returns `(nil, nil)` for no-op; empty file returns `(nil, nil)`; invalid JSON/content returns error
  - Default list: small seed including common mild/strong terms and a short slur set; must include at least one mild term usable in e2e (e.g. `damn` or keep e2e on a fixture via env). For e2e reliability include `damn` as mild.

Entry validation: word non-empty, `[a-z]+` only after lowercasing, severity one of mild/strong/slur, no duplicate words, `DisallowUnknownFields`.

- [ ] **Step 1: Failing load tests** (dupes, bad severity, non-letter word, happy path).

- [ ] **Step 2: Implement loader + seed `default.json`.**

- [ ] **Step 3: Run tests** — PASS

- [ ] **Step 4: Commit**

```bash
git add api/internal/profanity/
git commit -m "Add profanity word list loader and default seed list."
```

---

### Task 5: Detector Find

**Files:**
- Create: `api/internal/profanity/detector.go`
- Create: `api/internal/profanity/detector_test.go`

**Interfaces:**
- Consumes: `LoadList`, `Normalize`, distance helpers
- Produces:
  - `type Detector struct` with `Find(input []byte) []domain.Candidate`
  - `func NewDetector(entries []Entry, minConfidence float64) *Detector`
  - Priority constant `20`
  - Candidates use `Type: profanity`, subtype from severity, `Source: wordlist`, confidence from match

Algorithm sketch:
1. If no entries, return nil.
2. Scan input for candidate spans: (a) maximal runs of non-whitespace; (b) additionally, when letters are separated only by separator bytes, coalesce into one span covering the whole masked token (e.g. `f-u-ck`).
3. For each span, `Normalize(string(span))`; skip empty.
4. Exact map lookup → confidence 1.0.
5. Else for each word with `MaxDistance(len(word)) >= 1`, compute distance; keep best (lowest distance, then longest word); compute confidence; if `>= minConfidence`, emit.
6. No emit if normalized candidate is longer and only matches as substring of a clean word — matching is whole-candidate only (normalized candidate equals/fuzzy-equals whole list word).
7. Deduplicate identical start/end/subtype keeping higher confidence.

- [ ] **Step 1: Write detector tests** with fixture list `zzmild`/`zzstrong`: exact; `z-z-m-i-l-d`; typo within budget; below threshold; `prezzmildpost` must not match (inside-word).

- [ ] **Step 2: Implement detector.**

- [ ] **Step 3: Run** `cd api && go test ./internal/profanity/ -count=1` — PASS

- [ ] **Step 4: Commit**

```bash
git add api/internal/profanity/
git commit -m "Add profanity detector with obfuscation-resistant matching."
```

---

### Task 6: Config + detection service wiring

**Files:**
- Modify: `api/internal/config/settings.go`
- Modify: `api/internal/config/settings_test.go` (if present)
- Modify: `api/internal/detection/service.go`
- Modify: `api/internal/detection/service_test.go`
- Modify: `api/cmd/piisser/main.go`
- Modify: `api/internal/ocr/map.go`
- Modify: `api/internal/ocr/map_test.go`

**Interfaces:**
- Settings: `ProfanityList string`, `ProfanityMinConfidence float64` (default 0.70)
- Env: `PIISSER_PROFANITY_LIST`, `PIISSER_PROFANITY_MIN_CONFIDENCE`
- `type ProfanityDetector interface { Find(input []byte) []domain.Candidate }`
- `NewService(regex, model, profanity, digester)`
- Service appends profanity hits into Merge and sets `Confidence: c.Confidence` on entities
- `MapEntities` copies `Confidence`

Default list path when env unset: embed or resolve relative to binary — prefer `embed.FS` for `default.json` so images always have a seed without bind-mount, with env path override replacing embed. Spec says file path default `api/internal/profanity/default.json`; for containers use embed as compile-time default when env empty.

Implementation choice (lock in):
- `//go:embed default.json` in package profanity
- `func DefaultList() ([]Entry, error)` from embed
- main: if `ProfanityList == ""` use `DefaultList()`; else `LoadListFile(path)` (missing ⇒ empty no-op per spec)

- [ ] **Step 1: Update settings + tests**

- [ ] **Step 2: Update Service + tests** (confidence preserved; stub profanity finder called; merge with PII wins)

- [ ] **Step 3: Update MapEntities + tests**

- [ ] **Step 4: Wire main.go**

- [ ] **Step 5: Run** `cd api && go test ./...` — PASS

- [ ] **Step 6: Commit**

```bash
git add api/
git commit -m "Wire profanity detector into config, detection service, and OCR mapping."
```

---

### Task 7: Helm/deploy, e2e, docs

**Files:**
- Modify: `deploy/helm/piisser/templates/deployment.yaml` (optional env for list path; embed means not required)
- Modify: `tests/e2e.sh` — assert `confidence` present on entities; add mild masked term from default list (e.g. `d*amn` / `damn`) and expect `type=profanity`, `sub_type=mild`
- Modify: `README.md` — document env vars and entity type
- Modify: `docs/superpowers/specs/2026-08-02-piisser-platform-design.md` — short amendment pointer / table row

**Interfaces:**
- E2E still never leaks plaintext values; confidence is a number in `[0,1]`

- [ ] **Step 1: Update e2e assertions for confidence on existing entities and one profanity case**

- [ ] **Step 2: Update README + platform design note**

- [ ] **Step 3: Run** `cd api && go test ./...` and `make e2e` if Docker available

- [ ] **Step 4: Commit**

```bash
git add tests/e2e.sh README.md docs/superpowers/specs/2026-08-02-piisser-platform-design.md deploy/
git commit -m "Document profanity detection and cover it in e2e."
```

---

## Spec coverage check

| Spec requirement | Task |
|---|---|
| Entity type/subtypes | 1, 2 |
| Confidence on all entities | 1, 2, 6 |
| Normalize + leet + fuzzy | 3, 5 |
| Word list file + override | 4, 6 |
| Merge priority PII > profanity | 6 |
| Image path + MapEntities confidence | 6 |
| Tests + e2e + docs | 5, 6, 7 |
| Non-goals (no inside-word, no Unicode, no reject) | 5, docs |
