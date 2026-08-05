# Profanity detection design

**Date:** 2026-08-05  
**Status:** Approved for planning  
**Amends:** `docs/superpowers/specs/2026-08-02-piisser-platform-design.md` (entity types, response shape, detectors)

## Goal

Detect profanity in ASCII find and image-find traffic using a severity-tagged word list plus medium obfuscation resistance (separator stripping, basic leetspeak, small edit distance). Report matches as hashed spans with confidence, without returning matched text. Expose confidence on every detected entity (PII, secret, and profanity).

## Decisions

| Topic | Choice |
|---|---|
| Product behaviour | Emit entity spans (same privacy model as PII/secrets) |
| Confidence | Required on every `DetectedEntity` and `ImageDetectedEntity` |
| Taxonomy | `type: profanity` with `sub_type` severity ladder `mild` / `strong` / `slur` |
| Matcher | Medium: normalize + exact, else small Damerau-Levenshtein with decaying confidence |
| Surfaces | ASCII find and image find (OCR text → same detector → box mapping) |
| Word list ownership | Checked-in default JSON; overridable via config path |
| Implementation approach | Go word-list detector in the gateway (not regex soup, not ML) |

## API contract

### New type and subtypes

| Field | Values |
|---|---|
| `type` | `profanity` |
| `sub_type` | `mild` \| `strong` \| `slur` |

### Confidence on all entities

Every ASCII and image entity object gains:

```json
"confidence": 0.0
```

Rules:

- Float in `[0.0, 1.0]`, required in OpenAPI.
- Regex / pattern hits: `1.0`.
- Model hits: pass through the model confidence (stop dropping it at the gateway).
- Profanity hits: score from match quality (exact normalized match `1.0`; edit-distance matches lower).
- Privacy unchanged: never return matched plaintext; only offsets/box, type, subtype, confidence, and keyed hash.

## System shape

```text
ASCII input or OCR text
  -> RegexDetector
  -> ModelDetector (loopback)
  -> ProfanityDetector (word list)
  -> Merge(candidates)
  -> Digester + response (confidence preserved)
  -> Image path: MapEntities(+confidence) to boxes
```

## Detector

New package: `api/internal/profanity/`.

### Pipeline

1. Scan ASCII input as byte spans (no Unicode expansion in v1).
2. Build candidate windows from whitespace/punctuation-separated runs and separator-collapsed runs so forms like `f-u-ck` / `f u c k` become one candidate.
3. Normalize: lowercase; drop internal separators (`-`, `_`, `.`, `*`, `#`, `@`, spaces); map basic leet (`0→o`, `1→i`, `3→e`, `4→a`, `5→s`, `$→s`, `@→a`).
4. Match against the loaded list:
   - Exact normalized match → confidence `1.0`.
   - Else allow small Damerau-Levenshtein distance (budget scales with word length; typically distance 1 for short words, up to 2 for longer).
   - Confidence decays with distance (for example `1.0 - 0.15 * distance`), floored by `PIISSER_PROFANITY_MIN_CONFIDENCE` (default `0.70`). Below threshold → no emit.
5. Emit `Candidate` with original byte offsets (including separators that were stripped for matching), `SourceWordlist`, fixed priority below secret/PII regex validators, and confidence.
6. Map severity from the list entry to `sub_type`.

### Non-goals (v1)

- No inside-another-word substring matching (avoid `classic`-style false positives).
- No Unicode / homoglyph folding.
- No ML / BIO expansion for profanity.
- No hard-reject of requests when profanity is found.

## Wiring, merge, and config

- Detection service runs regex, model, and profanity finders; all feed existing `Merge`.
- New source constant: `SourceWordlist = "wordlist"`.
- Winner rules remain priority/confidence based. PII and secret spans beat overlapping profanity (higher priority). Between overlapping profanity hits: higher confidence, then longer span, then subtype order.
- Config:
  - `PIISSER_PROFANITY_LIST` — path to JSON list (default: checked-in `api/internal/profanity/default.json`).
  - `PIISSER_PROFANITY_MIN_CONFIDENCE` — default `0.70`.
- Missing or empty list file ⇒ profanity detector no-ops; process still starts.

## Word list format

Checked-in default at `api/internal/profanity/default.json`, overridable via env:

```json
[
  { "word": "examplemild", "severity": "mild" },
  { "word": "examplestrong", "severity": "strong" },
  { "word": "exampleslur", "severity": "slur" }
]
```

Rules:

- `word`: ASCII letters only in the file (canonical normalized form); not a regex.
- `severity`: exactly `mild` | `strong` | `slur`.
- Duplicate words rejected at load; unknown severity fails startup.
- Default list is a small curated English seed, not a scraped dump. Operators replace/extend via their own file.
- List content may be offensive; keep real slur strings out of test names and log assertions where practical (prefer synthetic fixture tokens in unit tests).

## Image path

`/api/v1/find/image` keeps OCR → detect-on-text → box mapping:

1. OCR yields ASCII text and token boxes (unchanged constraints).
2. Detection returns entities including profanity + confidence.
3. `MapEntities` copies `type`, `sub_type`, `entity_hash`, and `confidence` onto `ImageDetectedEntity`, unioning overlapping OCR token boxes.
4. No image-only swear logic. If OCR mangles obfuscated text, misses are accepted and documented.

## Testing

- Unit tests: normalize, leet fold, separator collapse, edit-distance confidence, original-offset mapping (tiny fixture list such as `zzmild` / `zzstrong`).
- Detector tests: exact match; masked form (`f-u-ck` style against a fixture word); typo within budget; below-threshold miss; no inside-word hit on a crafted clean host word.
- Merge tests: PII wins over overlapping profanity; confidence survives into ASCII and image responses.
- OpenAPI contract tests: `profanity` type, severity subtypes, required `confidence` on ASCII and image entities.
- Config tests: bad severity / duplicates fail load; missing file ⇒ empty detector.
- E2E: one ASCII case covering a mild masked term from the default list; existing PII assertions still pass; response includes `confidence` and does not leak plaintext.
- Docs: README / platform design note for the new type, env overrides, and obfuscation limits.

## Risks and mitigations

| Risk | Mitigation |
|---|---|
| False positives from fuzzy matching | Length-scaled distance budget; min confidence floor; no inside-word matching |
| List curation / offence | Small seeded default; operator override; careful test fixtures |
| OCR loss of separators/obfuscation | Document limitation; same detector as ASCII |
| API breakage from adding `confidence` | Explicit contract change; update OpenAPI, clients in-repo, e2e together |

## Out of scope

- Request rejection / moderation blocking modes
- Per-tenant custom lists beyond a single file path
- Streaming or incremental scanning APIs
- Non-English lists as a first-class product claim
