# Faker Kitchen-Sink PII Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Expand synthetic training with Faker-generated PII embedded in realistic prose, train a kitchen-sink BIO classifier, and wire every new model subtype through the Go API merge path.

**Architecture:** Keep a single BERT Small token classifier whose BIO head covers thirteen PII subtypes. Rebuild `generate_examples` around deterministic `en_US` Faker pools, document templates, and free-prose splicing. Bump artifact `schema_version` to 3. Extend Go domain/OpenAPI/`mapSubType` so model candidates for all subtypes merge with existing regex (regex still wins on overlap).

**Tech Stack:** Python 3.13, Faker, TensorFlow `<2.21`, KerasHub, NumPy, pytest, uv; Go 1.22+, existing chi/HTTP API, OpenAPI 3.1.

## Global Constraints

- Spec: `docs/superpowers/specs/2026-08-03-faker-kitchen-sink-pii-design.md`
- ASCII only: HT, LF, CR, and bytes `0x20`–`0x7E`
- Faker locale: `en_US` only; reject/regenerate non-ASCII values
- Model subtypes: `person`, `address`, `email`, `phone`, `ip_address`, `payment_card`, `ssn`, `date_of_birth`, `passport`, `drivers_license`, `iban`, `username`, `url`
- `api_secret` stays regex-only; not a model label
- Artifact `schema_version` must be `3` (reject `2`)
- BIO tags: `O` + `B-`/`I-` for each subtype (`sub_type.upper()`, so `date_of_birth` → `B-DATE_OF_BIRTH`) — 27 tags total
- Public synthetic API stays `generate_examples(split, count, seed) -> tuple[Example, ...]`
- Merge: regex beats model on overlap
- No explanatory code comments unless required for understanding
- Do not commit unless the task step says to commit
- Keep imports at module top

## File map

```text
ml/pyproject.toml                              Add faker dependency
ml/uv.lock                                     Lock faker
ml/src/piisser_ml/domain.py                    EntitySubtype + schema_version 3 + artifact tags
ml/src/piisser_ml/bio.py                       TAGS / TAG_TO_ID from subtype list
ml/src/piisser_ml/synthetic.py                 Faker pools, templates, free prose, negatives
ml/src/piisser_ml/tokenization.py              _TAG_DETAILS for all subtypes
ml/src/piisser_ml/metrics.py                   _SUBTYPES expanded
ml/src/piisser_ml/artifacts.py                 schema 3 + by_subtype keys
ml/src/piisser_ml/inference.py                 supported subtypes set
ml/src/piisser_ml/training.py                  larger counts, schema 3, model card
ml/tests/test_*.py                             Contract updates for tags/schema/synthetic
ml/artifacts/*                                 Regenerated after gated retrain
api/internal/domain/entity.go                  New SubType constants
api/internal/httpapi/openapi.json              Enum expansion
api/internal/httpapi/openapi_test.go           Enum assertions
api/internal/inference/client.go               mapSubType expansion
api/internal/inference/client_test.go          Accept each model subtype
docs/superpowers/specs/2026-08-02-piisser-platform-design.md
                                               Amend entity table / model scope
```

---

### Task 1: Shared subtype list, BIO tags, schema version 3

**Files:**
- Modify: `ml/src/piisser_ml/domain.py`
- Modify: `ml/src/piisser_ml/bio.py`
- Modify: `ml/tests/test_settings.py` (manifest schema assertion)
- Create/Modify: `ml/tests/test_domain_tags.py` (new focused tag contract test)

**Interfaces:**
- Produces: `ENTITY_SUBTYPES: tuple[EntitySubtype, ...]`, expanded `EntitySubtype` Literal, `TAGS` with 27 entries, `ArtifactManifest` requiring `schema_version == 3` and matching tags

- [ ] **Step 1: Write the failing tag/schema tests**

Create `ml/tests/test_domain_tags.py`:

```python
from piisser_ml.bio import TAGS, TAG_TO_ID
from piisser_ml.domain import ENTITY_SUBTYPES, ArtifactManifest


EXPECTED_SUBTYPES = (
    "person",
    "address",
    "email",
    "phone",
    "ip_address",
    "payment_card",
    "ssn",
    "date_of_birth",
    "passport",
    "drivers_license",
    "iban",
    "username",
    "url",
)


def test_entity_subtypes_match_kitchen_sink() -> None:
    assert ENTITY_SUBTYPES == EXPECTED_SUBTYPES


def test_bio_tags_cover_every_subtype() -> None:
    expected = ("O",)
    for sub_type in EXPECTED_SUBTYPES:
        expected += (f"B-{sub_type.upper()}", f"I-{sub_type.upper()}")
    assert TAGS == expected
    assert len(TAGS) == 27
    assert TAG_TO_ID["B-DATE_OF_BIRTH"] == TAGS.index("B-DATE_OF_BIRTH")


def test_manifest_requires_schema_version_3() -> None:
    tags = TAGS
    digest = "a" * 64
    ArtifactManifest(
        schema_version=3,
        preset="bert_small_en_uncased",
        sequence_length=128,
        token_overlap=32,
        vocabulary_sha256=digest,
        tags=tags,
        training_seed=1,
    )
    try:
        ArtifactManifest(
            schema_version=2,
            preset="bert_small_en_uncased",
            sequence_length=128,
            token_overlap=32,
            vocabulary_sha256=digest,
            tags=tags,
            training_seed=1,
        )
    except ValueError as exc:
        assert "schema_version" in str(exc)
    else:
        raise AssertionError("expected schema_version rejection")
```

Update any existing `test_settings.py` / `test_artifacts.py` fixtures that hard-code schema 2 and five tags so they expect schema 3 and full `TAGS` (do that when those tests fail in later tasks if not failing here).

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd ml && uv run pytest tests/test_domain_tags.py -q`

Expected: FAIL (missing `ENTITY_SUBTYPES` and/or wrong tags/schema).

- [ ] **Step 3: Implement domain + bio**

In `domain.py`, replace the subtype/tag/schema pieces with:

```python
EntitySubtype = Literal[
    "person",
    "address",
    "email",
    "phone",
    "ip_address",
    "payment_card",
    "ssn",
    "date_of_birth",
    "passport",
    "drivers_license",
    "iban",
    "username",
    "url",
]

ENTITY_SUBTYPES: tuple[EntitySubtype, ...] = (
    "person",
    "address",
    "email",
    "phone",
    "ip_address",
    "payment_card",
    "ssn",
    "date_of_birth",
    "passport",
    "drivers_license",
    "iban",
    "username",
    "url",
)

_ARTIFACT_TAGS = ("O",) + tuple(
    f"{prefix}-{sub_type.upper()}"
    for sub_type in ENTITY_SUBTYPES
    for prefix in ("B", "I")
)
```

In `ArtifactManifest.__post_init__`, require `schema_version == 3`.

In `bio.py`:

```python
from piisser_ml.domain import ENTITY_SUBTYPES

TAGS = ("O",) + tuple(
    f"{prefix}-{sub_type.upper()}"
    for sub_type in ENTITY_SUBTYPES
    for prefix in ("B", "I")
)
TAG_TO_ID = {tag: index for index, tag in enumerate(TAGS)}
```

Avoid circular imports: if `domain` must not import `bio`, keep `_ARTIFACT_TAGS` computed in `domain` from `ENTITY_SUBTYPES` and keep `bio.TAGS` identical by construction (tests assert equality).

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd ml && uv run pytest tests/test_domain_tags.py -q`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add ml/src/piisser_ml/domain.py ml/src/piisser_ml/bio.py ml/tests/test_domain_tags.py
git commit -m "Expand ML entity subtypes and require artifact schema 3"
```

---

### Task 2: Add Faker dependency

**Files:**
- Modify: `ml/pyproject.toml`
- Modify: `ml/uv.lock`

**Interfaces:**
- Produces: runtime dependency `faker` resolvable via `uv run`

- [ ] **Step 1: Add faker**

Run:

```bash
cd ml
uv add faker
```

Expected: `pyproject.toml` lists `faker`, lockfile updates.

- [ ] **Step 2: Smoke import**

Run: `cd ml && uv run python -c "from faker import Faker; print(Faker('en_US').name())"`

Expected: prints an ASCII-ish name without traceback.

- [ ] **Step 3: Commit**

```bash
git add ml/pyproject.toml ml/uv.lock
git commit -m "Add Faker dependency for synthetic PII generation"
```

---

### Task 3: Rewrite synthetic generator with Faker templates + free prose

**Files:**
- Modify: `ml/src/piisser_ml/synthetic.py` (full rewrite)
- Modify: `ml/tests/test_synthetic.py` (rewrite assertions for kitchen sink)

**Interfaces:**
- Consumes: `ENTITY_SUBTYPES`, `Example`, `LabeledSpan`, Faker
- Produces: `generate_examples(split: Split, count: int, seed: int) -> tuple[Example, ...]` with deterministic, split-disjoint, ASCII-only multi-subtype examples

- [ ] **Step 1: Rewrite failing synthetic tests**

Replace `ml/tests/test_synthetic.py` with contracts aligned to the new generator. Core tests:

```python
from itertools import combinations, pairwise

from piisser_ml.bio import TAGS
from piisser_ml.domain import ENTITY_SUBTYPES, Example, LabeledSpan
from piisser_ml.synthetic import generate_examples
from piisser_ml.tokenization import pretokenize_ascii

SPLITS = ("train", "validation", "test")


def entity_values(examples: tuple[Example, ...]) -> dict[str, set[str]]:
    values = {sub_type: set() for sub_type in ENTITY_SUBTYPES}
    for example in examples:
        for span in example.spans:
            values[span.sub_type].add(example.text[span.start:span.end])
    return values


def test_generation_is_reproducible() -> None:
    assert generate_examples("train", 40, 20260803) == generate_examples(
        "train", 40, 20260803
    )


def test_all_subtypes_appear() -> None:
    values = entity_values(generate_examples("train", 2_000, 1))
    for sub_type in ENTITY_SUBTYPES:
        assert len(values[sub_type]) >= 20, sub_type


def test_splits_do_not_share_entity_values() -> None:
    generated = {
        split: entity_values(generate_examples(split, 1_500, index + 1))
        for index, split in enumerate(SPLITS)
    }
    for left, right in combinations(SPLITS, 2):
        for sub_type in ENTITY_SUBTYPES:
            assert generated[left][sub_type].isdisjoint(generated[right][sub_type])


def test_splits_do_not_share_generated_text() -> None:
    texts = {
        split: {ex.text for ex in generate_examples(split, 300, 11)}
        for split in SPLITS
    }
    for left, right in combinations(SPLITS, 2):
        assert texts[left].isdisjoint(texts[right])


def test_generated_text_is_supported_ascii() -> None:
    for example in generate_examples("train", 400, 4):
        assert all(
            ch in "\t\n\r" or 0x20 <= ord(ch) <= 0x7E for ch in example.text
        )


def test_generated_spans_are_valid_and_non_overlapping() -> None:
    for example in generate_examples("validation", 500, 5):
        previous_end = 0
        for span in sorted(example.spans, key=lambda item: item.start):
            assert 0 <= span.start < span.end <= len(example.text)
            assert span.start >= previous_end
            previous_end = span.end


def test_generation_represents_every_bio_tag() -> None:
    represented = {"O"}
    for example in generate_examples("test", 800, 6):
        tokens = pretokenize_ascii(example.text)
        for span in example.spans:
            subtype = span.sub_type.upper()
            represented.add(f"B-{subtype}")
            entity_tokens = [
                token
                for token in tokens
                if span.start <= token.start and token.end <= span.end
            ]
            if len(entity_tokens) > 1:
                represented.add(f"I-{subtype}")
    assert represented == set(TAGS)


def test_includes_template_and_free_prose_shapes() -> None:
    examples = generate_examples("train", 800, 9)
    texts = [example.text for example in examples if example.spans]
    assert any(
        marker in text
        for text in texts
        for marker in ("Ticket", "Invoice", "Subject:", "KYC", "log:")
    )
    assert any("\n" in text for text in texts)
    assert any(len(example.spans) >= 3 for example in examples)


def test_hard_negatives_exist_and_are_disjoint() -> None:
    generated = {}
    for split in SPLITS:
        negatives = {
            example.text
            for example in generate_examples(split, 1_200, 7)
            if not example.spans
        }
        assert len(negatives) >= 24
        generated[split] = negatives
    for left, right in combinations(SPLITS, 2):
        assert generated[left].isdisjoint(generated[right])
```

- [ ] **Step 2: Run synthetic tests to verify failure**

Run: `cd ml && uv run pytest tests/test_synthetic.py -q`

Expected: FAIL against the old person/address generator.

- [ ] **Step 3: Implement Faker-backed `synthetic.py`**

Rewrite `ml/src/piisser_ml/synthetic.py` with this structure (implement fully; do not leave stubs):

1. **ASCII helper**

```python
def _is_supported_ascii(text: str) -> bool:
    return all(ch in "\t\n\r" or 0x20 <= ord(ch) <= 0x7E for ch in text)
```

2. **Split seeds** — map split → base seed offset so pools never share values:

```python
_SPLIT_SEEDS: dict[Split, int] = {
    "train": 11,
    "validation": 29,
    "test": 47,
}
```

3. **Pool builder** — for each subtype, generate `pool_size` (at least 256) unique ASCII values via Faker providers:

| subtype | Faker source (ASCII-filtered) |
|---|---|
| person | `fake.name()` |
| address | `f"{fake.building_number()} {fake.street_name()} {fake.street_suffix()}"` (+ optional unit) |
| email | `fake.email()` |
| phone | `fake.numerify("+1-###-###-####")` |
| ip_address | alternate `fake.ipv4()` / `fake.ipv6()` |
| payment_card | `fake.credit_card_number()` |
| ssn | `fake.ssn()` |
| date_of_birth | `fake.date_of_birth().isoformat()` |
| passport | `fake.bothify("??######").upper()` |
| drivers_license | `fake.bothify("?##-###-####").upper()` |
| iban | `fake.iban()` |
| username | `fake.user_name()` |
| url | `fake.url()` |

Use `Faker("en_US")` + `fake.seed_instance(split_seed + subtype_index)` and a retry loop until unique ASCII values fill the pool.

4. **Document templates** — at least 8 split-partitioned template families with `{field}` slots, e.g.:

```text
Ticket {id_token}: caller {person} at {email} reported outage from {ip_address}.
Invoice for {person}\nShip to {address}\nCard {payment_card}\nDOB {date_of_birth}
Subject: KYC for {username}\nPassport {passport}; licence {drivers_license}; IBAN {iban}
Support note: phone {phone}; profile {url}
```

Partition wording by split (different boilerplate words per split) so template signatures stay disjoint.

5. **Free prose** — generate 1–3 Faker sentences, choose 1–4 subtypes, splice values with surrounding punctuation from `{". ", "; ", ", ", " ", "\n"}` while tracking span offsets. Skip splice positions that would overlap.

6. **Negatives** — per-split pools of texts that mention labels without values, title-case project names, fake streets without numbers, invalid card-shaped digit runs, etc., with empty spans.

7. **Scheduler** — shuffle cycle over example kinds: single-subtype template, multi-subtype template, free prose, negatives. Guarantee every subtype appears across a large `count`.

8. **Renderer** — parse `{field}` templates with `string.Formatter`, append literals/values, emit `LabeledSpan(sub_type, start, end)` using ASCII byte offsets (`len(chunk.encode("ascii"))`), same as today.

Keep `generate_examples` signature unchanged.

- [ ] **Step 4: Run synthetic tests**

Run: `cd ml && uv run pytest tests/test_synthetic.py -q`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add ml/src/piisser_ml/synthetic.py ml/tests/test_synthetic.py
git commit -m "Rewrite synthetic PII generation with Faker prose"
```

---

### Task 4: Wire tokenization, metrics, inference, artifacts to all subtypes

**Files:**
- Modify: `ml/src/piisser_ml/tokenization.py` (`_TAG_DETAILS`)
- Modify: `ml/src/piisser_ml/metrics.py` (`_SUBTYPES`)
- Modify: `ml/src/piisser_ml/inference.py` (`_SUPPORTED_SUBTYPES`)
- Modify: `ml/src/piisser_ml/artifacts.py` (schema 3 + by_subtype keys)
- Modify: `ml/tests/test_tokenization.py`, `test_metrics.py`, `test_inference.py`, `test_artifacts.py`, `test_training.py` as needed for schema/tags/subtype dicts

**Interfaces:**
- Consumes: `ENTITY_SUBTYPES`, `TAGS`
- Produces: encoding/decoding/metrics/artifact validation that understand all kitchen-sink subtypes

- [ ] **Step 1: Update `_TAG_DETAILS` and `_SUBTYPES` / supported sets**

In `tokenization.py`:

```python
from piisser_ml.domain import ENTITY_SUBTYPES, EntitySubtype

_TAG_DETAILS: tuple[tuple[str, EntitySubtype] | None, ...] = (None,) + tuple(
    (prefix, sub_type)
    for sub_type in ENTITY_SUBTYPES
    for prefix in ("B", "I")
)
```

In `metrics.py`:

```python
from piisser_ml.domain import ENTITY_SUBTYPES, DetectedSpan, EntitySubtype, LabeledSpan

_SUBTYPES: tuple[EntitySubtype, ...] = ENTITY_SUBTYPES
```

In `inference.py`, set `_SUPPORTED_SUBTYPES = frozenset(ENTITY_SUBTYPES)`.

In `artifacts.py`:
- Accept `schema_version == 3` only
- Require `by_subtype` keys == `frozenset(ENTITY_SUBTYPES)`
- Loop metrics/model-card checks over `ENTITY_SUBTYPES`

- [ ] **Step 2: Fix unit tests that hard-code person/address-only tags or schema 2**

Search and update fixtures:

```bash
cd ml && rg -n "schema_version.: 2|B-PERSON|\"person\".*\"address\"|by_subtype" tests
```

For metrics fixtures, include every subtype with passing scores when testing gate success; for failure cases, keep one subtype below threshold.

For artifact JSON fixtures in tests, use `schema_version: 3` and full `TAGS`.

- [ ] **Step 3: Run focused ML unit tests (excluding full training)**

Run:

```bash
cd ml
uv run pytest tests/test_domain_tags.py tests/test_synthetic.py tests/test_tokenization.py tests/test_metrics.py tests/test_bio.py tests/test_inference.py tests/test_artifacts.py tests/test_app.py tests/test_settings.py -q
```

Expected: PASS (training/artifact-on-disk tests that require regenerated model may still fail until Task 6 — if `test_artifacts.py` loads `ml/artifacts`, temporarily allow those cases to fail only if they assert schema 2 on the checked-in artifact; fix assertions in Task 6 after retrain, or skip disk artifact schema assertions until then by asserting against constructed fixtures only).

If checked-in artifact tests fail on schema mismatch, change those tests to use temporary fixture directories with schema 3 stubs for unit tests, and keep a separate smoke that will pass after retrain.

- [ ] **Step 4: Commit**

```bash
git add ml/src/piisser_ml/tokenization.py ml/src/piisser_ml/metrics.py ml/src/piisser_ml/inference.py ml/src/piisser_ml/artifacts.py ml/tests
git commit -m "Expand BIO wiring, metrics, and artifact schema checks"
```

---

### Task 5: Training pipeline counts and model card

**Files:**
- Modify: `ml/src/piisser_ml/training.py`
- Modify: `ml/tests/test_training.py`

**Interfaces:**
- Produces: training that requests larger synthetic sets, writes `schema_version=3`, and model card listing all subtypes

- [ ] **Step 1: Update training constants and card**

Raise example counts enough for thirteen classes, starting point:

```python
_TRAINING_EXAMPLES = 8_000
_VALIDATION_EXAMPLES = 1_600
_TEST_EXAMPLES = 1_600
```

Write manifest with `schema_version=3`.

Update `_model_card` to describe kitchen-sink PII detection and emit precision/recall lines for every entry in `ENTITY_SUBTYPES`.

- [ ] **Step 2: Fix training unit tests**

Update stubs/expectations in `tests/test_training.py` for schema 3, tag list length, and model-card subtype lines.

- [ ] **Step 3: Run training unit tests**

Run: `cd ml && uv run pytest tests/test_training.py -q`

Expected: PASS

- [ ] **Step 4: Commit**

```bash
git add ml/src/piisser_ml/training.py ml/tests/test_training.py
git commit -m "Scale training and model card for kitchen-sink PII"
```

---

### Task 6: Retrain and promote schema 3 artifacts

**Files:**
- Replace: `ml/artifacts/manifest.json`, `metrics.json`, `model-card.md`, `vocabulary.txt`, `model/`

**Interfaces:**
- Produces: checked-in artifact that passes `verify_artifact` and synthetic release gates

- [ ] **Step 1: Train into a fresh directory**

Run (long-running):

```bash
cd ml
uv run piisser-train --output-dir artifacts-next --seed 20260803
```

Expected: command exits 0; writes `artifacts-next/` with manifest schema 3 and metrics that pass gates.

If gates fail, increase `_TRAINING_EXAMPLES` / epochs slightly, fix synthetic coverage for weak subtypes, and retry — do not lower gate thresholds.

- [ ] **Step 2: Promote artifacts**

Replace `ml/artifacts` with the successful output (delete/replace `model/` tree carefully):

```bash
cd ml
rm -rf artifacts
mv artifacts-next artifacts
```

On Windows PowerShell:

```powershell
cd ml
Remove-Item -Recurse -Force artifacts
Rename-Item artifacts-next artifacts
```

- [ ] **Step 3: Verify artifact load + ML tests**

Run:

```bash
cd ml
uv run pytest -q
```

Expected: PASS

- [ ] **Step 4: Commit**

```bash
git add ml/artifacts ml/src/piisser_ml/training.py
git commit -m "Release schema 3 kitchen-sink PII model artifacts"
```

---

### Task 7: Go domain + OpenAPI subtype expansion

**Files:**
- Modify: `api/internal/domain/entity.go`
- Modify: `api/internal/httpapi/openapi.json`
- Modify: `api/internal/httpapi/openapi_test.go`

**Interfaces:**
- Produces: Go constants and OpenAPI enum including all kitchen-sink subtypes plus `api_secret`

- [ ] **Step 1: Write/extend OpenAPI test expectations**

In `openapi_test.go`, expand the required subtype list to:

```go
[]string{
    "person", "address", "email", "phone", "ip_address", "payment_card",
    "ssn", "date_of_birth", "passport", "drivers_license", "iban",
    "username", "url", "api_secret",
}
```

- [ ] **Step 2: Run test to verify failure**

Run: `cd api && go test ./internal/httpapi -run OpenAPI -count=1`

Expected: FAIL on missing enum values.

- [ ] **Step 3: Implement domain + OpenAPI**

Add to `entity.go`:

```go
SubTypeSSN             SubType = "ssn"
SubTypeDateOfBirth     SubType = "date_of_birth"
SubTypePassport        SubType = "passport"
SubTypeDriversLicense  SubType = "drivers_license"
SubTypeIBAN            SubType = "iban"
SubTypeUsername        SubType = "username"
SubTypeURL             SubType = "url"
```

Add the same strings to the OpenAPI `DetectedEntity.properties.sub_type.enum` array.

- [ ] **Step 4: Run OpenAPI tests**

Run: `cd api && go test ./internal/httpapi -count=1`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add api/internal/domain/entity.go api/internal/httpapi/openapi.json api/internal/httpapi/openapi_test.go
git commit -m "Add kitchen-sink PII subtypes to Go domain and OpenAPI"
```

---

### Task 8: Go inference client accepts all model subtypes

**Files:**
- Modify: `api/internal/inference/client.go`
- Modify: `api/internal/inference/client_test.go`

**Interfaces:**
- Consumes: new `domain.SubType*` constants
- Produces: `mapSubType` accepting every model PII subtype; still rejects unknown values

- [ ] **Step 1: Add table-driven acceptance test**

```go
func TestDetectMapsAllModelSubtypes(t *testing.T) {
	subtypes := []domain.SubType{
		domain.SubTypePerson,
		domain.SubTypeAddress,
		domain.SubTypeEmail,
		domain.SubTypePhone,
		domain.SubTypeIPAddress,
		domain.SubTypePaymentCard,
		domain.SubTypeSSN,
		domain.SubTypeDateOfBirth,
		domain.SubTypePassport,
		domain.SubTypeDriversLicense,
		domain.SubTypeIBAN,
		domain.SubTypeUsername,
		domain.SubTypeURL,
	}
	for _, subType := range subtypes {
		t.Run(string(subType), func(t *testing.T) {
			input := []byte("abcdefghij")
			payload := `{"entities":[{"sub_type":"` + string(subType) + `","start":0,"end":4,"confidence":0.9}]}`
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				io.WriteString(w, payload)
			}))
			defer server.Close()
			candidates, err := clientFor(t, server.URL, 1<<20).Detect(context.Background(), input)
			if err != nil {
				t.Fatal(err)
			}
			if len(candidates) != 1 || candidates[0].SubType != subType || candidates[0].Type != domain.EntityTypePII {
				t.Fatalf("unexpected %#v", candidates)
			}
		})
	}
}
```

Keep an existing unknown-subtype rejection test (e.g. `"sub_type":"nope"` → `ErrInvalidResponse`).

- [ ] **Step 2: Run test to verify failure**

Run: `cd api && go test ./internal/inference -run MapsAllModelSubtypes -count=1`

Expected: FAIL for new subtypes.

- [ ] **Step 3: Expand `mapSubType`**

```go
func mapSubType(value string) (domain.SubType, error) {
	switch value {
	case string(domain.SubTypePerson):
		return domain.SubTypePerson, nil
	case string(domain.SubTypeAddress):
		return domain.SubTypeAddress, nil
	case string(domain.SubTypeEmail):
		return domain.SubTypeEmail, nil
	case string(domain.SubTypePhone):
		return domain.SubTypePhone, nil
	case string(domain.SubTypeIPAddress):
		return domain.SubTypeIPAddress, nil
	case string(domain.SubTypePaymentCard):
		return domain.SubTypePaymentCard, nil
	case string(domain.SubTypeSSN):
		return domain.SubTypeSSN, nil
	case string(domain.SubTypeDateOfBirth):
		return domain.SubTypeDateOfBirth, nil
	case string(domain.SubTypePassport):
		return domain.SubTypePassport, nil
	case string(domain.SubTypeDriversLicense):
		return domain.SubTypeDriversLicense, nil
	case string(domain.SubTypeIBAN):
		return domain.SubTypeIBAN, nil
	case string(domain.SubTypeUsername):
		return domain.SubTypeUsername, nil
	case string(domain.SubTypeURL):
		return domain.SubTypeURL, nil
	default:
		return "", ErrInvalidResponse
	}
}
```

Do not map `api_secret` from the model client.

- [ ] **Step 4: Run inference package tests**

Run: `cd api && go test ./internal/inference -count=1`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add api/internal/inference/client.go api/internal/inference/client_test.go
git commit -m "Accept kitchen-sink model subtypes in inference client"
```

---

### Task 9: Amend platform design doc + final verification

**Files:**
- Modify: `docs/superpowers/specs/2026-08-02-piisser-platform-design.md` (entity table / model scope paragraphs)
- Optionally touch: `docs/HLD.md` if it still says person/address-only for the model

**Interfaces:**
- Produces: docs consistent with kitchen-sink model + regex dual path

- [ ] **Step 1: Update platform design entity table**

Replace the “initial entity set” / model-only person+address wording with:

- Model emits all thirteen PII subtypes from the 2026-08-03 design
- Regex still covers email, phone, ip_address, payment_card, api_secret
- Merge prefers regex on overlap
- Synthetic generation uses Faker `en_US` with templates + free prose
- Artifact schema version 3

Link to `docs/superpowers/specs/2026-08-03-faker-kitchen-sink-pii-design.md`.

- [ ] **Step 2: Full verification**

```bash
cd ml && uv run pytest -q
cd api && go test ./...
```

Expected: all PASS

- [ ] **Step 3: Commit**

```bash
git add docs/superpowers/specs/2026-08-02-piisser-platform-design.md docs/HLD.md
git commit -m "Align platform docs with kitchen-sink Faker PII design"
```

---

## Spec coverage checklist

| Spec requirement | Task |
|---|---|
| Faker `en_US` pools + ASCII filter | 2, 3 |
| Templates + free prose mix | 3 |
| Thirteen model subtypes | 1, 3, 4, 7, 8 |
| `api_secret` not modeled | 1, 8 |
| `generate_examples` signature preserved | 3 |
| BIO 27 tags / schema 3 | 1, 4, 5, 6 |
| Metrics for all subtypes + gates | 4, 5, 6 |
| Retrain + check in artifacts | 6 |
| Go domain/OpenAPI | 7 |
| Inference `mapSubType` expansion | 8 |
| Regex still second opinion / wins overlap | unchanged merge; covered by existing tests + docs in 9 |
| Docs amended | 9 |

## Self-review notes

- No TBD placeholders.
- Subtype strings are identical across Python `ENTITY_SUBTYPES`, BIO tags (`upper()`), Go constants, and OpenAPI enum.
- Training volume numbers may need tuning during Task 6 if gates fail; thresholds themselves stay fixed per spec.
