# Faker kitchen-sink PII detection design

**Date:** 2026-08-03  
**Status:** Approved for planning  
**Amends:** `docs/superpowers/specs/2026-08-02-piisser-platform-design.md` (model entity set, synthetic generation, artifact schema)

## Goal

Make synthetic training as realistic as practical by generating large volumes of PII with the Faker library (`en_US`), embedding those values in mixed document templates and free prose, expanding the TensorFlow model to label a kitchen-sink PII subtype set, and updating the Go API so model hits for every new subtype flow through merge alongside existing regex detectors.

## Decisions

| Topic | Choice |
|---|---|
| Label scope | Expand beyond person/address |
| Subtype set | Kitchen sink (see below) |
| Model vs regex | Model emits the full set; regex remains a second opinion / merge source |
| Surrounding text | Mix of document templates and free-prose splicing |
| Faker locale | `en_US` only |
| Delivery scope | Full stack: ML generator, model, artifacts, Go domain, OpenAPI, inference client |
| Approach | Unified BIO expansion (single classifier head over all PII subtypes) |

## Entity taxonomy

### Model-labelled PII subtypes

| `sub_type` | Source in synthetic data | Notes |
|---|---|---|
| `person` | Faker name | Existing |
| `address` | Faker street address | Existing; ASCII only |
| `email` | Faker email | Also covered by regex |
| `phone` | Faker phone | Also covered by regex |
| `ip_address` | Faker IPv4/IPv6 | Also covered by regex |
| `payment_card` | Faker credit card | Also covered by regex; keep existing subtype name |
| `ssn` | US SSN | Model-only in this pass |
| `date_of_birth` | Date strings | Model-only in this pass |
| `passport` | Passport-style ID | Model-only in this pass |
| `drivers_license` | Licence-style ID | Model-only in this pass |
| `iban` | IBAN / account-style | Model-only in this pass |
| `username` | Handle / username | Model-only in this pass |
| `url` | URL | Model-only in this pass |

### Out of model scope

- `api_secret` remains regex-only (`type: secret`). It is not a model BIO label.

### Entity type

All model subtypes map to `type: pii` in the Go API and ML inference response.

## System shape

```text
Faker pools (per split)
    -> document templates + free-prose splicing
    -> labeled Examples (ASCII, exact spans)
    -> BIO encode / train BERT Small token classifier
    -> schema_version 3 artifact
    -> ML /infer emits any kitchen-sink subtype
    -> Go inference client maps subtypes
    -> Merge(regex candidates + model candidates)
    -> HMAC digests, API response
```

Merge keeps the existing winner rule: **regex beats model** on overlapping spans. For email, phone, IP, and payment card, regex wins when both fire; the model covers gaps and owns subtypes regex does not know.

## Synthetic generation

### Public API

Keep `generate_examples(split: Split, count: int, seed: int) -> tuple[Example, ...]`. Training continues to call this entry point.

### Faker pools

- Dependency: add `faker` to `ml/pyproject.toml` and lockfile.
- Locale: `en_US` only.
- For each split (`train`, `validation`, `test`), build large deterministic pools per subtype from a split-specific Faker seed so entity **values** do not leak across splits.
- Reject and regenerate any value containing bytes outside the platform ASCII set (HT, LF, CR, and `0x20`–`0x7E`).

### Example styles

1. **Document templates** — support tickets, HR notes, invoices, emails, log lines, KYC-style forms. Named slots (`{person}`, `{email}`, …) filled from pools; span offsets recorded while rendering.
2. **Free prose** — Faker sentences/paragraphs with one or more PII values spliced at random ASCII-safe positions.

Also generate hard negatives: lookalike non-entities (project names, route labels, non-Luhn cards, empty labelled fields).

### Coverage requirements

- Single-entity and multi-entity examples with non-overlapping spans.
- Schedule must exercise every model subtype.
- Boundary variety after entities: `.` `;` `,` space, newline, and end-of-string.
- Example length stays practical for 128-token BERT windows with overlap; do not reintroduce an obsolete hard module-level 512-byte constant.
- Generation remains seed-reproducible.

## ML model, metrics, and artifacts

### BIO and domain

- Expand `EntitySubtype` to the kitchen-sink list above.
- Expand `TAGS` to `O` plus `B-` / `I-` for every subtype (27 tags total: 1 + 13×2).
- Classifier output width follows `len(TAGS)`.

### Artifact contract

- Bump `schema_version` to **3**.
- Reject schema version 2 artifacts at load time.
- Regenerate and check in `ml/artifacts/` after a successful gated retrain.
- Model card lists all subtypes and retains the synthetic-results limitation statement.

### Metrics and gates

- Extend `by_subtype` metrics to every model subtype.
- Keep existing macro gates and per-entity precision/recall floors (≥ 0.80) on the synthetic holdout.
- Increase training/validation/test example counts as needed so rare subtypes still meet gates.

### Inference service

- `/infer` may return any kitchen-sink subtype above the confidence threshold.
- Still never logs, caches, or writes inference content.
- Still loopback-only binding.

## Go API changes

### Domain and OpenAPI

Add constants and OpenAPI `sub_type` enum values for:

`ssn`, `date_of_birth`, `passport`, `drivers_license`, `iban`, `username`, `url`

Keep existing: `person`, `address`, `email`, `phone`, `ip_address`, `payment_card`, `api_secret`.

### Inference client

- `mapSubType` accepts every model PII subtype.
- Map all of them to `EntityTypePII`, `SourceModel`, priority `0`.
- Continue rejecting unknown subtypes and invalid spans/confidence.

### Patterns

- No new regex rules required for the model-only newcomers in this pass.
- Existing email/phone/IP/payment_card/api_secret rules stay unchanged.

### Documentation

Update platform design notes and any contract tests that enumerate subtypes (OpenAPI, inference client, helm/pattern contracts if they assert the enum).

## Testing

### ML

- Determinism for a fixed `(split, count, seed)`.
- Split-disjoint entity values and generated texts.
- ASCII-only text; valid non-overlapping spans.
- All subtypes appear in positive examples; hard negatives remain span-empty.
- Template and free-prose paths both contribute.
- BIO/tokenization/metrics/artifact/inference tests updated for the larger tag set and schema version 3.
- Retrain passes synthetic release gates before artifacts are promoted.

### Go

- OpenAPI enum includes every subtype.
- Inference client accepts each model subtype and rejects unknowns.
- Merge still prefers regex over model on overlap.

## Risks and mitigations

| Risk | Mitigation |
|---|---|
| Rare BIO classes starve | Explicit schedule coverage; larger example counts |
| Faker emits non-ASCII or odd punctuation | ASCII filter + regenerate; prefer providers that stay printable |
| Model/regex disagreement on structured types | Existing merge: regex wins on overlap |
| v2 artifacts break deployments | Schema bump with explicit rejection; retrain and ship v3 together |
| Retrain cost / flaky gates | Keep determinism; tune counts/epochs only as needed for synthetic gates |

## Non-goals

- Adding regex validators for SSN, passport, IBAN, username, URL, or date of birth in this pass.
- Multi-locale Faker or non-ASCII training text.
- Changing the secret detection story for `api_secret`.
- Claiming real-world PII performance; evaluation remains synthetic-only.

## Implementation follow-up

After this spec is accepted, produce an implementation plan under `docs/superpowers/plans/` covering ML synthetic rewrite, BIO/domain/metrics/artifact updates, retraining, and Go/OpenAPI/client changes.
