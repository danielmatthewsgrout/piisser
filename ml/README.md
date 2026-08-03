# PiiSSER ML package

Offline training and loopback inference for kitchen-sink PII span detection.

## Commands

```bash
uv sync
uv run pytest -q
uv run piisser-train --output artifacts.next --seed 20260802
```

From the repo root, `make model` and `make model-check` wrap training and artifact
validation. Prefer Python 3.13 with the locked TensorFlow dependency (`uv sync`).

## Artifacts

Checked-in release files live under `artifacts/` (manifest, metrics, model card,
vocabulary, SavedModel). Training writes a candidate directory such as
`artifacts.next` and does not overwrite the release tree until you promote it.

Synthetic examples are generated in memory with Faker (`en_US`) using document
templates and free prose. Evaluation is synthetic-only; see the model card
limitations statement.

Design notes:

- [Kitchen-sink Faker PII](../docs/superpowers/specs/2026-08-03-faker-kitchen-sink-pii-design.md)
- [Platform design](../docs/superpowers/specs/2026-08-02-piisser-platform-design.md)
