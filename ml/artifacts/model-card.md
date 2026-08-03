# PiiSSer ML Model Card

BERT Small token classifier for exact-span PII detection.

## Release scope (checked-in artifact)

This release artifact is **schema version 2** and labels only:

- `person`
- `address`

BIO tags: `O`, `B-PERSON`, `I-PERSON`, `B-ADDRESS`, `I-ADDRESS`.

The training package now targets **schema version 3** kitchen-sink PII
(`person`, `address`, `email`, `phone`, `ip_address`, `payment_card`, `ssn`,
`date_of_birth`, `passport`, `drivers_license`, `iban`, `username`, `url`) using
Faker `en_US` synthetic prose. A gated schema-3 retrain and artifact promotion
are required before those subtypes are present in the checked-in release model.
See [docs/superpowers/specs/2026-08-03-faker-kitchen-sink-pii-design.md](../../docs/superpowers/specs/2026-08-03-faker-kitchen-sink-pii-design.md).

## Training

- Seed: 20260802
- Training examples: 2000
- Validation examples: 400
- Maximum epochs: 8
- Preset: `bert_small_en_uncased`
- Sequence length: 128 tokens (overlap 32)

## Evaluation

Held-out synthetic test set for this release artifact:

- Test examples: 400
- Macro precision: 0.983333
- Macro recall: 0.983333
- Macro F1: 0.983333
- Person precision: 0.966667
- Person recall: 0.966667
- Address precision: 1.000000
- Address recall: 1.000000

Metrics require exact subtype, start, and end matches. Predictions use a 0.80 confidence threshold.

## Limitations

Evaluation uses synthetic data only; results do not establish performance on real-world personal data.

This card describes the checked-in schema-2 person/address weights. It does not
claim kitchen-sink subtype performance until a schema-3 artifact is trained,
gated, and promoted into `ml/artifacts/`.
