# PiiSSer ML Model Card

BERT Small token classifier for exact-span person and address detection.

## Training

- Seed: 20260802
- Training examples: 2000
- Validation examples: 400
- Maximum epochs: 8

## Evaluation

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
