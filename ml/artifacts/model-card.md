# PiiSSer ML Model Card

BERT Small token classifier for exact-span kitchen-sink PII detection.

## Training

- Seed: 20260802
- Training examples: 8000
- Validation examples: 1600
- Maximum epochs: 8

## Evaluation

- Test examples: 1600
- Macro precision: 0.987133
- Macro recall: 0.985888
- Macro F1: 0.986507
- Person precision: 0.974922
- Person recall: 0.968847
- Address precision: 0.887218
- Address recall: 0.887218
- Email precision: 1.000000
- Email recall: 1.000000
- Phone precision: 1.000000
- Phone recall: 1.000000
- Ip Address precision: 1.000000
- Ip Address recall: 1.000000
- Payment Card precision: 0.990196
- Payment Card recall: 0.995074
- Ssn precision: 1.000000
- Ssn recall: 1.000000
- Date Of Birth precision: 1.000000
- Date Of Birth recall: 1.000000
- Passport precision: 1.000000
- Passport recall: 0.989796
- Drivers License precision: 1.000000
- Drivers License recall: 1.000000
- Iban precision: 1.000000
- Iban recall: 1.000000
- Username precision: 0.980392
- Username recall: 0.975610
- Url precision: 1.000000
- Url recall: 1.000000

Metrics require exact subtype, start, and end matches. Predictions use a 0.80 confidence threshold.

## Limitations

Evaluation uses synthetic data only; results do not establish performance on real-world personal data.
