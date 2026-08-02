# PiiSSER

PII, Sensitive, and Secret Entity Recognition platform: a Go API gateway with a
private TensorFlow sidecar.

## Local commands

```text
make format
make format-check
make lint
make test
make test-go
make test-ml
make model
make model-check
make images
make compose-up
make compose-down
make helm-check
make e2e
make verify
```

`make verify` runs format checks, lint, unit tests, model artifact checks, image
builds, Helm checks, and end-to-end tests in that order.

Operator docs, Compose, and Helm packaging land with the deployment tasks.
