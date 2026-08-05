.PHONY: format format-check lint test test-go test-ml model model-check images compose-up compose-down helm-check e2e e2e-ps verify

format:
	cd api && gofmt -w .
	cd ml && uv run ruff format src tests

format-check:
	test -z "$$(cd api && gofmt -l .)"
	cd ml && uv run ruff format --check src tests

lint:
	cd api && go vet ./...
	cd ml && uv run ruff check src tests

test-go:
	cd api && go test -race ./...

test-ml:
	cd ml && uv run pytest -q

test: test-go test-ml

model:
	test ! -e ml/artifacts.next
	cd ml && uv run piisser-train --output artifacts.next --seed 20260802

model-check:
	cd ml && uv run python -m piisser_ml.artifacts verify artifacts

images:
	docker compose build

compose-up:
	docker compose up -d --build

compose-down:
	docker compose down --remove-orphans

helm-check:
	helm lint deploy/helm/piisser --set hmac.existingSecret=piisser-hmac
	uv run --project ml python tests/test_helm_contract.py

e2e:
	bash tests/e2e.sh

e2e-ps:
	pwsh -File tests/e2e.ps1

verify: format-check lint test model-check images helm-check e2e
