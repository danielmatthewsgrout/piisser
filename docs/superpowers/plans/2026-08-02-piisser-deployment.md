# PiiSSER deployment and end-to-end implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Package the Go gateway and TensorFlow sidecar for local, Kubernetes, and OpenShift use and verify the complete security and API contract.

**Architecture:** Immutable non-root images run as two read-only containers in one pod. Docker Compose provides the same topology locally. A Helm chart exposes only the Go port and injects read-only regex configuration and an existing HMAC Secret.

**Tech stack:** Docker 29, Docker Compose, Helm 4, Kubernetes 1.36, OpenShift Route resources, GitHub Actions, Make, and shell-based end-to-end checks.

## Global constraints

- Build the Go image with Go 1.26.5.
- Build the ML image with Python 3.13 and the locked TensorFlow CPU dependency.
- Do not download a model at runtime.
- Bind the ML service only to `127.0.0.1:8091`.
- Expose only the Go service on port 8080.
- Run both containers without root, privilege escalation, or Linux capabilities.
- Use read-only root filesystems and no writable volumes.
- Support an arbitrary non-root OpenShift UID.
- Require an existing Kubernetes Secret containing a base64 HMAC key file.
- Keep request data out of files, logs, traces, environment variables, and command arguments in production.
- Keep imports at module scope.
- Do not add explanatory code comments unless the code cannot be understood without one.
- Do not create git commits unless the user separately requests them.

## File map

```text
.github/workflows/ci.yml
.gitignore
Makefile
README.md
docker-compose.yml
deploy/docker/api.Dockerfile
deploy/docker/ml.Dockerfile
deploy/docker/dev-hmac-key.b64
deploy/helm/piisser/Chart.yaml
deploy/helm/piisser/values.yaml
deploy/helm/piisser/values.schema.json
deploy/helm/piisser/files/patterns.json
deploy/helm/piisser/templates/_helpers.tpl
deploy/helm/piisser/templates/configmap.yaml
deploy/helm/piisser/templates/deployment.yaml
deploy/helm/piisser/templates/ingress.yaml
deploy/helm/piisser/templates/networkpolicy.yaml
deploy/helm/piisser/templates/route.yaml
deploy/helm/piisser/templates/service.yaml
deploy/helm/piisser/templates/serviceaccount.yaml
tests/test_container_contract.py
tests/test_helm_contract.py
tests/e2e.sh
```

---

### Task 1: Add repository-wide commands and generated-file policy

**Files:**
- Modify: `.gitignore`
- Create: `Makefile`
- Modify: `README.md`

**Interfaces:**
- Consumes: the completed `api` and `ml` modules.
- Produces: stable local commands for format, lint, unit tests, model checks, images, chart checks, and end-to-end tests.

- [ ] **Step 1: Write the command contract**

The root Makefile must expose:

```text
format
format-check
lint
test
test-go
test-ml
model
model-check
images
compose-up
compose-down
helm-check
e2e
verify
```

`verify` runs format checks, lint, unit tests, artifact checks, image builds, Helm checks, and end-to-end tests in that order.

- [ ] **Step 2: Verify commands fail before implementation**

Run:

```bash
make format-check
make test
make model-check
make helm-check
```

Expected: commands fail because the root targets do not exist.

- [ ] **Step 3: Implement the Makefile**

Use these command bodies:

```make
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

verify: format-check lint test model-check images helm-check e2e
```

Do not put cleanup commands on `verify`; `tests/e2e.sh` owns cleanup with a trap.

- [ ] **Step 4: Update ignored local outputs**

Ignore Python environments, caches, coverage, Go test binaries, local candidate model directories, local Helm render output, and editor files. Do not ignore `ml/artifacts`, `ml/uv.lock`, or deployment files.

- [ ] **Step 5: Run the available root checks**

Run:

```bash
make format-check
make lint
make test
make model-check
```

Expected: all checks pass before container and chart targets are added.

---

### Task 2: Build hardened images and local Compose topology

**Files:**
- Create: `tests/test_container_contract.py`
- Create: `deploy/docker/api.Dockerfile`
- Create: `deploy/docker/ml.Dockerfile`
- Create: `deploy/docker/dev-hmac-key.b64`
- Create: `docker-compose.yml`

**Interfaces:**
- Produces: images `piisser-api` and `piisser-ml`.
- Produces: a local stack with external port 8080 and internal loopback port 8091.

- [ ] **Step 1: Write a failing container contract test**

`tests/test_container_contract.py` must run `docker compose config --format json`, parse JSON, and assert:

```python
services = config["services"]
assert set(services) == {"api", "ml"}
assert services["api"]["read_only"] is True
assert services["ml"]["read_only"] is True
assert services["api"]["cap_drop"] == ["ALL"]
assert services["ml"]["cap_drop"] == ["ALL"]
assert services["api"]["security_opt"] == ["no-new-privileges:true"]
assert services["ml"]["security_opt"] == ["no-new-privileges:true"]
assert services["api"]["network_mode"] == "service:ml"
assert "ports" not in services["api"]
assert services["ml"]["ports"][0]["published"] == "8080"
assert services["ml"]["ports"][0]["target"] == 8080
assert services["ml"]["environment"]["PIISSER_ML_HOST"] == "127.0.0.1"
assert services["api"]["environment"]["PIISSER_INFERENCE_URL"] == "http://127.0.0.1:8091"
```

Also require image names `piisser-api:local` and `piisser-ml:local`, core ulimits of zero, no published 8091 port, and no writable volumes. Inspect both Dockerfiles and require a non-root `USER`, no `curl`, no runtime package installer command, and no remote model URL.

- [ ] **Step 2: Run the contract test and verify failure**

Run: `uv run --project ml python tests/test_container_contract.py`

Expected: FAIL because the Compose and Docker files do not exist.

- [ ] **Step 3: Implement the API image**

Use a multi-stage Dockerfile:

```dockerfile
FROM golang:1.26.5-alpine AS build
WORKDIR /src
COPY api/go.mod api/go.sum ./
RUN go mod download
COPY api/ ./
RUN CGO_ENABLED=0 go build -trimpath -ldflags="-s -w" -o /out/piisser ./cmd/piisser

FROM gcr.io/distroless/static-debian12:nonroot
COPY --from=build /out/piisser /piisser
USER 65532:65532
EXPOSE 8080
ENTRYPOINT ["/piisser"]
```

The runtime image has no shell, package manager, writable application directory, or certificate download step.

- [ ] **Step 4: Implement the ML image**

Use a Python 3.13 slim build stage with uv and a slim runtime stage. Install only locked production dependencies into `/opt/venv`, copy package source and `ml/artifacts`, and set:

```dockerfile
ENV PATH="/opt/venv/bin:$PATH" \
    HOME="/nonexistent" \
    PYTHONDONTWRITEBYTECODE="1" \
    PYTHONUNBUFFERED="1" \
    TF_CPP_MIN_LOG_LEVEL="2" \
    PIISSER_MODEL_DIR="/opt/piisser/artifacts"
USER 65532:65532
ENTRYPOINT ["piisser-ml"]
```

Do not run training in the image build. The locked artifact from the repository is the only model copied.

- [ ] **Step 5: Add the local development key**

`deploy/docker/dev-hmac-key.b64` contains standard base64 for exactly 32 fixed bytes. Its filename and README text must say it is public test material and must never be used outside local development.

- [ ] **Step 6: Implement Docker Compose**

Use one pod-like network mode by setting the API service to `network_mode: "service:ml"`. Publish `8080:8080` on the ML service because it owns the shared network namespace, but do not expose port 8091. Keep API as the only process listening on 8080.

Both services use:

```yaml
read_only: true
cap_drop:
  - ALL
security_opt:
  - no-new-privileges:true
pids_limit: 256
ulimits:
  core: 0
```

Mount the development key read-only at `/run/secrets/piisser/hmac-key.b64` in the API service. Set `PIISSER_HMAC_KEY_FILE` to that path. Set the ML host to loopback and the API inference URL to `http://127.0.0.1:8091`.

Set explicit local image names `piisser-api:local` and `piisser-ml:local`.

- [ ] **Step 7: Run container contract and image builds**

Run:

```bash
uv run --project ml python tests/test_container_contract.py
docker compose build
docker image inspect piisser-api
docker image inspect piisser-ml
```

Expected: the contract passes and both images build for the local architecture.

---

### Task 3: Build the Kubernetes and OpenShift Helm chart

**Files:**
- Create: `tests/test_helm_contract.py`
- Create: `deploy/helm/piisser/Chart.yaml`
- Create: `deploy/helm/piisser/values.yaml`
- Create: `deploy/helm/piisser/values.schema.json`
- Create: `deploy/helm/piisser/files/patterns.json`
- Create: `deploy/helm/piisser/templates/_helpers.tpl`
- Create: `deploy/helm/piisser/templates/configmap.yaml`
- Create: `deploy/helm/piisser/templates/deployment.yaml`
- Create: `deploy/helm/piisser/templates/ingress.yaml`
- Create: `deploy/helm/piisser/templates/networkpolicy.yaml`
- Create: `deploy/helm/piisser/templates/route.yaml`
- Create: `deploy/helm/piisser/templates/service.yaml`
- Create: `deploy/helm/piisser/templates/serviceaccount.yaml`

**Interfaces:**
- Consumes: image commands, runtime environment variables, default patterns, and health paths.
- Produces: a chart that runs under restricted Kubernetes and OpenShift security policies.

- [ ] **Step 1: Write a failing chart contract test**

Install the current Helm release first:

```bash
brew install helm
```

The test runs:

```bash
helm template test deploy/helm/piisser \
  --set hmac.existingSecret=piisser-hmac \
  --set ingress.enabled=true \
  --set route.enabled=true
```

Parse the YAML with `yaml.safe_load_all`. Add PyYAML as an ML development dependency with `uv add --project ml --dev pyyaml`.

Assert:

- one Deployment has exactly `api` and `ml` containers;
- only the API container declares port 8080;
- the ML container declares no public port;
- all container security contexts set `runAsNonRoot`, `readOnlyRootFilesystem`, `allowPrivilegeEscalation: false`, and drop `ALL`;
- no container sets `runAsUser`;
- pod seccomp is `RuntimeDefault`;
- there are no writable volumes;
- the HMAC key and pattern mounts are read-only;
- probes use the designed paths and ports;
- the Service targets only 8080;
- the NetworkPolicy permits ingress only to 8080;
- Ingress and Route target the Service;
- no rendered Secret contains key material.

- [ ] **Step 2: Run the chart test and verify failure**

Run: `uv run --project ml python tests/test_helm_contract.py`

Expected: FAIL because the chart does not exist.

- [ ] **Step 3: Create chart metadata and strict values schema**

Use chart API v2 and application version `0.1.0`. Values cover image repositories and tags, pull policy, replicas, resource requests and limits, API settings, existing HMAC Secret name and key, ingress, Route, and NetworkPolicy.

The schema requires non-empty image repositories and requires `hmac.existingSecret` during install. It constrains ports, positive limits, confidence 0 through 1, and CIDR arrays.

- [ ] **Step 4: Add default regex configuration**

Copy `api/internal/patterns/default.json` byte-for-byte to `deploy/helm/piisser/files/patterns.json`. Extend the chart contract test to fail when the two files differ.

- [ ] **Step 5: Implement the Deployment**

The pod template must include:

```yaml
securityContext:
  seccompProfile:
    type: RuntimeDefault
```

Each container must include:

```yaml
securityContext:
  runAsNonRoot: true
  readOnlyRootFilesystem: true
  allowPrivilegeEscalation: false
  capabilities:
    drop:
      - ALL
```

Do not set `runAsUser`, so OpenShift may assign an arbitrary non-root UID. Mount ConfigMap patterns at `/etc/piisser/patterns.json` and the existing Secret key at `/run/secrets/piisser/hmac-key.b64`, both read-only. Set the API pattern and HMAC paths. Set loopback inference URLs.

Use startup, liveness, and readiness probes. The API readiness path is `/health/ready`; ML readiness is `/health/ready`; liveness uses `/health/live`. Resource requests and limits come from values.

- [ ] **Step 6: Implement service and network resources**

Create one ClusterIP Service on port 8080. The NetworkPolicy selects the PiiSSER pod and allows ingress only to TCP 8080. Do not create a Service, Ingress, or Route for 8091.

Ingress and OpenShift Route are independently optional. Route TLS defaults to edge termination with redirected insecure traffic.

- [ ] **Step 7: Run chart checks**

Run:

```bash
helm lint deploy/helm/piisser --set hmac.existingSecret=piisser-hmac
uv run --project ml python tests/test_helm_contract.py
helm template test deploy/helm/piisser \
  --set hmac.existingSecret=piisser-hmac >/dev/null
```

Expected: lint, contract, and render pass.

---

### Task 4: Verify the complete system and data-handling boundary

**Files:**
- Create: `tests/e2e.sh`
- Modify: `tests/test_container_contract.py`
- Modify: `tests/test_helm_contract.py`

**Interfaces:**
- Consumes: both images, the checked-in model, and the public API.
- Produces: a reproducible end-to-end and security smoke test.

- [ ] **Step 1: Write the failing end-to-end script**

The script must:

1. set `set -euo pipefail`;
2. create a unique Compose project name;
3. install a trap that runs `docker compose down --volumes --remove-orphans`;
4. build and start both services;
5. poll `/health/ready` for at most 90 seconds;
6. submit one multipart ASCII request containing examples of all seven subtypes;
7. validate response shape, ordering, offsets, byte count, 64-character lowercase hashes, and subtype coverage;
8. assert the response contains none of the matched values;
9. submit empty, oversized, non-ASCII, and malformed requests and verify their status codes;
10. inspect both service logs and fail if the unique private marker, matched values, or keyed hashes appear;
11. inspect both running containers and require read-only root filesystems, dropped capabilities, no privileged mode, and a nonzero user;
12. verify the ML port is unreachable through the host.

Use a deterministic synthetic person and address that occur only in the test split so the release model can detect them without returning their values.

- [ ] **Step 2: Run the script and verify failure**

Run: `bash tests/e2e.sh`

Expected: FAIL until all Compose wiring and full-stack behavior are correct.

- [ ] **Step 3: Complete the script without persisting request content**

Build the multipart request through standard input:

```bash
response="$(
  printf '%s' "$request_text" |
    curl --silent --show-error --fail-with-body \
      --form 'input=<-' \
      http://127.0.0.1:8080/api/v1/find/ascii
)"
```

Do not write `request_text` or `response` to a file. Pass the response to a short Python validator through standard input. Clear shell variables after assertions.

For the oversized case, stream bytes from `dd` directly into curl. For non-ASCII, generate bytes with `printf` and pipe them directly.

- [ ] **Step 4: Run end-to-end verification**

Run:

```bash
bash tests/e2e.sh
docker compose ps --all
```

Expected: the script passes and its trap leaves no running project containers.

---

### Task 5: Add CI and operator documentation

**Files:**
- Create: `.github/workflows/ci.yml`
- Modify: `README.md`
- Modify: `docs/HLD.md`

**Interfaces:**
- Consumes: every Make target and deployment artifact.
- Produces: repeatable CI and a documented cold-start path.

- [ ] **Step 1: Write CI validation checks**

Before creating the workflow, run:

```bash
test -f .github/workflows/ci.yml
rg "make verify" .github/workflows/ci.yml
```

Expected: both checks fail.

- [ ] **Step 2: Implement CI**

Create jobs for:

- Go format, vet, and race tests on Go 1.26.5;
- Python format, Ruff, and pytest on Python 3.13 with the frozen uv lock;
- model artifact validation and synthetic metric gate;
- Docker image build and end-to-end test;
- Helm lint and contract test.

Use concurrency cancellation for superseded branch runs. Give the workflow read-only repository permissions. Do not print secrets, request fixtures, model inputs, or API responses.

- [ ] **Step 3: Document local and cluster operation**

README sections must cover:

- system purpose and non-persistence boundary;
- the physical-memory erasure limitation from the approved design;
- prerequisites and exact setup commands;
- model training and metric interpretation;
- Docker Compose start, request, and stop commands;
- HMAC key generation with `openssl rand -base64 32`;
- API endpoint, multipart field, limits, offsets, and errors;
- Kubernetes and OpenShift installation with an existing Secret;
- configuration names and defaults;
- tests and `make verify`;
- explicit warning that the development key is public;
- synthetic model limitations and the model card path.

Update `docs/HLD.md` to correct spelling and JSON syntax errors and link to the approved design. Do not duplicate detailed requirements that can drift.

- [ ] **Step 4: Run the complete verification**

Run:

```bash
make verify
git diff --check
git status --short
```

Expected: every check passes. The final status lists only intentional source, artifact, documentation, and lock-file changes.

## Plan verification

Before treating this plan as executed:

- Docker Compose exposes only API port 8080.
- ML binds only to loopback.
- Both containers run read-only, non-root, and without capabilities.
- Helm creates no HMAC key and exposes no ML Service.
- A clean stack detects all seven subtypes without returning values.
- Known request markers occur in neither service logs.
- The full build uses the checked-in model and performs no runtime model download.
- `make verify` passes from a clean checkout with documented prerequisites.
