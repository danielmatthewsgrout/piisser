#!/usr/bin/env bash
# Compose end-to-end suite (bash).
# Requires: docker compose, curl, python3 (or python)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if command -v python3 >/dev/null 2>&1; then
  PYTHON=(python3)
elif command -v python >/dev/null 2>&1; then
  PYTHON=(python)
else
  echo "python3 or python is required" >&2
  exit 1
fi

PROJECT="piisser-e2e-$$-$(date +%s)"
COMPOSE=(docker compose -p "$PROJECT")

cleanup() {
  "${COMPOSE[@]}" down --volumes --remove-orphans >/dev/null 2>&1 || true
}
trap cleanup EXIT

echo "e2e project=${PROJECT}"

"${COMPOSE[@]}" up -d --build

ready=0
for _ in $(seq 1 90); do
  code="$(curl --silent --output /dev/null --write-out '%{http_code}' http://127.0.0.1:8080/health/ready || true)"
  if [[ "$code" == "200" ]]; then
    ready=1
    break
  fi
  sleep 1
done
if [[ "$ready" -ne 1 ]]; then
  echo "ready probe failed within 90s" >&2
  "${COMPOSE[@]}" logs >&2 || true
  exit 1
fi

PERSON='Ada Lovelace'
ADDRESS='4 Northstar Lane'
EMAIL='ada@example.com'
PHONE='+1-415-555-2671'
IP='192.0.2.10'
CARD='4111 1111 1111 1111'
SECRET='AKIAIOSFODNN7EXAMPLE'
PROFANITY='d*amn'
MARKER='E2E_PRIVATE_MARKER_7c4e91ab'

request_text="Person gamma record: ${PERSON}. Address gamma record: ${ADDRESS}. gamma filed. Email ${EMAIL} phone ${PHONE} host ${IP} card ${CARD} key ${SECRET} note ${PROFANITY} marker ${MARKER}."

response="$(
  printf '%s' "$request_text" |
    curl --silent --show-error --fail-with-body \
      --form 'input=<-' \
      http://127.0.0.1:8080/api/v1/find/ascii
)"

printf '%s' "$response" | "${PYTHON[@]}" tests/e2e_assert_ascii.py \
  "$request_text" "$PERSON" "$ADDRESS" "$EMAIL" "$PHONE" "$IP" "$CARD" "$SECRET" "$PROFANITY" "$MARKER"

empty_code="$(
  printf '' |
    curl --silent --output /dev/null --write-out '%{http_code}' \
      --form 'input=<-' \
      http://127.0.0.1:8080/api/v1/find/ascii || true
)"
[[ "$empty_code" == "400" ]] || { echo "empty expected 400 got ${empty_code}" >&2; exit 1; }

oversized_code="$(
  dd if=/dev/zero bs=1048577 count=1 status=none |
    tr '\0' 'a' |
    curl --silent --output /dev/null --write-out '%{http_code}' \
      --form 'input=<-' \
      http://127.0.0.1:8080/api/v1/find/ascii || true
)"
[[ "$oversized_code" == "413" ]] || { echo "oversized expected 413 got ${oversized_code}" >&2; exit 1; }

non_ascii_code="$(
  printf 'caf\xc3\xa9' |
    curl --silent --output /dev/null --write-out '%{http_code}' \
      --form 'input=<-' \
      http://127.0.0.1:8080/api/v1/find/ascii || true
)"
[[ "$non_ascii_code" == "422" ]] || { echo "non-ascii expected 422 got ${non_ascii_code}" >&2; exit 1; }

malformed_code="$(
  curl --silent --output /dev/null --write-out '%{http_code}' \
    -H 'Content-Type: multipart/form-data; boundary=bad' \
    --data 'not-multipart' \
    http://127.0.0.1:8080/api/v1/find/ascii || true
)"
[[ "$malformed_code" == "400" ]] || { echo "malformed expected 400 got ${malformed_code}" >&2; exit 1; }

api_cid="$("${COMPOSE[@]}" ps -q api)"
ml_cid="$("${COMPOSE[@]}" ps -q ml)"
[[ -n "$api_cid" && -n "$ml_cid" ]] || { echo "missing container ids" >&2; exit 1; }

logs="$(docker logs "$api_cid" 2>&1; docker logs "$ml_cid" 2>&1)"
printf '%s' "$logs" | "${PYTHON[@]}" tests/e2e_assert_no_log_leak.py values \
  "$PERSON" "$ADDRESS" "$EMAIL" "$PHONE" "$IP" "$CARD" "$SECRET" "$PROFANITY" "$MARKER"
printf '%s' "$logs" | "${PYTHON[@]}" tests/e2e_assert_no_log_leak.py digests "$response"

"${PYTHON[@]}" tests/e2e_assert_hardening.py "$api_cid" api
"${PYTHON[@]}" tests/e2e_assert_hardening.py "$ml_cid" ml

if curl --silent --connect-timeout 1 --max-time 2 \
  --output /dev/null --write-out '' \
  http://127.0.0.1:8091/health/live 2>/dev/null; then
  echo "ML port 8091 is reachable on host" >&2
  exit 1
fi

request_text=''
response=''
PERSON=''; ADDRESS=''; EMAIL=''; PHONE=''; IP=''; CARD=''; SECRET=''; PROFANITY=''; MARKER=''
logs=''

echo "e2e passed"
