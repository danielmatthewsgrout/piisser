#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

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

printf '%s' "$response" | python3 -c '
import base64, hashlib, hmac, json, re, sys

request_text = sys.argv[1]
person, address, email, phone, ip, card, secret, profanity, marker = sys.argv[2:11]
matched = (person, address, email, phone, ip, card, secret, profanity)

payload = json.load(sys.stdin)
assert isinstance(payload, dict), "response must be an object"
assert set(payload) >= {
    "input_hash", "bytes_processed", "elapsed_time_ms", "detected_entities"
}, f"unexpected keys: {sorted(payload)}"
assert payload["bytes_processed"] == len(request_text.encode("ascii"))
assert isinstance(payload["elapsed_time_ms"], int) and payload["elapsed_time_ms"] >= 0

key = base64.b64decode(
    open("deploy/docker/dev-hmac-key.b64", "rb").read().strip()
)

def keyed(data: bytes) -> str:
    return hmac.new(key, data, hashlib.sha256).hexdigest()

assert re.fullmatch(r"[0-9a-f]{64}", payload["input_hash"]), payload["input_hash"]
assert payload["input_hash"] == keyed(request_text.encode("ascii"))

expected = [
    ("pii", "person", request_text.index(person), request_text.index(person) + len(person)),
    ("pii", "address", request_text.index(address), request_text.index(address) + len(address)),
    ("pii", "email", request_text.index(email), request_text.index(email) + len(email)),
    ("pii", "phone", request_text.index(phone), request_text.index(phone) + len(phone)),
    ("pii", "ip_address", request_text.index(ip), request_text.index(ip) + len(ip)),
    ("pii", "payment_card", request_text.index(card), request_text.index(card) + len(card)),
    ("secret", "api_secret", request_text.index(secret), request_text.index(secret) + len(secret)),
    ("profanity", "mild", request_text.index(profanity), request_text.index(profanity) + len(profanity)),
]
entities = payload["detected_entities"]
assert isinstance(entities, list) and len(entities) == 8, entities

sorted_check = sorted(
    entities,
    key=lambda e: (e["start"], e["end"], e["sub_type"]),
)
assert entities == sorted_check, "entities must be ordered by start, end, sub_type"

seen = set()
for ent, (typ, sub, start, end) in zip(entities, expected, strict=True):
    assert set(ent) == {"type", "sub_type", "start", "end", "entity_hash", "confidence"}, ent
    assert ent["type"] == typ, ent
    assert ent["sub_type"] == sub, (ent, expected)
    assert ent["start"] == start, (ent, start, end, request_text[ent["start"]:ent["end"]])
    assert ent["end"] == end, (ent, start, end, request_text[ent["start"]:ent["end"]])
    assert isinstance(ent["confidence"], (int, float)) and 0.0 <= float(ent["confidence"]) <= 1.0, ent
    assert request_text[start:end] == {
        "person": person,
        "address": address,
        "email": email,
        "phone": phone,
        "ip_address": ip,
        "payment_card": card,
        "api_secret": secret,
        "mild": profanity,
    }[sub]
    assert re.fullmatch(r"[0-9a-f]{64}", ent["entity_hash"]), ent["entity_hash"]
    assert ent["entity_hash"] == keyed(request_text[start:end].encode("ascii"))
    seen.add(sub)

assert seen == {
    "person", "address", "email", "phone", "ip_address", "payment_card", "api_secret", "mild"
}

raw = json.dumps(payload)
for value in matched:
    assert value not in raw, f"matched value leaked in response: {value!r}"
assert marker not in raw
' "$request_text" "$PERSON" "$ADDRESS" "$EMAIL" "$PHONE" "$IP" "$CARD" "$SECRET" "$PROFANITY" "$MARKER"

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
for value in "$PERSON" "$ADDRESS" "$EMAIL" "$PHONE" "$IP" "$CARD" "$SECRET" "$PROFANITY" "$MARKER"; do
  if grep -F -- "$value" <<<"$logs" >/dev/null; then
    echo "log leakage of matched/private value" >&2
    exit 1
  fi
done

while IFS= read -r digest; do
  if grep -F -- "$digest" <<<"$logs" >/dev/null; then
    echo "keyed hash leaked into logs" >&2
    exit 1
  fi
done < <(python3 -c 'import json,sys
payload = json.loads(sys.argv[1])
print(payload["input_hash"])
for entity in payload["detected_entities"]:
    print(entity["entity_hash"])' "$response")

inspect_hardening() {
  local cid="$1"
  local name="$2"
  python3 -c '
import json, subprocess, sys
cid, name = sys.argv[1], sys.argv[2]
data = json.loads(subprocess.check_output(["docker", "inspect", cid], text=True))[0]
host = data["HostConfig"]
cfg = data["Config"]
assert host.get("ReadonlyRootfs") is True, f"{name} rootfs must be read-only"
assert host.get("Privileged") in (False, None), f"{name} must not be privileged"
cap_drop = {str(c).upper() for c in (host.get("CapDrop") or [])}
assert "ALL" in cap_drop, f"{name} must drop ALL capabilities"
user = str(cfg.get("User") or "")
assert user and user not in {"0", "0:0", "root"}, f"{name} must run as nonzero user, got {user!r}"
' "$cid" "$name"
}
inspect_hardening "$api_cid" api
inspect_hardening "$ml_cid" ml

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
