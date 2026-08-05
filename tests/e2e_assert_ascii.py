#!/usr/bin/env python3
"""Assert /api/v1/find/ascii happy-path response for the compose e2e suite."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import re
import sys
from pathlib import Path


def main() -> None:
    request_text = sys.argv[1]
    person, address, email, phone, ip, card, secret, profanity, marker = sys.argv[2:11]
    matched = (person, address, email, phone, ip, card, secret, profanity)

    payload = json.load(sys.stdin)
    assert isinstance(payload, dict), "response must be an object"
    assert set(payload) >= {
        "input_hash",
        "bytes_processed",
        "elapsed_time_ms",
        "detected_entities",
    }, f"unexpected keys: {sorted(payload)}"
    assert payload["bytes_processed"] == len(request_text.encode("ascii"))
    assert isinstance(payload["elapsed_time_ms"], int) and payload["elapsed_time_ms"] >= 0

    root = Path(__file__).resolve().parents[1]
    key = base64.b64decode(
        (root / "deploy" / "docker" / "dev-hmac-key.b64").read_bytes().strip()
    )

    def keyed(data: bytes) -> str:
        return hmac.new(key, data, hashlib.sha256).hexdigest()

    assert re.fullmatch(r"[0-9a-f]{64}", payload["input_hash"]), payload["input_hash"]
    assert payload["input_hash"] == keyed(request_text.encode("ascii"))

    expected = [
        ("pii", "person", request_text.index(person), request_text.index(person) + len(person)),
        (
            "pii",
            "address",
            request_text.index(address),
            request_text.index(address) + len(address),
        ),
        ("pii", "email", request_text.index(email), request_text.index(email) + len(email)),
        ("pii", "phone", request_text.index(phone), request_text.index(phone) + len(phone)),
        ("pii", "ip_address", request_text.index(ip), request_text.index(ip) + len(ip)),
        (
            "pii",
            "payment_card",
            request_text.index(card),
            request_text.index(card) + len(card),
        ),
        (
            "secret",
            "api_secret",
            request_text.index(secret),
            request_text.index(secret) + len(secret),
        ),
        (
            "profanity",
            "mild",
            request_text.index(profanity),
            request_text.index(profanity) + len(profanity),
        ),
    ]
    entities = payload["detected_entities"]
    assert isinstance(entities, list) and len(entities) == 8, entities

    sorted_check = sorted(
        entities,
        key=lambda e: (e["start"], e["end"], e["sub_type"]),
    )
    assert entities == sorted_check, "entities must be ordered by start, end, sub_type"

    seen: set[str] = set()
    for ent, (typ, sub, start, end) in zip(entities, expected, strict=True):
        assert set(ent) == {
            "type",
            "sub_type",
            "start",
            "end",
            "entity_hash",
            "confidence",
        }, ent
        assert ent["type"] == typ, ent
        assert ent["sub_type"] == sub, (ent, expected)
        assert ent["start"] == start, (
            ent,
            start,
            end,
            request_text[ent["start"] : ent["end"]],
        )
        assert ent["end"] == end, (
            ent,
            start,
            end,
            request_text[ent["start"] : ent["end"]],
        )
        assert isinstance(ent["confidence"], (int, float)) and 0.0 <= float(
            ent["confidence"]
        ) <= 1.0, ent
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
        "person",
        "address",
        "email",
        "phone",
        "ip_address",
        "payment_card",
        "api_secret",
        "mild",
    }

    raw = json.dumps(payload)
    for value in matched:
        assert value not in raw, f"matched value leaked in response: {value!r}"
    assert marker not in raw


if __name__ == "__main__":
    main()
