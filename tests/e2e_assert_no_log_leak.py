#!/usr/bin/env python3
"""Fail if sensitive values or digests appear in container logs."""

from __future__ import annotations

import json
import sys


def main() -> None:
    mode = sys.argv[1]
    logs = sys.stdin.read()
    if mode == "values":
        for value in sys.argv[2:]:
            if value and value in logs:
                raise SystemExit(f"log leakage of matched/private value: {value!r}")
        return
    if mode == "digests":
        payload = json.loads(sys.argv[2])
        digests = [payload["input_hash"]]
        digests.extend(entity["entity_hash"] for entity in payload["detected_entities"])
        for digest in digests:
            if digest in logs:
                raise SystemExit("keyed hash leaked into logs")
        return
    raise SystemExit(f"unknown mode {mode!r}")


if __name__ == "__main__":
    main()
