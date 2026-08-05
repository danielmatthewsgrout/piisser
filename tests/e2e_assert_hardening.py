#!/usr/bin/env python3
"""Assert container hardening flags for the compose e2e suite."""

from __future__ import annotations

import json
import subprocess
import sys


def main() -> None:
    cid, name = sys.argv[1], sys.argv[2]
    data = json.loads(subprocess.check_output(["docker", "inspect", cid], text=True))[0]
    host = data["HostConfig"]
    cfg = data["Config"]
    assert host.get("ReadonlyRootfs") is True, f"{name} rootfs must be read-only"
    assert host.get("Privileged") in (False, None), f"{name} must not be privileged"
    cap_drop = {str(c).upper() for c in (host.get("CapDrop") or [])}
    assert "ALL" in cap_drop, f"{name} must drop ALL capabilities"
    user = str(cfg.get("User") or "")
    assert user and user not in {"0", "0:0", "root"}, (
        f"{name} must run as nonzero user, got {user!r}"
    )


if __name__ == "__main__":
    main()
