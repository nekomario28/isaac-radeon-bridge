#!/usr/bin/env python3
from __future__ import annotations

import json
import re
import sys
import tomllib
from pathlib import Path

if len(sys.argv) != 3:
    raise SystemExit("usage: audit-runtime-extension-versions.py <app.kit> <kit.log>")

app = Path(sys.argv[1]).expanduser().resolve()
log = Path(sys.argv[2]).expanduser().resolve()
if not app.is_file():
    raise SystemExit(f"Kit app not found: {app}")
if not log.is_file():
    raise SystemExit(f"Kit log not found: {log}")

cfg = tomllib.loads(app.read_text(encoding="utf-8"))
text = log.read_text(encoding="utf-8", errors="replace")

direct = {}
for name, spec in (cfg.get("dependencies") or {}).items():
    spec = spec if isinstance(spec, dict) else {}
    required = str(spec.get("version", "") or "")
    exact = required.startswith("=") or bool(spec.get("exact", False))
    expected = required[1:] if required.startswith("=") else required
    pattern = re.compile(rf"\[ext:\s*{re.escape(str(name))}-([^\]]+)\]\s+startup")
    observed = pattern.findall(text)
    observed_unique = list(dict.fromkeys(observed))
    direct[str(name)] = {
        "required": required,
        "exact": exact,
        "expected_version": expected or None,
        "observed_versions": observed_unique,
        "seen": bool(observed_unique),
        "matches_exact_lock": bool(
            exact and expected and observed_unique and all(v == expected for v in observed_unique)
        ) if exact else None,
    }

missing = sorted(name for name, row in direct.items() if not row["seen"])
mismatched = sorted(
    name for name, row in direct.items()
    if row["exact"] and row["seen"] and not row["matches_exact_lock"]
)
unlocked = sorted(name for name, row in direct.items() if not row["exact"])

print(json.dumps({
    "app": str(app),
    "log": str(log),
    "direct_dependencies": direct,
    "missing_startup_lines": missing,
    "exact_lock_mismatches": mismatched,
    "unlocked_direct_dependencies": unlocked,
    "direct_lock_verified": not missing and not mismatched and not unlocked,
}, indent=2, ensure_ascii=False))
