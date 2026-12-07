#!/usr/bin/env python3
import json
import re
import sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[1])
apps = root / "apps"
rows = []
bad = []

# We deliberately allow only the conservative extension-name subset used by
# official Kit apps: dot-separated ASCII identifiers, with no '-' tag separator.
safe = re.compile(r"^[A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)+$")

for p in sorted(apps.glob("*.kit")):
    stem = p.name[:-4]  # remove .kit
    row = {
        "file": p.name,
        "extension_id": stem,
        "has_hyphen": "-" in stem,
        "safe": bool(safe.fullmatch(stem)) and "-" not in stem,
    }
    rows.append(row)
    if not row["safe"]:
        bad.append(row)

out = {"apps": rows, "invalid": bad, "pass": not bad}
print("KIT_APP_ID_LINT=" + json.dumps(out, ensure_ascii=False))
raise SystemExit(0 if not bad else 2)
