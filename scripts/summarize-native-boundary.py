#!/usr/bin/env python3
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

if len(sys.argv) != 2:
    raise SystemExit("usage: summarize-native-boundary.py native-deps.json")

data = json.loads(Path(sys.argv[1]).read_text())
groups = defaultdict(Counter)

for row in data.get("plugins", []):
    path = row.get("path", "")
    parts = Path(path).parts
    if not parts:
        owner = "<unknown>"
    elif parts[0] in {"exts", "extscache"} and len(parts) > 1:
        owner = parts[1]
    elif parts[0] == "kit" and len(parts) > 2:
        owner = "/".join(parts[:3])
    else:
        owner = parts[0]
    for lib in row.get("needed", []):
        groups[owner][lib] += 1

ranked = []
for owner, counts in groups.items():
    cuda_score = sum(
        n for lib, n in counts.items()
        if lib.startswith((
            "libcuda.so", "libcudart.so", "libnvrtc.so", "libnvJitLink.so",
            "libcublas", "libcurand.so", "libnvidia-ml.so", "libnvoptix.so",
            "libnvcuvid.so",
        ))
    )
    ranked.append({
        "owner": owner,
        "cuda_score": cuda_score,
        "needed": dict(sorted(counts.items())),
    })

ranked.sort(key=lambda x: (-x["cuda_score"], x["owner"]))
print(json.dumps({
    "families": data.get("families", {}),
    "owners": ranked,
}, indent=2))
