#!/usr/bin/env python3
from pathlib import Path

# This script is intentionally idempotent: it is safe in hosted repair CI and
# again inside the self-hosted P4-P6 regression lane.
ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "extensions/isaac.radeon.primdata.cpu/src/cpuPrimDataProvider.cpp"

data = PATH.read_bytes()
original = data

# Repair at the byte level first. One historical corruption wrote the single
# Latin-1 byte 0xC6 into an otherwise UTF-8/ASCII C++ file, so decoding before
# this replacement would itself fail.
replacements = [
    (b"retur ok;", b"return ok;"),
    (b"cr[1]", b"cv[1]"),
    (b"c\xc6[2]", b"cv[2]"),
    ("cÆ[2]".encode("utf-8"), b"cv[2]"),
    (b"cV[", b"cv["),
    (b"dwh=", b"dw ="),
]

for old, new in replacements:
    data = data.replace(old, new)

# The provider source is intentionally ASCII-only. Strict decoding catches any
# other binary/encoding corruption before CMake sees it.
try:
    text = data.decode("utf-8", errors="strict")
except UnicodeDecodeError as exc:
    raise SystemExit(f"provider source still contains invalid UTF-8 after repair: {exc}")

try:
    text.encode("ascii", errors="strict")
except UnicodeEncodeError as exc:
    raise SystemExit(f"provider source contains unexpected non-ASCII text: {exc}")

for token in ("retur ok;", "cr[1]", "cÆ[2]", "cV[", "dwh="):
    if token in text:
        raise SystemExit(f"provider source still contains corrupt token: {token!r}")

required = (
    "return ok;",
    "pw[1] * cv[1]",
    "cv[2] * pw[2]",
    "double dx = -cv[0]",
    "double dy = -cv[0]",
    "double dz = -cv[0]",
)
for token in required:
    if token not in text:
        raise SystemExit(f"provider source is missing expected repaired token: {token!r}")
if "dw /= qn;" not in text and "dw = dw / qn;" not in text:
    raise SystemExit("provider source is missing quaternion normalization for dw")

if data != original:
    PATH.write_bytes(data)
    print("PROVIDER_V21_REPAIR=CHANGED")
else:
    print("PROVIDER_V21_REPAIR=ALREADY_CLEAN")
