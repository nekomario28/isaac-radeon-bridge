#!/usr/bin/env python3
import json
import math
import re
import sys
from pathlib import Path

EXPECTED_VENDOR = 0x1002
EXPECTED_DEVICE = 0x747E
EXPECTED_COUNTS = [10_000, 100_000, 1_000_000]
COMPUTE_QUEUE_BIT = 0x2

if len(sys.argv) != 2:
    raise SystemExit("usage: classify-p14-vulkan-ray.py LOG")

text = Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace")
marker = "P14_VULKAN_RAY="
payload = None
for line in text.splitlines():
    if marker in line:
        raw = line.split(marker, 1)[1].strip()
        try:
            payload = json.loads(raw)
        except Exception:
            pass

runner_rc = None
for match in re.finditer(r"^RUNNER_EXIT_CODE=(\d+)$", text, re.MULTILINE):
    runner_rc = int(match.group(1))

build_ok = bool(re.search(r"^P14_BUILD=PASS$", text, re.MULTILINE))
shaders_ok = bool(re.search(r"^P14_SHADERS=PASS$", text, re.MULTILINE))
rx_pin = bool(re.search(r"^MESA_VK_DEVICE_SELECT_EFFECTIVE=1002:747e!$", text, re.MULTILINE))

identity_ok = bool(
    isinstance(payload, dict)
    and payload.get("vendor_id") == EXPECTED_VENDOR
    and payload.get("device_id") == EXPECTED_DEVICE
    and "RX 7800 XT" in str(payload.get("device_name", ""))
)
queue_ok = bool(
    isinstance(payload, dict)
    and isinstance(payload.get("queue_flags"), int)
    and (payload["queue_flags"] & COMPUTE_QUEUE_BIT)
)
features_ok = bool(
    isinstance(payload, dict)
    and payload.get("buffer_device_address") is True
    and payload.get("acceleration_structure") is True
    and payload.get("ray_query") is True
    and payload.get("ray_tracing_pipeline") is True
)
as_ok = bool(
    isinstance(payload, dict)
    and payload.get("blas_address_nonzero") is True
    and payload.get("tlas_address_nonzero") is True
)

benchmarks = payload.get("benchmarks") if isinstance(payload, dict) else None
counts_ok = bool(
    isinstance(benchmarks, list)
    and [entry.get("ray_count") for entry in benchmarks if isinstance(entry, dict)] == EXPECTED_COUNTS
)

correctness_ok = bool(
    isinstance(payload, dict)
    and payload.get("total_mismatch_count") == 0
    and isinstance(benchmarks, list)
    and len(benchmarks) == len(EXPECTED_COUNTS)
    and all(
        isinstance(entry, dict)
        and entry.get("query_mismatch_count") == 0
        and entry.get("rt_mismatch_count") == 0
        and entry.get("query_hits") == entry.get("expected_hits")
        and entry.get("rt_hits") == entry.get("expected_hits")
        for entry in benchmarks
    )
)

def finite_positive(value):
    try:
        x = float(value)
        return math.isfinite(x) and x > 0.0
    except (TypeError, ValueError):
        return False

benchmark_ok = bool(
    isinstance(benchmarks, list)
    and len(benchmarks) == len(EXPECTED_COUNTS)
    and all(
        isinstance(entry, dict)
        and finite_positive(entry.get("query_ms"))
        and finite_positive(entry.get("query_rays_per_second"))
        and finite_positive(entry.get("rt_ms"))
        and finite_positive(entry.get("rt_rays_per_second"))
        for entry in benchmarks
    )
)

if not shaders_ok:
    classification = "BLOCK_P14_SHADERS"
elif not build_ok:
    classification = "BLOCK_P14_BUILD"
elif not isinstance(payload, dict):
    classification = "BLOCK_P14_NO_RAY_MARKER"
elif runner_rc is None:
    classification = "BLOCK_P14_NO_RUNNER_EXIT"
elif not rx_pin:
    classification = "BLOCK_P14_RX7800XT_NOT_PINNED"
elif not identity_ok:
    classification = "BLOCK_P14_DEVICE_IDENTITY"
elif not queue_ok:
    classification = "BLOCK_P14_QUEUE"
elif not features_ok:
    classification = "BLOCK_P14_REQUIRED_FEATURES"
elif not as_ok:
    classification = "BLOCK_P14_ACCELERATION_STRUCTURE"
elif not counts_ok:
    classification = "BLOCK_P14_BENCHMARK_COUNTS"
elif not correctness_ok:
    classification = "BLOCK_P14_RAY_CORRECTNESS"
elif not benchmark_ok:
    classification = "BLOCK_P14_BENCHMARK_INVALID"
elif runner_rc != 0:
    classification = "BLOCK_P14_RUNNER_EXIT"
else:
    classification = "PASS_P14_RX7800XT_VULKAN_RAY"

print(json.dumps({
    "classification": classification,
    "runner_exit_code": runner_rc,
    "build_ok": build_ok,
    "shaders_ok": shaders_ok,
    "rx7800xt_pinned": rx_pin,
    "identity_ok": identity_ok,
    "queue_ok": queue_ok,
    "features_ok": features_ok,
    "acceleration_structure_ok": as_ok,
    "counts_ok": counts_ok,
    "correctness_ok": correctness_ok,
    "benchmark_ok": benchmark_ok,
    "probe": payload,
}, indent=2, ensure_ascii=False))
