#!/usr/bin/env python3
import json
import math
import re
import sys
from pathlib import Path

EXPECTED_VENDOR = 0x1002
EXPECTED_DEVICE = 0x747E
COMPUTE_QUEUE_BIT = 0x2

if len(sys.argv) != 2:
    raise SystemExit("usage: classify-p13-vulkan-compute.py LOG")

text = Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace")
marker = "P13_VULKAN_COMPUTE="
payload = None
for line in text.splitlines():
    if marker in line:
        raw = line.split(marker, 1)[1].strip()
        try:
            payload = json.loads(raw)
        except Exception:
            pass

runner_rc = None
m = re.search(r"^RUNNER_EXIT_CODE=(\d+)$", text, re.MULTILINE)
if m:
    runner_rc = int(m.group(1))
build_ok = bool(re.search(r"^P13_BUILD=PASS$", text, re.MULTILINE))
rx_pin = bool(re.search(r"^MESA_VK_DEVICE_SELECT_EFFECTIVE=1002:747e!$", text, re.MULTILINE))

def finite_positive(name):
    try:
        value = float(payload.get(name))
        return math.isfinite(value) and value > 0.0
    except (AttributeError, TypeError, ValueError):
        return False

api_ok = False
if isinstance(payload, dict):
    try:
        major, minor, *_ = [int(x) for x in str(payload.get("device_api", "")).split(".")]
        api_ok = (major, minor) >= (1, 2)
    except (TypeError, ValueError):
        pass

identity_ok = bool(
    isinstance(payload, dict)
    and payload.get("vendor_id") == EXPECTED_VENDOR
    and payload.get("device_id") == EXPECTED_DEVICE
    and "RX 7800 XT" in str(payload.get("device_name", ""))
)
compute_queue_ok = bool(
    isinstance(payload, dict)
    and isinstance(payload.get("queue_flags"), int)
    and (payload["queue_flags"] & COMPUTE_QUEUE_BIT)
)
correctness_ok = bool(isinstance(payload, dict) and payload.get("mismatch_count") == 0)
benchmark_ok = bool(
    isinstance(payload, dict)
    and finite_positive("elements_per_second")
    and finite_positive("effective_gbps")
    and finite_positive("submit_wait_dispatch_us")
    and finite_positive("roundtrip_us")
    and finite_positive("roundtrip_effective_gbps")
)
interop_fields = (
    "buffer_device_address",
    "timeline_semaphore",
    "external_memory_fd",
    "external_semaphore_fd",
)
missing_interop = [name for name in interop_fields if not (isinstance(payload, dict) and payload.get(name) is True)]
p14_rt_candidate = bool(
    isinstance(payload, dict)
    and payload.get("acceleration_structure") is True
    and payload.get("ray_query") is True
    and payload.get("ray_tracing_pipeline") is True
)

if not build_ok:
    classification = "BLOCK_P13_BUILD"
elif not isinstance(payload, dict):
    classification = "BLOCK_P13_NO_COMPUTE_MARKER"
elif runner_rc is None:
    classification = "BLOCK_P13_NO_RUNNER_EXIT"
elif not rx_pin:
    classification = "BLOCK_P13_RX7800XT_NOT_PINNED"
elif not identity_ok:
    classification = "BLOCK_P13_DEVICE_IDENTITY"
elif not api_ok:
    classification = "BLOCK_P13_VULKAN_API"
elif not compute_queue_ok:
    classification = "BLOCK_P13_COMPUTE_QUEUE"
elif payload.get("device_local_memory") is not True:
    classification = "BLOCK_P13_DEVICE_LOCAL_MEMORY"
elif not correctness_ok:
    classification = "BLOCK_P13_COMPUTE_CORRECTNESS"
elif not benchmark_ok:
    classification = "BLOCK_P13_BENCHMARK_INVALID"
elif missing_interop:
    classification = "BLOCK_P13_INTEROP_" + "_".join(name.upper() for name in missing_interop)
elif runner_rc != 0:
    classification = "BLOCK_P13_RUNNER_EXIT"
else:
    classification = "PASS_P13_RX7800XT_VULKAN_COMPUTE"

print(json.dumps({
    "classification": classification,
    "runner_exit_code": runner_rc,
    "build_ok": build_ok,
    "rx7800xt_pinned": rx_pin,
    "identity_ok": identity_ok,
    "api_ok": api_ok,
    "compute_queue_ok": compute_queue_ok,
    "correctness_ok": correctness_ok,
    "benchmark_ok": benchmark_ok,
    "missing_interop": missing_interop,
    "p14_rt_candidate": p14_rt_candidate,
    "probe": payload,
}, indent=2, ensure_ascii=False))
