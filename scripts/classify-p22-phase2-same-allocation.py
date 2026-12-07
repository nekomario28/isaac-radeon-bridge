#!/usr/bin/env python3
import json
import re
import sys
from pathlib import Path


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: classify-p22-phase2-same-allocation.py <log>")
    text = Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace")
    matches = re.findall(r"^P22_PHASE2_PARITY=(\{.*\})$", text, flags=re.MULTILINE)
    rc_matches = re.findall(r"^RUNNER_EXIT_CODE=(\d+)$", text, flags=re.MULTILINE)
    payload = json.loads(matches[-1]) if matches else {}
    runner_rc = int(rc_matches[-1]) if rc_matches else None

    required = (
        "app_ready", "stage_created", "caps_ok", "three_loans", "fourth_blocked",
        "out_of_order_2_0_1", "same_allocation_dual_export", "point_exact", "meta_exact",
        "dma_summary_parity", "reuse_before_collect_blocked",
        "producer_payload_readback_zero", "allocation_stable", "device_wait_idle_zero",
        "final_retirement_empty", "p22_phase2_ready",
    )
    missing = [name for name in required if not payload.get(name)]
    passed = bool(matches and runner_rc == 0 and not missing and
                  "PASS_P22_PHASE2_SAME_ALLOCATION_PARITY" in text)
    out = {
        "classification": (
            "PASS_P22_PHASE2_SAME_ALLOCATION_PARITY" if passed
            else "FAIL_P22_PHASE2_SAME_ALLOCATION_PARITY"
        ),
        "decision": (
            "GO_REAL_ROSIDL_BUFFER_BACKEND" if passed
            else "HOLD_P22_PHASE2_FIX_FIRST_FAILURE"
        ),
        "runner_exit_code": runner_rc,
        "missing_or_false": missing,
        "payload": payload,
    }
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
