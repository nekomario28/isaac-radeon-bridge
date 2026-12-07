#!/usr/bin/env python3
import json
import re
import sys
from pathlib import Path

if len(sys.argv) != 2:
    raise SystemExit("usage: classify-p11-storm-viewport.py LOG")

text = Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace")
marker = "PXR_VIEWPORT_PROBE="
payload = None
for line in text.splitlines():
    if marker in line:
        raw = line.split(marker, 1)[1].strip()
        try:
            payload = json.loads(raw)
        except Exception:
            pass

runner_rc = None
m = re.search(r"RUNNER_EXIT_CODE=(\d+)", text)
if m:
    runner_rc = int(m.group(1))

rx7800xt_pinned = bool(
    re.search(r"^MESA_VK_DEVICE_SELECT_EFFECTIVE=1002:747e!$", text, re.MULTILINE)
)

if not isinstance(payload, dict):
    classification = "BLOCK_P11_NO_MARKER"
elif runner_rc is None:
    classification = "BLOCK_P11_NO_RUNNER_EXIT"
elif runner_rc != 0:
    classification = "BLOCK_P11_RUNNER_EXIT"
elif not rx7800xt_pinned:
    classification = "BLOCK_P11_RX7800XT_NOT_PINNED"
elif payload.get("app_ready") is not True:
    classification = "BLOCK_P11_APP_READY"
elif payload.get("renderer_is_pxr") is not True or payload.get("storm_selected") is not True:
    classification = "BLOCK_P11_STORM_SELECTION"
elif payload.get("multitick_off") is not True:
    classification = "BLOCK_P11_MULTITICK"
elif payload.get("viewport_active") is not True:
    classification = "BLOCK_P11_VIEWPORT"
elif payload.get("scene_authored") is not True or payload.get("frame_cube_ok") is not True:
    classification = "BLOCK_P11_SCENE"
elif payload.get("capture_png_valid") is not True:
    classification = "BLOCK_P11_CAPTURE"
elif payload.get("capture_matches_viewport_resolution") is not True:
    classification = "BLOCK_P11_CAPTURE_RESOLUTION"
elif payload.get("capture_non_uniform") is not True:
    classification = "BLOCK_P11_BLANK_CAPTURE"
elif payload.get("capture_has_authored_red") is not True:
    classification = "BLOCK_P11_AUTHORED_CONTENT"
elif int(payload.get("capture_bytes", 0)) <= 64:
    classification = "BLOCK_P11_CAPTURE_BYTES"
else:
    classification = "PASS_P11_RX7800XT_STORM_VIEWPORT"

print(json.dumps({
    "classification": classification,
    "runner_exit_code": runner_rc,
    "rx7800xt_pinned": rx7800xt_pinned,
    "probe": payload,
}, indent=2, ensure_ascii=False))
