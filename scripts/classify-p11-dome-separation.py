#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PREFIX = "P11_DOME_SEPARATION="


def load_record(path: str) -> dict:
    text = sys.stdin.read() if path == "-" else Path(path).read_text(
        encoding="utf-8", errors="replace"
    )
    records = [
        json.loads(line[len(PREFIX):])
        for line in text.splitlines()
        if line.startswith(PREFIX)
    ]
    if len(records) != 1:
        return {"_classifier_error": f"expected exactly one receipt, observed {len(records)}"}
    return records[0]


def classify(record: dict) -> dict:
    scope_ok = record.get("claim_scope") == "P11_DOME_SEPARATED_LDR_CONTROL"
    measurements_complete = bool(
        record.get("evidence_complete")
        and record.get("app_ready")
        and record.get("renderer_is_pxr")
        and record.get("storm_selected")
        and record.get("file_backed_dome_control")
        and record.get("camera_selected")
        and record.get("illumination_measurement_complete")
        and record.get("camera_background_measurement_complete")
    )
    no_hdr_overclaim = (
        record.get("hdr_dynamic_range_proven") is False
        and record.get("real_hdri_asset_proven") is False
    )
    no_error = "capture_error" not in record and "scene_error" not in record and "_classifier_error" not in record
    passed = scope_ok and measurements_complete and no_hdr_overclaim and no_error
    illumination = bool(record.get("dome_illumination_observed"))
    background = bool(record.get("dome_camera_background_observed"))
    return {
        "mode": "P11_DOME_SEPARATED_LDR_CONTROL",
        "measurement_evidence_complete": measurements_complete,
        "illumination_result": "OBSERVED" if illumination else "NOT_OBSERVED",
        "camera_background_result": "OBSERVED" if background else "NOT_OBSERVED",
        "illumination_and_background_are_independent": True,
        "hdr_dynamic_range_proven": False,
        "real_hdri_asset_proven": False,
        "scope_ok": scope_ok,
        "no_hdr_overclaim": no_hdr_overclaim,
        "error": record.get("capture_error") or record.get("scene_error") or record.get("_classifier_error"),
        "classification": (
            "PASS_P11_DOME_SEPARATION_EVIDENCE"
            if passed else "FAIL_P11_DOME_SEPARATION_EVIDENCE"
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Classify P11 DomeLight separation evidence. Renderer behavior may be "
            "OBSERVED or NOT_OBSERVED; a PASS means both measurements completed "
            "without promoting the LDR control to an HDRI claim."
        )
    )
    parser.add_argument("log")
    args = parser.parse_args()
    out = classify(load_record(args.log))
    print(json.dumps(out, sort_keys=True))
    return 0 if out["classification"].startswith("PASS_") else 2


if __name__ == "__main__":
    raise SystemExit(main())
