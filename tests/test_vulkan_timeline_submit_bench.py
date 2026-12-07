import importlib.util
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load_classifier():
    spec = importlib.util.spec_from_file_location(
        "classify_vulkan_timeline_submit_bench",
        ROOT / "scripts/classify-vulkan-timeline-submit-bench.py",
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_classifier_accepts_valid_oracle_pass_log():
    mod = _load_classifier()
    payload = {
        "device_name": "AMD Radeon RX 7800 XT (RADV NAVI32)",
        "all_oracle_pass": True,
        "modes": {
            "sync": {"mean_ms_per_batch": 2.4, "oracle_pass": True},
            "chained": {"mean_ms_per_batch": 0.4, "oracle_pass": True},
            "ring2": {"mean_ms_per_batch": 0.3, "oracle_pass": True},
        },
        "speedup_chained_vs_sync": 6.0,
        "speedup_ring2_vs_sync": 8.0,
        "speedup_ring2_vs_chained": 1.33,
    }
    rc, res = mod.classify_log_text("VULKAN_TIMELINE_SUBMIT_BENCH=" + json.dumps(payload) + "\n")
    assert rc == 0
    assert res["classification"] == "PASS_VULKAN_TIMELINE_SUBMIT_BENCH"
    assert res["speedup_ring2_vs_sync"] == 8.0


def test_classifier_rejects_oracle_failure():
    mod = _load_classifier()
    payload = {
        "device_name": "AMD Radeon RX 7800 XT (RADV NAVI32)",
        "all_oracle_pass": False,
        "modes": {
            "sync": {"mean_ms_per_batch": 2.4, "oracle_pass": True},
            "chained": {"mean_ms_per_batch": 0.4, "oracle_pass": False},
            "ring2": {"mean_ms_per_batch": 0.3, "oracle_pass": True},
        },
    }
    rc, res = mod.classify_log_text("VULKAN_TIMELINE_SUBMIT_BENCH=" + json.dumps(payload) + "\n")
    assert rc == 1
    assert res["classification"] == "FAIL_ORACLE_MISMATCH"
