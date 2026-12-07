#!/usr/bin/env python3
import json
import subprocess
import sys
from pathlib import Path

if len(sys.argv) != 2:
    raise SystemExit("usage: summarize-provider-pipeline.py <pipeline-dir>")

root = Path(sys.argv[1])
classifier = Path(__file__).with_name("classify-first-failure.py")

def read_text(name):
    p = root / name
    return p.read_text(errors="replace") if p.exists() else None

def load_json(name):
    p = root / name
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except Exception as exc:
        return {"parse_error": f"{type(exc).__name__}: {exc}"}

def classify(name):
    p = root / name
    if not p.exists():
        return None
    cp = subprocess.run(
        [sys.executable, str(classifier), str(p)],
        capture_output=True,
        text=True,
        timeout=10,
    )
    if cp.returncode:
        return {"classifier_exit": cp.returncode, "stderr": cp.stderr.strip()}
    try:
        return json.loads(cp.stdout)
    except Exception:
        return {"raw": cp.stdout.strip()}

summary = {
    "usd_dev_match": read_text("usd-dev-match.txt"),
    "provider_sdk": read_text("provider-sdk.txt"),
    "source_contract": read_text("raycast-source-contract.txt"),
    "provider_build_log_exists": (root / "provider-build.log").exists(),
    "provider_import": classify("provider-import.log"),
    "native_sensor_backend": load_json("native-sensor-backend.json"),
    "stock_sensor_resolution": load_json("stock-sensor-resolution.json"),
    "official_raycast": classify("official-raycast.log"),
    "provider_physx_fallback": classify("provider-physx-coexist.log"),
}

native = summary["native_sensor_backend"] or {}
ns = native.get("summary") or {}
summary["stock_sensor_backend_cuda_hardlinked"] = bool(
    ns.get("binding_cuda_hardlink_count", 0)
    or ns.get("backend_cuda_hardlink_count", 0)
)

resolution = summary["stock_sensor_resolution"] or {}
summary["stock_loader_only_cuda_nvidia_missing"] = bool(
    resolution.get("only_cuda_nvidia_missing")
)

ray_log = read_text("official-raycast.log") or ""
summary["official_raycast_mentions_libcuda"] = (
    "libcuda.so.1" in ray_log or "libcuda.so" in ray_log
)

ray = summary["official_raycast"] or {}
fallback = summary["provider_physx_fallback"] or {}
imp = summary["provider_import"] or {}

if ray.get("classification") == "PASS_CPU_PROVIDER_OFFICIAL_RAYCAST":
    state = "PASS_OFFICIAL_ONE_RAY"
elif fallback.get("classification") == "PASS_CPU_PROVIDER_PHYSX_COEXIST":
    if summary["official_raycast_mentions_libcuda"] or summary["stock_loader_only_cuda_nvidia_missing"]:
        state = "BLOCK_STOCK_SENSOR_CUDA_BUT_PROVIDER_PHYSX_GREEN"
    else:
        state = "BLOCK_STOCK_SENSOR_BUT_PROVIDER_PHYSX_GREEN"
elif ray and fallback:
    state = "BLOCK_RAYCAST_AND_PHYSX_FALLBACK"
elif ray:
    state = "BLOCK_RAYCAST"
elif imp and not str(imp.get("classification", "")).startswith("PASS_"):
    state = "BLOCK_PROVIDER_IMPORT"
else:
    state = "INCOMPLETE"

summary["pipeline_state"] = state
print(json.dumps(summary, indent=2, ensure_ascii=False))
