#!/usr/bin/env python3
import json
import re
import sys
from pathlib import Path

if len(sys.argv) != 2:
    raise SystemExit("usage: classify-first-failure.py <kit.log>")

path = Path(sys.argv[1])
if not path.exists():
    raise SystemExit(f"log does not exist: {path}")

text = path.read_text(errors="replace")
lower = text.lower()

def count(pattern, flags=re.M):
    return len(re.findall(pattern, lower, flags))

def present(pattern, flags=re.M):
    return re.search(pattern, lower, flags) is not None

def last_marker(prefix):
    matches = re.findall(rf"^{re.escape(prefix)}=(.+)$", text, re.M)
    if not matches:
        return None
    try:
        return json.loads(matches[-1])
    except Exception:
        return {"parse_error": matches[-1]}

markers = {
    "pxr_core": last_marker("PXR_CORE_PROBE"),
    "pxr_viewport": last_marker("PXR_VIEWPORT_PROBE"),
    "physx": last_marker("LOWLEVEL_PHYSX_PROBE"),
    "sensory": last_marker("SENSORY_PROBE_JSON"),
    "base": last_marker("BASE_COMPAT_PROBE"),
    "native_sensor": last_marker("NATIVE_SENSOR_BINDING_PROBE"),
    "cpu_provider": last_marker("CPU_PRIMDATA_PROVIDER_PROBE"),
    "cpu_provider_raycast": last_marker("CPU_PROVIDER_RAYCAST_PROBE"),
    "provider_physx": last_marker("CPU_PROVIDER_PHYSX_COEXIST_PROBE"),
}

profile_match = re.findall(r"^PROFILE=(.+)$", text, re.M)
profile = profile_match[-1].strip() if profile_match else None
runner_exit_matches = re.findall(r"^RUNNER_EXIT_CODE=(-?\d+)$", text, re.M)
runner_exit_code = int(runner_exit_matches[-1]) if runner_exit_matches else None

EXPECTED_MARKER_BY_PROFILE = {
    "storm-core": "pxr_core",
    "storm-window": "pxr_viewport",
    "physx-minimal": "physx",
    "isaac-base-compat": "base",
    "isaac-base-direct-pxr": "base",
    "sensory-base": "sensory",
    "native-sensor-binding": "native_sensor",
    "cpu-provider-import": "cpu_provider",
    "cpu-provider-raycast": "cpu_provider_raycast",
    "cpu-provider-physx-coexist": "provider_physx",
}

milestones = {
    "graphics_api_vulkan": present(r"graphics api:\s*vulkan"),
    "rx7800xt_seen": present(r"amd radeon rx 7800 xt") and present(r"\b747e\b"),
    "gpu_foundation_started": present(r"\[ext:\s*omni\.gpu_foundation-[^\]]+\]\s+startup"),
    "pxr_hydra_started": present(r"\[ext:\s*omni\.hydra\.pxr-[^\]]+\]\s+startup"),
    "pxr_viewport_started": present(r"\[ext:\s*omni\.kit\.viewport\.pxr-[^\]]+\]\s+startup"),
    "app_ready": present(r"\bapp ready\b") or any(
        isinstance(m, dict) and m.get("app_ready")
        for m in markers.values() if m is not None
    ),
}

residuals = {
    "multitick_not_implemented": count(
        r"multitickrate(?:reset|update|render)\(\).*not implemented"
    ),
    "cuda_driver_errors": count(
        r"cuda error 35|libcuda\.so\.1.*(?:not found|no such file)|failed to query cuda device count"
    ),
    "rtx_native_load_failures": count(
        r"omni\.hydra\.rtx.*(?:failed|could not load)|librtx\.[^\s]+.*(?:not found|no such file)"
    ),
    "missing_libxml2_so_2": count(r"libxml2\.so\.2: cannot open shared object file"),
    "experimental_primdata_cuda_block": count(
        r"libisaacsim\.core\.experimental\.primdata\.plugin\.so[^\n]*libcuda\.so\.1"
    ),
    "experimental_physics_prims_block": count(
        r"isaacsim\.sensors\.experimental\.physics[^\n]*"
        r"cannot import name 'xformprim'[^\n]*isaacsim\.core\.experimental\.prims"
    ),
}

core = markers["pxr_core"]
viewport = markers["pxr_viewport"]
physx = markers["physx"]
sensory = markers["sensory"]
base = markers["base"]

expected_marker = EXPECTED_MARKER_BY_PROFILE.get(profile)
runner_ok = runner_exit_code in (None, 0)


def pass_or_runner_block(pass_classification, pass_action):
    if runner_ok:
        return pass_classification, pass_action
    return (
        "BLOCK_RUNNER_NONZERO_AFTER_PASS_MARKER",
        f"probe marker satisfied the pass contract, but Kit/timeout exited with code {runner_exit_code}",
    )


if expected_marker and markers.get(expected_marker) is None:
    classification = "BLOCK_PROBE_MARKER_MISSING"
    next_action = (
        f"profile {profile!r} exited without required {expected_marker!r} marker; "
        f"runner_exit_code={runner_exit_code}; inspect startup/import failure or watchdog timeout"
    )
elif profile and profile.startswith("precache-"):
    if runner_ok:
        classification = "PASS_PRECACHE"
        next_action = "dependency solve/download completed; advance to the corresponding runtime gate"
    else:
        classification = "BLOCK_PRECACHE"
        next_action = f"precache exited with code {runner_exit_code}; inspect solver/download errors"
elif markers.get("provider_physx") is not None:
    provider_physx = markers["provider_physx"]
    if isinstance(provider_physx, dict) and provider_physx.get("coexist_ready"):
        classification, next_action = pass_or_runner_block(
            "PASS_CPU_PROVIDER_PHYSX_COEXIST",
            "provider and CPU PhysX scene-query are green; isolate the stock sensor backend above this boundary",
        )
    else:
        classification = "BLOCK_CPU_PROVIDER_PHYSX_COEXIST"
        next_action = "inspect provider acquisition and direct CPU PhysX raycast independently of the stock sensor backend"
elif markers["cpu_provider_raycast"] is not None:
    raycast = markers["cpu_provider_raycast"]
    if (
        isinstance(raycast, dict)
        and raycast.get("official_raycast_ready")
        and raycast.get("reading_valid")
        and raycast.get("depth_about_4m")
    ):
        classification, next_action = pass_or_runner_block(
            "PASS_CPU_PROVIDER_OFFICIAL_RAYCAST",
            "extend CPU provider toward live rigid-body velocity, then IMU; keep contact/articulation separate",
        )
    else:
        classification = "BLOCK_CPU_PROVIDER_OFFICIAL_RAYCAST"
        next_action = "inspect provider, sensor backend CUDA load, scene setup, and measured depth fields"
elif markers["cpu_provider"] is not None:
    cpu_provider = markers["cpu_provider"]
    if (
        isinstance(cpu_provider, dict)
        and cpu_provider.get("provider_import_ready")
        and cpu_provider.get("reader_acquired")
        and cpu_provider.get("xform_prim_symbol")
    ):
        classification, next_action = pass_or_runner_block(
            "PASS_CPU_PRIMDATA_PROVIDER_IMPORT",
            "exercise static official Raycast sensor first; articulation/contact/velocity remain unsupported",
        )
    else:
        classification = "BLOCK_CPU_PRIMDATA_PROVIDER_IMPORT"
        next_action = "inspect provider plugin load, provider setting, and experimental.prims startup"
elif markers["native_sensor"] is not None:
    native_sensor = markers["native_sensor"]
    if (
        isinstance(native_sensor, dict)
        and native_sensor.get("direct_native_sensor_ready")
        and native_sensor.get("all_interfaces_acquired")
    ):
        classification, next_action = pass_or_runner_block(
            "PASS_NATIVE_SENSOR_INTERFACE_LOAD",
            "interface load is green; functional readings still require a working IPrimDataReader provider",
        )
    else:
        classification = "BLOCK_NATIVE_SENSOR_INTERFACE_LOAD"
        next_action = "inspect backend DT_NEEDED and interface-load probe; this gate does not prove sensor readings"
elif core is not None:
    marker_pass = (
        isinstance(core, dict)
        and core.get("app_ready")
        and core.get("renderer_is_pxr")
        and core.get("storm_selected")
        and core.get("multitick_off")
        and not core.get("extension_enumeration_error")
        and not core.get("unexpected_nvidia_extensions")
        and core.get("storm_plug_discovered")
        and core.get("storm_plug_loaded")
    )
    if marker_pass:
        classification, next_action = pass_or_runner_block(
            "PASS_PXR_CORE_CLEAN",
            "advance to the Storm viewport/capture gate",
        )
    else:
        classification = "BLOCK_PXR_CORE_PROBE"
        next_action = "inspect PXR_CORE_PROBE fields; do not advance to viewport"
elif viewport is not None:
    marker_pass = (
        isinstance(viewport, dict)
        and viewport.get("app_ready")
        and viewport.get("renderer_is_pxr")
        and viewport.get("storm_selected")
        and viewport.get("multitick_off")
        and viewport.get("scene_authored")
        and viewport.get("frame_cube_ok")
        and viewport.get("capture_png_valid")
        and viewport.get("capture_non_uniform")
        and viewport.get("capture_has_authored_red")
        and viewport.get("capture_bytes", 0) > 64
    )
    if marker_pass:
        classification, next_action = pass_or_runner_block(
            "PASS_PXR_VIEWPORT_CAPTURE",
            "advance to low-level PhysX and sensory gates",
        )
    else:
        classification = "BLOCK_PXR_VIEWPORT_CAPTURE"
        next_action = "inspect PXR_VIEWPORT_PROBE fields and capture error"
elif physx is not None:
    marker_pass = (
        isinstance(physx, dict)
        and physx.get("app_ready")
        and physx.get("attached_stage")
        and physx.get("scene_query")
        and physx.get("raycast_hit")
        and physx.get("expected_distance_about_4m")
    )
    if marker_pass:
        classification, next_action = pass_or_runner_block(
            "PASS_LOWLEVEL_PHYSX_RAYCAST",
            "advance to higher-level sensory wrappers",
        )
    else:
        classification = "BLOCK_LOWLEVEL_PHYSX_RAYCAST"
        next_action = "inspect LOWLEVEL_PHYSX_PROBE; keep separate from CUDA sensor wrappers"
elif sensory is not None:
    fallback_ready = isinstance(sensory, dict) and sensory.get("fallback_ready")
    highlevel_ready = fallback_ready and sensory.get("highlevel_physics_ready")
    if highlevel_ready:
        classification, next_action = pass_or_runner_block(
            "PASS_SENSORY_HIGHLEVEL_AND_FALLBACK",
            "build the unified Sensory Rig using the verified high-level and fallback paths",
        )
    elif fallback_ready:
        classification, next_action = pass_or_runner_block(
            "PASS_SENSORY_FALLBACK_ONLY",
            "use low-level PhysX/PXR fallbacks; isolate high-level sensor CUDA dependency",
        )
    else:
        classification = "BLOCK_SENSORY_FALLBACK"
        next_action = "inspect SENSORY_PROBE_JSON; low-level fallback prerequisites are missing"
elif base is not None:
    marker_pass = (
        isinstance(base, dict)
        and base.get("app_ready")
        and base.get("renderer_is_pxr")
        and base.get("storm_selected")
        and base.get("multitick_off")
        and not base.get("extension_enumeration_error")
    )
    if marker_pass:
        if residuals["cuda_driver_errors"] or residuals["missing_libxml2_so_2"]:
            classification, next_action = pass_or_runner_block(
                "PASS_BASE_PXR_WITH_RESIDUALS",
                "keep PXR path; isolate host-ABI and NVIDIA-only extension residuals",
            )
        else:
            classification, next_action = pass_or_runner_block(
                "PASS_BASE_PXR_CLEAN",
                "advance to sensory and CPU PhysX task validation",
            )
    else:
        classification = "BLOCK_BASE_PXR_PROBE"
        next_action = "inspect BASE_COMPAT_PROBE and startup errors"
elif profile and not runner_ok:
    classification = "BLOCK_RUNNER_NONZERO_NO_STRUCTURED_PASS"
    next_action = f"profile {profile!r} exited with code {runner_exit_code}; inspect its first startup error"
elif milestones["app_ready"]:
    if residuals["multitick_not_implemented"]:
        classification = "PASS_APP_READY_BLOCK_RENDER_LOOP_MULTITICK"
        next_action = "disable multi-tick for PXR/Storm and retest"
    elif residuals["missing_libxml2_so_2"]:
        classification = "PASS_APP_READY_HOST_ABI_RESIDUAL"
        next_action = "provide the compatible libxml2.so.2 ABI; keep PXR unchanged"
    elif residuals["cuda_driver_errors"] or residuals["experimental_primdata_cuda_block"]:
        classification = "PASS_APP_READY_NVIDIA_RESIDUALS"
        next_action = "use minimal PXR/Storm and isolate CUDA-hard-linked Isaac extensions"
    else:
        classification = "PASS_APP_READY_CLEAN"
        next_action = "advance to viewport capture / low-level PhysX"
elif present(r"vk_error_incompatible_driver|failed to create vulkan instance|vulkan.*no.*device"):
    classification = "BLOCK_VULKAN_LOADER"
    next_action = "fix Vulkan/ICD first"
elif present(r"gpu\.foundation.*no device|no device could be created|gpu\.foundation.*failed"):
    classification = "BLOCK_GPU_FOUNDATION"
    next_action = "fix gpu.foundation device initialization"
elif present(r"omni\.hydra\.pxr.*(?:error|failed)|hdstorm.*(?:error|failed)|pxr.*renderer.*failed"):
    classification = "BLOCK_PXR_STORM"
    next_action = "isolate PXR/Storm"
elif present(r"extension.*(?:not found|unresolved|dependency).*omni\.(?:hydra\.pxr|kit\.compatibility_mode|kit\.viewport\.pxr)"):
    classification = "BLOCK_EXTENSION_RESOLUTION"
    next_action = "resolve Kit extensions"
elif present(r"libcuda.*(?:not found|failed)|cuda.*driver.*(?:error|failed)"):
    classification = "BLOCK_CUDA_STARTUP"
    next_action = "inventory exact hard-linked CUDA plugin before any shim"
else:
    classification = "UNKNOWN"
    next_action = "inspect earliest ERROR/FATAL lines"

missing_shared_objects = {}
for lib in re.findall(
    r"([A-Za-z0-9_.+~-]+\.so(?:\.[0-9]+)*)"
    r": cannot open shared object file: No such file or directory",
    text,
):
    missing_shared_objects[lib] = missing_shared_objects.get(lib, 0) + 1

errors = []
for line in text.splitlines():
    if re.search(r"\b(error|fatal|assertion failed|failed to load)\b", line, re.I):
        errors.append(line)
        if len(errors) >= 16:
            break

print(json.dumps({
    "classification": classification,
    "profile": profile,
    "runner_exit_code": runner_exit_code,
    "next_action": next_action,
    "markers": markers,
    "milestones": milestones,
    "residuals": residuals,
    "missing_shared_objects": dict(sorted(missing_shared_objects.items())),
    "first_error_lines": errors[:16],
}, indent=2, ensure_ascii=False))
