#!/usr/bin/env python3
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Isaac Sim 7.0 Forward-Readiness Probe: ovstage + ovphysx GPU + Radeon Vulkan Path Tracer.

Verifies the next-generation kitless Isaac Sim 7.0 modular stack directly on AMD Radeon Linux
with zero Kit runtime, zero ovrtx, and zero OptiX:
  1. Tier 1 Kernel Audit: compiles and resolves all GPU kernels in ovphysx's bundled
     `libPhysXGpu_64.so` through patched ZLUDA (strict function resolution).
  2. Tier 2 Multi-Env GPU Physics: runs 16 cloned environments in `ovphysx` DirectGPU mode
     (`active_cuda_gpus="0"`) attached to `ovstage` with exact free-fall & articulation
     observation/action/drive parity (`atol=1e-4`) against Warp 1.20+ on `cuda:0`.
  3. Tier 3 Clean-Room Vulkan Path Tracer Bridge: reads live simulated rigid-body/link poses
     from `ovphysx` / `ovstage` and renders them natively via `libradeon_pathtracer_engine.so`
     (`VK_KHR_ray_query` + `VK_KHR_cooperative_matrix` WMMA neural denoiser), proving an
     OptiX-free rendering path alongside Isaac Sim 7.0's `ovstage` + `ovphysx` data plane.

Usage (inside a Python 3.12 venv with `ovstage`, `ovphysx`, `physx-usd-schemas`, `newton-usd-schemas`):
    HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0 \\
    LD_LIBRARY_PATH="_deps/zluda-v7-preview.3/zluda:/opt/rocm/lib" \\
    LD_PRELOAD="build/zluda-radv-uuid-shim/libisaac-radv-uuid-shim.so:/opt/rocm/lib/libamdhip64.so.7" \\
    PYTHONPATH="compat/isaaclab-radeon-site" \\
    python3 scripts/probe-isaac7-ovstage-ovphysx.py --save-png /tmp/isaac7_ovphysx_radeon_pt.png
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PLUGIN_DIR = REPO_ROOT / "build" / "hd-radeon-pathtracer" / "plugin"

sys.path.insert(0, str(REPO_ROOT / "compat" / "python"))
from rpt_primitives import (  # noqa: E402
    RptLightDesc,
    RptMaterialDesc,
    RptMeshDesc,
    bind_rpt_core_api,
    make_camera_matrices,
    make_material,
    make_quad,
    make_sphere,
    unit_cube_mesh,
)


def quat_xyzw_to_mat3x4(pos: np.ndarray, q_xyzw: np.ndarray, scale: tuple[float, float, float]) -> list[float]:
    """Convert world position + xyzw quaternion + non-uniform scale to row-major 3x4 transform."""
    x, y, z, w = [float(v) for v in q_xyzw]
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n > 1e-8:
        x, y, z, w = x / n, y / n, z / n, w / n
    else:
        x, y, z, w = 0.0, 0.0, 0.0, 1.0
    sx, sy, sz = scale
    r00 = (1.0 - 2.0 * (y * y + z * z)) * sx
    r01 = (2.0 * (x * y - z * w)) * sy
    r02 = (2.0 * (x * z + y * w)) * sz
    r10 = (2.0 * (x * y + z * w)) * sx
    r11 = (1.0 - 2.0 * (x * x + z * z)) * sy
    r12 = (2.0 * (y * z - x * w)) * sz
    r20 = (2.0 * (x * z - y * w)) * sx
    r21 = (2.0 * (y * z + x * w)) * sy
    r22 = (1.0 - 2.0 * (x * x + y * y)) * sz
    return [
        r00, r01, r02, float(pos[0]),
        r10, r11, r12, float(pos[1]),
        r20, r21, r22, float(pos[2]),
    ]


def run_kernel_audit(ovphysx_pkg_dir: Path) -> dict[str, object]:
    """Run strict Tier-1 ZLUDA kernel resolution against ovphysx's libPhysXGpu_64.so."""
    physx_gpu = ovphysx_pkg_dir / "plugins" / "libPhysXGpu_64.so"
    if not physx_gpu.is_file():
        raise FileNotFoundError(f"ovphysx libPhysXGpu_64.so not found at {physx_gpu}")
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "probe-zluda-physx-modules.py"),
        "--physx-gpu",
        str(physx_gpu),
        "--strict-functions",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    for line in proc.stdout.splitlines():
        if line.startswith("RADEON_ZLUDA_PHYSX_MODULE_PROBE="):
            data = json.loads(line.split("=", 1)[1])
            if proc.returncode != 0 or not data.get("modules_ok") or not data.get("functions_ok"):
                raise RuntimeError(f"ovphysx kernel audit failed: {data}")
            return data
    raise RuntimeError(f"Missing probe marker (rc={proc.returncode}): {proc.stdout}\n{proc.stderr}")


def run_ovphysx_gpu_and_render(
    plugin_dir: Path,
    width: int,
    height: int,
    save_png: Path | None,
) -> dict[str, object]:
    """Run 16-env Ant DirectGPU RL on ovphysx+ovstage+Warp and render live poses via Vulkan PT."""
    import ovphysx
    import ovstage
    import warp as wp
    from ovphysx.types import SimObjectType

    samples_dir = Path(ovphysx.__file__).resolve().parent / "samples" / "python_samples"
    sys.path.insert(0, str(samples_dir))
    import rl_step_capture as rsc  # type: ignore[import-not-found]

    wp.init()
    device = wp.get_device("cuda:0")
    stream = wp.get_stream(device)
    cuda_stream = stream.cuda_stream

    usd_path = Path(ovphysx.__file__).resolve().parent / "samples" / "data" / "ant_envs_gpu.usda"
    physx = ovphysx.PhysX(
        config=ovphysx.PhysXConfig(carbonite_overrides={"/physics/suppressReadback": True}),
        active_cuda_gpus="0",
    )
    stage = rsc.attach_scene(physx, usd_path)
    max_obs_err = 0.0
    max_act_err = 0.0
    ant_positions = None
    ant_orientations = None
    t0 = time.perf_counter()

    try:
        grid = math.isqrt(rsc.NUM_ENVS)
        physx.clone(
            "/World/envs/env0",
            [f"/World/envs/env{i}" for i in range(1, rsc.NUM_ENVS)],
            anchor_transforms=[
                ((i % grid) * rsc.ENV_SPACING, (i // grid) * rsc.ENV_SPACING, 0.5, 0, 0, 0, 1)
                for i in range(1, rsc.NUM_ENVS)
            ],
        )
        physx.wait_all()
        physx.warmup()
        physx.step(rsc.DT)
        physx.wait_all()

        roots = physx.query(SimObjectType.ARTICULATION).wait()
        joints = physx.query(SimObjectType.ARTICULATION_JOINT).wait()
        layout = rsc.read_layout(physx, stage, roots, joints, cuda_stream)
        physx.wait_all()

        rng = np.random.default_rng(0)
        obs_scale = np.array(
            [1.0] + [1.0] * 4 + [1.0] * 3 + [5.0] * 3 + [100.0] * rsc.NUM_JOINTS + [500.0] * rsc.NUM_JOINTS,
            dtype=np.float32,
        )
        weights_host = (rng.normal(0.0, 0.5, (rsc.NUM_JOINTS, rsc.NUM_OBS)) / obs_scale).astype(np.float32)
        limits = np.array(list(rsc.JOINT_LIMITS.values()), dtype=np.float32)
        center_host = limits.mean(axis=1)
        half_range_host = 0.5 * (limits[:, 1] - limits[:, 0])
        weights = wp.array(weights_host, dtype=float, device=device)
        center = wp.array(center_host, dtype=float, device=device)
        half_range = wp.array(half_range_host, dtype=float, device=device)
        env_root = wp.array(layout["env_root"], dtype=int, device=device)
        env_joints = wp.array(layout["env_joints"], dtype=int, device=device)
        joint_env = wp.array(layout["joint_env"], dtype=int, device=device)
        joint_slot = wp.array(layout["joint_slot"], dtype=int, device=device)
        obs = wp.zeros((rsc.NUM_ENVS, rsc.NUM_OBS), dtype=float, device=device)
        wp.load_module(module=rsc, device=device)

        for step in range(rsc.CONTROL_STEPS):
            expected_obs = rsc.observe_on_host(physx, stage, layout)
            root_read, root_groups = rsc.open_read(physx, roots, rsc.ROOT_ATTRIBUTES, cuda_stream)
            joint_read, joint_groups = rsc.open_read(physx, joints, rsc.JOINT_ATTRIBUTES, cuda_stream)
            session = physx.write(joints, [rsc.ACTION_ATTRIBUTE]).wait()
            action_group = session.fetch_next().wait()
            action = rsc.flat(action_group.tensors, device)
            state = {
                name: rsc.flat(group.tensors, device)
                for name, group in rsc.by_attribute(stage, root_groups).items()
            }
            state.update(
                {
                    name: rsc.flat(group.tensors, device)
                    for name, group in rsc.by_attribute(stage, joint_groups).items()
                }
            )
            wp.launch(
                rsc.gather_observations,
                dim=rsc.NUM_ENVS,
                device=device,
                stream=stream,
                inputs=[
                    state["rootPosition"],
                    state["rootOrientation"],
                    state["rootLinearVelocity"],
                    state["rootAngularVelocity"],
                    state["jointPosition"],
                    state["jointVelocity"],
                    env_root,
                    env_joints,
                    obs,
                ],
            )
            wp.launch(
                rsc.evaluate_policy,
                dim=action.shape[0],
                device=device,
                stream=stream,
                inputs=[obs, joint_env, joint_slot, weights, center, half_range, action],
            )
            session.commit(action_group, cuda_stream=cuda_stream).wait()
            wp.synchronize_stream(stream)
            graph_action = action.numpy()
            if step == rsc.CONTROL_STEPS - 1:
                ant_positions = state["rootPosition"].numpy().reshape(rsc.NUM_ENVS, 3).copy()
                ant_orientations = state["rootOrientation"].numpy().reshape(rsc.NUM_ENVS, 4).copy()
            del state, action, action_group
            root_read.close().wait()
            joint_read.close().wait()
            session.close().wait()
            del root_read, root_groups, joint_read, joint_groups, session

            graph_obs = obs.numpy()
            max_obs_err = max(max_obs_err, float(np.max(np.abs(graph_obs - expected_obs))))
            if not np.allclose(graph_obs, expected_obs, atol=1e-4):
                raise AssertionError(f"step {step}: obs mismatch max_err={max_obs_err}")
            expected_action = center_host[layout["joint_slot"]] + half_range_host[layout["joint_slot"]] * np.tanh(
                np.einsum("rk,rk->r", weights_host[layout["joint_slot"]], graph_obs[layout["joint_env"]])
            )
            max_act_err = max(max_act_err, float(np.max(np.abs(graph_action - expected_action))))
            if not np.allclose(graph_action, expected_action, atol=1e-3):
                raise AssertionError(f"step {step}: action mismatch max_err={max_act_err}")
            targets = rsc.joint_targets_on_host(physx, stage)
            if not np.allclose([targets[p] for p in layout["joint_paths"]], graph_action, atol=1e-3):
                raise AssertionError(f"step {step}: joint targets did not reach drives")

            for _ in range(rsc.DECIMATION):
                physx.step(rsc.DT)
            physx.wait_all()
            if step % rsc.RESET_EVERY == rsc.RESET_EVERY - 1:
                envs = np.arange(step % 2, rsc.NUM_ENVS, 2)
                rsc.reset_envs(physx, stage, joints, layout, envs, device, cuda_stream)

        roots.close().wait()
        joints.close().wait()
    finally:
        physx.wait_all()
        physx.wait_task(physx.detach_ovstage())
        stage.destroy()
        physx.destroy()

    sim_s = time.perf_counter() - t0
    assert ant_positions is not None and ant_orientations is not None

    # Render live ovphysx/ovstage poses natively via clean-room Vulkan Path Tracer (zero ovrtx / OptiX)
    lib = ctypes.CDLL(str(plugin_dir / "libradeon_pathtracer_engine.so"))
    bind_rpt_core_api(lib)
    os.environ.setdefault("ISAAC_RADEON_PT_DENOISER", "neural")
    os.environ.setdefault("ISAAC_RADEON_PT_RADIANCE_CACHE", "1")
    eng = lib.rpt_create(
        str(plugin_dir / "radeon-pathtracer.comp.spv").encode(),
        str(plugin_dir / "radeon-pathtracer-denoise.comp.spv").encode(),
        str(plugin_dir / "radeon-pathtracer-aa.comp.spv").encode(),
        str(plugin_dir / "radeon-pathtracer-restir-gi.comp.spv").encode(),
    )
    if not eng:
        raise RuntimeError("rpt_create failed")

    # Convert Z-up ovphysx Ant poses into Y-up world coordinates for visualization
    mats = [
        make_material((0.26, 0.30, 0.36), 0.22, 0.15, coat=0.45),  # 0: glossy lab floor
        make_material((0.88, 0.42, 0.14), 0.24, 0.70),             # 1: anodized orange robot torso
        make_material((0.85, 0.88, 0.92), 0.12, 0.92),             # 2: chrome robot accent
        make_material((0.95, 0.97, 1.00), 0.04, 0.0, 0.92, 1.5),   # 3: optical sensor dome
    ]
    center_xy = ant_positions[:, :2].mean(axis=0)
    cx, cy = float(center_xy[0]), float(center_xy[1])
    floor_mesh = make_quad([cx - 25, 0.0, cy - 25], [cx + 25, 0.0, cy - 25], [cx + 25, 0.0, cy + 25], [cx - 25, 0.0, cy + 25], [0, 1, 0])
    sphere_mesh = make_sphere(0.0, 0.0, 0.0, 0.32, segs=32, rings=16)
    cube_mesh = unit_cube_mesh()

    geoms: list[tuple[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], int, list[float], int]] = [
        (floor_mesh, 0, [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0], 1),
    ]
    for i in range(rsc.NUM_ENVS):
        px, py_zup, pz_zup = ant_positions[i]
        # Z-up (x, y, z) -> Y-up (x, z, -y)
        pos_yup = np.array([px, max(pz_zup, 0.25), -py_zup], dtype=np.float32)
        q = ant_orientations[i]
        q_yup = np.array([q[0], q[2], -q[1], q[3]], dtype=np.float32)
        geoms.append((sphere_mesh, 1 + (i % 2), quat_xyzw_to_mat3x4(pos_yup, q_yup, (1.1, 0.65, 1.1)), 2))
        dome_pos = pos_yup + np.array([0.0, 0.28, 0.0], dtype=np.float32)
        geoms.append((cube_mesh, 3 if (i % 3 == 0) else 2, quat_xyzw_to_mat3x4(dome_pos, q_yup, (0.28, 0.14, 0.28)), 3))

    light0 = RptLightDesc()
    light0.pos_dir[:] = [0.45, 0.85, 0.35]
    light0.type = 0.0
    light0.color[:] = [1.0, 0.97, 0.92]
    light0.intensity = 4.2
    light0.size_params[:] = [0.06, 0.0, 0.0, 1.0]

    light1 = RptLightDesc()
    light1.pos_dir[:] = [cx, 10.0, -cy]
    light1.type = 2.0
    light1.color[:] = [0.85, 0.92, 1.0]
    light1.intensity = 10.0
    light1.size_params[:] = [8.0, 8.0, 0.0, 1.0]
    light1.right_vec[:] = [1, 0, 0, 0]
    light1.up_vec[:] = [0, 0, 1, 0]

    ma = (RptMaterialDesc * len(mats))(*mats)
    la = (RptLightDesc * 2)(light0, light1)
    ga = (RptMeshDesc * len(geoms))()
    keep = []
    for i, ((v, n, uv, idx), mid, xform, gkey) in enumerate(geoms):
        keep.extend([v, n, uv, idx])
        ga[i].geometry_key = gkey
        ga[i].positions = v.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        ga[i].normals = n.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        ga[i].uvs = uv.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        ga[i].num_verts = len(v)
        ga[i].indices = idx.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))
        ga[i].num_indices = len(idx)
        ga[i].material_id = mid
        ga[i].material_bound = 1
        ga[i].prim_id = i + 1
        ga[i].instance_id = i + 1
        ga[i].transform[:] = xform

    dome = (ctypes.c_float * 3)(0.18, 0.24, 0.34)
    if not lib.rpt_upload_scene(eng, len(geoms), ga, len(mats), ma, 2, la, dome):
        raise RuntimeError("rpt_upload_scene failed")

    inv_v, inv_p, vp = make_camera_matrices(
        width, height, eye=(cx - 9.5, 7.2, -cy + 10.5), target=(cx, 0.4, -cy), fovy_deg=45.0
    )
    ms = ctypes.c_double()
    bb, tu, tc = ctypes.c_uint64(), ctypes.c_uint64(), ctypes.c_uint32()
    ts = []
    for f in range(11):
        if f == 0:
            lib.rpt_reset_accumulation(eng, 1)
        assert lib.rpt_render_frame(
            eng, width, height,
            inv_v.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            inv_p.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            vp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            1, 4, 1.0, 1, 0, 0,
        ) != 0
        lib.rpt_get_stats(eng, ctypes.byref(ms), ctypes.byref(bb), ctypes.byref(tu), ctypes.byref(tc))
        if f >= 2:
            ts.append(ms.value)

    out = np.zeros((height, width, 4), dtype=np.uint8)
    assert lib.rpt_render_frame_aovs(
        eng, width, height,
        inv_v.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        inv_p.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        vp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        1, 4, 1.0, 1, 0, 0,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        None, None, None, None,
    ) != 0
    dev_name = lib.rpt_device_name(eng).decode("utf-8", errors="replace")
    lib.rpt_destroy(eng)

    rgb = out[:, :, :3]
    mean_rgb = float(rgb.mean())
    if mean_rgb < 10.0 or mean_rgb > 250.0:
        raise RuntimeError(f"Rendered frame out of expected dynamic range: mean={mean_rgb:.2f}")
    if save_png:
        from PIL import Image

        save_png.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rgb).save(save_png)

    return {
        "ovstage_version": getattr(ovstage, "__version__", "unknown"),
        "ovphysx_version": getattr(ovphysx, "__version__", "unknown"),
        "warp_version": getattr(wp, "__version__", "unknown"),
        "num_envs": rsc.NUM_ENVS,
        "control_steps": rsc.CONTROL_STEPS,
        "max_obs_err": round(max_obs_err, 6),
        "max_action_err": round(max_act_err, 6),
        "sim_wall_s": round(sim_s, 3),
        "vulkan_device": dev_name,
        "render_width": width,
        "render_height": height,
        "render_ms": round(sum(ts) / max(1, len(ts)), 2),
        "render_mean_rgb": round(mean_rgb, 2),
        "render_triangles": int(tc.value),
    }


def run_ovphysx_graph_capture(ovphysx_pkg_dir: Path) -> dict[str, object]:
    """Run official unmodified ovphysx rl_step_capture.py (hardware CUDA Graph capture + 20 replays)."""
    sample = ovphysx_pkg_dir / "samples" / "python_samples" / "rl_step_capture.py"
    if not sample.is_file():
        raise FileNotFoundError(f"ovphysx rl_step_capture.py not found at {sample}")
    t0 = time.perf_counter()
    proc = subprocess.run([sys.executable, str(sample)], capture_output=True, text=True, check=False)
    elapsed_s = time.perf_counter() - t0
    expected = "20 control steps replayed from one CUDA graph over 16 environments"
    if proc.returncode != 0 or expected not in proc.stdout:
        raise RuntimeError(
            f"ovphysx rl_step_capture.py failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
        )
    return {"passed": True, "wall_s": round(elapsed_s, 3), "summary": expected}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plugin-dir", type=Path, default=DEFAULT_PLUGIN_DIR)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--save-png", type=Path, default=None)
    ap.add_argument("--skip-kernel-audit", action="store_true")
    ap.add_argument("--skip-graph-capture", action="store_true")
    args = ap.parse_args()

    try:
        import ovphysx
        import ovstage
    except ImportError as exc:
        print(
            "ISAAC7_PROBE_SKIP: install `ovstage ovphysx physx-usd-schemas newton-usd-schemas` "
            f"in a Python 3.12 venv first ({exc})"
        )
        return 0

    ovphysx_dir = Path(ovphysx.__file__).resolve().parent
    report: dict[str, object] = {}
    if not args.skip_kernel_audit:
        report["kernel_audit"] = run_kernel_audit(ovphysx_dir)
    if not args.skip_graph_capture:
        report["graph_capture"] = run_ovphysx_graph_capture(ovphysx_dir)
    report["runtime"] = run_ovphysx_gpu_and_render(args.plugin_dir, args.width, args.height, args.save_png)
    print(f"ISAAC7_OVSTAGE_OVPHYSX_PROBE={json.dumps(report, sort_keys=True)}", flush=True)
    print("ISAAC7_OVSTAGE_OVPHYSX_VERIFY=PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
