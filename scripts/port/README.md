# Porting checks for a new Isaac Sim release

Tools for answering "what breaks when the bridge meets a new Isaac Sim release" before any GPU time is
spent, and for handing the result on to the GPU runs. They were written for the 6.0.1 → 6.2.0 port;
none of them is specific to those two releases.

Everything in this folder runs **without a GPU**. What must follow on the GPU, and the result for 6.2.0,
is at the end.

## The tools

| Tool | What it answers |
|---|---|
| `static_checks.py --isaac NEW --bridge . [--baseline OLD]` | File-level compatibility of an extracted Isaac Sim tree with this checkout: USD namespace, every USD symbol the Hydra plugin imports and the Storm shadow shim looks up, USD exports against the old release, extensions named by the app files, exact version pins, the Warp and registry the launch code would select, launcher scripts, the Python internals the bridge patches, and the PhysX GPU kernels. PASS / WARN (read it) / FAIL per check, optional `--json`. |
| `physx_kernel_inventory.py LIB [--baseline OLD_LIB]` | Lists the PTX modules and kernels inside a `libPhysXGpu_64.so` and, with a baseline, which kernels, PTX opcodes and directives are new. New opcodes are what ZLUDA may not translate yet. |
| `sync_app_files.py --old OLD --new NEW --bridge .` | Carries NVIDIA's own changes to `apps/*.kit` between two releases over to `compat/apps/*.kit` (removed and added dependencies, version strings; RTX-only additions are left out). `--dry-run` prints the plan. |
| `load-nogpu.sh ISAAC_ROOT [tag]` | Starts the app through `python.sh` with the GPU out of reach and runs `load_app.py`: extensions resolve, Kit starts, USD loads, a rigid body falls and lands on CPU PhysX. `LOAD_SCRIPT=` runs another script the same way. |
| `compare_load_logs.py CONTROL.log NEW.log` | Extensions and error/warning kinds that one start log has and a control log lacks. |
| `contact_friction_probe.py` | A 1 kg box sliding on μ = 0.5 ground: reports the contact-view friction methods the release has and checks normal and friction force. CPU or GPU PhysX. |
| `isaaclab_smoke.py` | Isaac Lab's launcher, imports, simulation context and one rigid object. On CPU it ends at Isaac Lab's first pinned host-memory allocation, which needs a CUDA device (`LOAD_NEEDS_CUDA`). |
| `plugin_load.py --plugin-dir build/hd-radeon-pathtracer/plugin` | Loads the Hydra render plugin through USD's plugin registry inside the new release's process: every symbol must resolve and Hydra must list the renderer. No render delegate is created, so no Vulkan ray query is needed. |
| `patch_check.py` | Enables the sensor and replicator extensions, imports the modules the bridge patches and calls the bridge's own patch functions, one recorded step each. Compare the output with a control run on the working release. |
| `gpu_watch.py PID OUT.json` | GPU time, GPU memory, opened device nodes and mapped GPU libraries of a process tree. Used by `load-nogpu.sh` to prove a run stayed off the GPU. |

## Order of work

1. `static_checks.py` with the working release as `--baseline`. Fix every FAIL, read every WARN.
2. `sync_app_files.py` if the app files name extensions the new release no longer ships.
3. `load-nogpu.sh` on the **working** release first. That run is the control: whatever it logs belongs to the GPU-free setup, not to the port.
4. `load-nogpu.sh` on the new release, then `compare_load_logs.py control new`.
5. The probes (`LOAD_SCRIPT=scripts/port/contact_friction_probe.py scripts/port/load-nogpu.sh ISAAC_ROOT friction`).

Results go to `build/port-check/` (or `$PORT_CHECK_DIR`), including a separate Kit data folder per
release, so the user's own Kit caches are not touched. The Isaac Sim tree is only read.

## How the GPU is kept out

- Vulkan: only Mesa lavapipe is offered (`VK_DRIVER_FILES`), and `MESA_VK_DEVICE_SELECT` names it so the launch code does not force a Radeon. OpenGL is llvmpipe.
- CUDA: `ISAAC_RADEON_DISABLE_ZLUDA=1`, and a stand-in `libcuda.so.1` that exports the driver's function names and answers "no device" to each. Without any `libcuda.so.1` several Kit plugins fail to load.
- ROCm: the PyTorch overlay is disabled, so HIP is never initialised. (`HIP_VISIBLE_DEVICES=-1` is not usable for this: ROCm 10.2 aborts on it.)
- Renderer: Storm (`--storm`, `ISAAC_RADEON_PATHTRACER=0`). The path tracer needs hardware ray query.
- Kit: `omni.kit.compatibility_mode` is told to skip its GPU check, which crashes on a null device; the crash reporter is off.

Limits of this mode: no ZLUDA, no GPU PhysX, no path tracer, no rendering through the Hydra plugin (it
loads, but is never asked for a frame), and no Isaac Lab asset (pinned memory). A clean result here means the release is worth GPU time, nothing more.

## Result for 6.0.1 → 6.2.0, without a GPU

| Check | 6.0.1 (control) | 6.2.0 before the port commit | 6.2.0 with it |
|---|---|---|---|
| `static_checks.py` | 18 pass, 0 fail | 9 pass, 1 fail (`compat/apps` names two removed extensions) | 12 pass, 0 fail |
| `load-nogpu.sh` | starts, body lands | does not start (dependency solver) | starts, 271 extensions, body lands |
| new error kinds in the start log | – | – | none |
| `contact_friction_probe.py` | normal 9.81 N, net friction API absent | – | normal 9.81 N, friction −4.905 N |
| `isaaclab_smoke.py` | – | – | launcher, imports, simulation context; then `LOAD_NEEDS_CUDA` |
| `patch_check.py` | 17 steps pass | – | the same 17 steps pass: `Camera` and `LidarRtx` resolve to the bridge's classes, the replicator and experimental-RTX patches apply. The only difference is one new name (`SPGNode`) in the experimental RTX module |
| `plugin_load.py` | – | – | the prebuilt plugin (compiled against 6.0.1's USD) loads and Hydra lists `HdRadeonRendererPlugin`; so does one rebuilt against 6.2.0's headers |
| PhysX GPU kernels | 61 modules, 485 kernels | | 61 modules, 485 kernels, nothing new |

The remaining WARNs on 6.2.0 are the exact pins in `apps/*.kit` (13 of 76 match) and the changed Python
modules behind the names the bridge patches (`simulation_app.py`, camera, lidar, replicator, Newton).
`patch_check.py` shows the patches still apply; whether the patched code behaves needs frames, so the GPU.

## On the GPU

In this order; each is cheap to read when it fails.

```bash
# 1. the same load check with ZLUDA and GPU PhysX
./python.sh scripts/port/load_app.py --out load-gpu.json --physics gpu
# 2. every PhysX GPU kernel through ZLUDA
. scripts/radeon-compat-env.sh && isaac_radeon_configure_runtime_env "$PWD"
python3 scripts/probe-zluda-physx-modules.py --physx-gpu "$ISAAC_ROOT"/extscache/omni.physx.gpu-*/bin/libPhysXGpu_64.so --strict-functions
# 3. contact forces on GPU PhysX
./python.sh scripts/port/contact_friction_probe.py --out friction-gpu.json --physics gpu
# 4. the gates
scripts/run-radeon-regression-suite.sh --quick
scripts/run-radeon-regression-suite.sh --full
```

### Result for 6.2.0 on the GPU

Radeon 8060S (Strix Halo, gfx1151), Mesa RADV, ZLUDA, Ubuntu 26.10. Same checkout; nothing was changed
for the GPU.

| Step | Result |
|---|---|
| 1. `load_app.py --physics gpu` | `LOAD_OK` in 12 s: Kit 110.4.0, 270 extensions, Warp 1.17.0 lists `cuda:0` as the Radeon through ZLUDA, GPU dynamics on, the body lands. The app's render mode is `HdRadeonRendererPlugin`. |
| 2. `probe-zluda-physx-modules.py --strict-functions` | 61 of 61 PhysX 110.4 modules load, 485 of 485 functions resolve. |
| 3. `contact_friction_probe.py --physics gpu` | `FRICTION_OK`: normal 9.81 N, friction −4.905 N (expected 4.905). |
| 4. `run-radeon-regression-suite.sh --full` | 15 of 17 gates pass. The two failures are not in the renderer or in PhysX; see below. |

The 17 gates, and whether each one actually starts Isaac Sim 6.2.0:

| Gate | Starts 6.2.0 | Result |
|---|---|---|
| `static-audit`, `pytest`, `zluda-patches`, `doctor-json` | no (offline) | pass |
| `kitless-pathtracer`, `pathtracer-v73-kitless-v2`, `pathtracer-v73-adversarial`, `isaaclab-cuda-graph` | no (kitless Isaac Lab environment) | pass |
| `pathtracer-restir-gi`, `p22-two-process-ipc` | no (standalone) | pass |
| `physx-mesh-collisions` | yes | pass |
| `physx-gpu-cpu-parity` | yes | pass |
| `pathtracer-v72` | yes | pass |
| `pathtracer-multicam-rl` | yes | pass |
| `nav2-closed-loop` | yes | pass |
| `official-compat` | yes | **fail**, 8 of 11 cases; 11 of 11 once the host has `libxml2.so.2` |
| `storm-visual-fidelity` | yes | **fail** at the dependency solver; passes with the app file's pins lifted |

So the path tracer renders inside Kit 110.4 and GPU PhysX matches CPU PhysX there, with the plugin and
the ZLUDA build made for 6.0.1.

**`official-compat`.** `isaac_sim_full_editor` and `isaac_sim_newton_editor` stop with
`libxml2.so.2: cannot open shared object file` from `omni.kit.asset_converter`, whose bundled FBX SDK
asks for that name. This is the host issue in `docs/CACHYOS_COMPAT.md`, not a change in 6.2.0: 6.0.1 needs
the same on this distribution. With the name present, all 11 cases pass. (Here it was provided by a
symlink to the extension's own `libxml2.so.16`, the shortcut that document advises against. It lets the
editors load; FBX import was not tested.) The third case, `imu_sensor`, hit its 120 s limit in the first
run and passed in 78 s in the second. It also times out on 6.0.1 on this machine. The cause is not found.

**`storm-visual-fidelity`.** `apps/isaac.radeon.storm.window.kit` pins exact versions, and four of its
seven are 6.0.1's: `omni.kit.mainwindow` 1.0.3 (6.2.0 has 1.0.4), `omni.kit.viewport.utility` 2.0.1
(2.1.2), `omni.kit.viewport.window` 109.0.2 (110.0.5) and `omni.usd` 1.16.0 (1.19.11). With those pins
lifted in a scratch copy, the gate passes on 6.2.0, all four checks. The file is unchanged here because
`static-audit.sh` holds one version table for every file in `apps/`: re-pinning is one change for all of
them.

The pytest gate needs `ISAAC_RADEON_PT_RENDER_SCALE` unset: `test_isaaclab_radeon_sitecustomize_hooks`
compares the renderer settings exactly and does not clear it. Run the offline gates without the
variable and the hardware gates with whatever the machine needs.

Beyond the gates, an Isaac Lab manager-based task with two cameras (one of them fisheye) was run on Kit
through `python.sh` with the `radeon_pathtracer` renderer (`docs/ISAACLAB_ON_RADEON.md`), on 6.2.0 and on 6.0.1:

| Check | 6.0.1 | 6.2.0 |
|---|---|---|
| Markers at known directions, reprojection error, fisheye camera (median) | 0.70 px | 0.70 px |
| Same, pinhole camera (median) | 0.97 px | 0.82 px |
| Open-loop replay of recorded joint commands, 3 environments, 3,638 steps | reference | joint and object trajectories identical to the last bit |
| Scripted closed-loop batch, 8 environments, both cameras | 8 of 8 succeed | 8 of 8 succeed, 2.2 steps/s |

The viewport gates did not need it on 6.2.0, but if they fail on a later release while the offscreen path
tracer works, rebuild the USD-dependent binaries against that release's headers
(`scripts/bootstrap-usd-dev.sh`, then `scripts/ensure-hd-radeon-pathtracer.sh`) before looking further:
the prebuilt plugin was compiled against 6.0.1's USD build. `plugin_load.py` shows that it loads; only a
rendered frame proves the rest.
