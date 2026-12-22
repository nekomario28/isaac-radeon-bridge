# Porting checks for a new Isaac Sim release

Tools for answering "what breaks when the bridge meets a new Isaac Sim release" before any GPU time is
spent, and for handing the result on to the GPU runs. They were written for the 6.0.1 → 6.2.0 port;
none of them is specific to those two releases.

Everything in this folder runs **without a GPU**. What must follow on the GPU, and how far that has got for
6.2.0, is at the end.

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

Radeon 8060S (Strix Halo, gfx1151), Mesa RADV, ZLUDA. Same checkout; nothing was changed for the GPU.

| Step | Result |
|---|---|
| 1. `load_app.py --physics gpu` | `LOAD_OK` in 12 s: Kit 110.4.0, 270 extensions, Warp 1.17.0 lists `cuda:0` as the Radeon through ZLUDA, GPU dynamics on, the body lands. The app's render mode is `HdRadeonRendererPlugin`. |
| 2. `probe-zluda-physx-modules.py --strict-functions` | 61 of 61 PhysX 110.4 modules load, 485 of 485 functions resolve. |
| 3. `contact_friction_probe.py --physics gpu` | `FRICTION_OK`: normal 9.81 N, friction −4.905 N (expected 4.905). |
| 4. `run-radeon-regression-suite.sh --quick` | Stopped early, after 8 of 11 gates. Not completed: `physx-mesh-collisions` (running when stopped), `physx-gpu-cpu-parity`, `pathtracer-v72`. |
| 4. `run-radeon-regression-suite.sh --full` | Not run. |

What this shows: GPU PhysX through ZLUDA works on 6.2.0 as far as a start, the kernel modules and one
contact probe go.

What it does not show: **no frame has been rendered inside 6.2.0 yet.** The three quick gates that run
inside Kit were not completed. The hardware gates that passed before the stop (`kitless-pathtracer`,
`pathtracer-v73-kitless-v2`, `pathtracer-v73-adversarial`, `isaaclab-cuda-graph`) run in the kitless Isaac
Lab environment, which does not load Isaac Sim, so they say nothing about the new release.

One gate failed in that run for a reason unrelated to 6.2.0: `pytest`, 1 of 287 tests.
`test_isaaclab_radeon_sitecustomize_hooks` compares the renderer settings exactly and does not clear
`ISAAC_RADEON_PT_RENDER_SCALE`, which the caller had exported for the multi-camera gate. Without the
variable the test passes. Run the offline gates without it.

If the viewport gates fail on 6.2.0 while the offscreen path tracer works, rebuild the USD-dependent
binaries against the new release's headers (`scripts/bootstrap-usd-dev.sh`, then
`scripts/ensure-hd-radeon-pathtracer.sh`) before looking further: the prebuilt plugin was compiled
against 6.0.1's USD build. `plugin_load.py` shows that it loads; only a rendered frame proves the rest.
