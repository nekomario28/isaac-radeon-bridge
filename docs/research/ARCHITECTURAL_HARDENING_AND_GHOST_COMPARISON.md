# Architectural Hardening & Clean-Room Comparison with Project Ghost

Date: 2026-12-21  
Status: Implemented on `main` (Apache-2.0 clean-room design)

## 1. Why Point-Fix Waves Needed Structural Follow-Through

During Waves 1–3 of adversarial testing on AMD Radeon RX 7800 XT (`gfx1101`) and Ryzen 7 9800X3D iGPU (`gfx1036`), **17 concrete bugs** were caught and fixed across C++, Python, and shell layers. Grouping those 17 bugs by root cause shows that nearly all of them came from **four structural gaps**, not isolated typos:

| Failure Class | Concrete Bugs Caught (Waves 1–3) | Underlying Structural Cause |
|---|---|---|
| **A. Split State & Uncoordinated Invalidation** | `#1` (Kit Hydra ignored `RENDER_SCALE`), `#3` (Kitless `render_scale < 1.0` shape crash), `#4` (stale HIP external-memory handle UAF after `set_render_scale()`), `#5` (`RGBA`+`RGB` elif shadow), `#9` (Replicator mixed-res AOV mismatch), `#10` (`batch_views=True` + `num_envs=1` crash), `#12` (`common-env.sh` early return & `sitecustomize.py` `ValueError` dropping config) | The same invariant (`render_scale`, AOV dimensions, Vulkan allocation lifetime, env-var parsing) was maintained independently in 3–5 files with ad-hoc validation and tuple-based cache guessing. |
| **B. Cross-Language ABI & Signature Drift** | `rpt_get_stats_v2` swapped C++/Python arg order; `#11` & `#13` (missing NULL/zero/OOB guards across `rpt_*` entry points); ad-hoc ctypes callers passing wrong arity to `rpt_upload_scene` | `libradeon_pathtracer_engine.so` had no canonical `extern "C"` header file, no load-time ABI/struct-size handshake, and no automated C-header-to-Python-ctypes parity test. |
| **C. Duplicated Resource / FD Lifetime Ownership** | `#6` (`hipImportExternalMemory` OS FD leak causing `EMFILE`, plus `capture_multicam_batch` async close race); `#16` (`RadeonReplicatorAnnotator` leaked internal camera); ROCm KFD SDMA SIGSEGV on direct `.cpu()` of external memory | `hipImportExternalMemory` + `hipExternalMemoryGetMappedBuffer` was copy-pasted across 3 files (`radeon_pathtracer_tensor_bridge.py`, `isaaclab_radeon_renderer.py`, `probe-pathtracer-v73-adversarial.py`), multiplying lifetime and FD-close bugs. |
| **D. Silent Multi-Layer Fallbacks** | Invalid env vars silently ignored or crashing config selection; unclear which layer (env, GPU selector, ROCm torch hook, PathTracer C ABI, HIP interop) overrode or rejected a setting | No unified, opt-in chronological decision trace linking layer choices to exact inputs and effective values. |

## 2. Structural Defenses Implemented in `isaac-radeon-bridge`

Rather than adding more point patches, four structural invariants now prevent these entire bug classes by construction:

1. **Canonical C ABI Header + Load-Time Handshake (`plugins/hdRadeonPathTracer/radeon_pathtracer_capi.h`)**
   - Single `extern "C"` source of truth for `RptMeshDesc`, `RptMaterialDesc`, `RptLightDesc`, `RPT_ABI_VERSION`, and every `rpt_*` symbol.
   - `rpt_abi_version()` and `rpt_struct_sizes()` are verified automatically inside `_load_engine_library()` in `compat/isaaclab_radeon_renderer.py`: any C++/Python ABI or struct padding drift fails closed immediately at load time instead of corrupting memory at runtime.
   - Deterministic offline pytest (`tests/test_pathtracer_v73_and_sdg.py`) parses `radeon_pathtracer_capi.h` and enforces 100% function-name and parameter-arity parity with Python `ctypes` bindings before any GPU run.
2. **Single-Authority Monotonic AOV Generation Token (`renderTargetGen_` → `rpt_aov_generation` / `hdRadeonPathTracerAovGeneration`)**
   - Reuses `PathTracerEngine::renderTargetGen_` (already incremented on every `ensureRenderTargets()` reallocation in `radeon_pathtracer_vk.hpp`) instead of guessing staleness from Python `(width, height, scale)` tuples.
   - `RadeonPathTracerRenderer._get_mapped_aov()` keys cached HIP external-memory mappings directly by `(aov_name, aov_generation)`, making stale Vulkan-buffer UAF structurally impossible across resizes, render-scale changes, batch/single transitions, or resets.
3. **Single-Authority HIP External-Memory Importer & Safe Readback (`compat/radeon_pathtracer_tensor_bridge.py`)**
   - `import_external_memory_aov_fd()` is the **sole** Python caller of `hipImportExternalMemory` / `hipExternalMemoryGetMappedBuffer` across the entire repository (enforced by automated pytest guard).
   - Unconditionally closes the exported POSIX FD in `finally:` (both success and failure paths), cleans up `ext_mem` on partial mapping failure, supports `with ... as h:` RAII context management, and provides `MappedAovHandle.to_cpu_numpy()` (GPU-clone before D2H to avoid ROCm KFD SDMA faults).
4. **Centralized Typed Config & Opt-In JSONL Decision Trace (`compat/python/radeon_config.py`)**
   - One typed parser (`parse_env_bool`, `parse_env_int`, `parse_env_float`, `parse_env_choice`, `load_pathtracer_env_overrides`) with strict `math.isfinite` rejection and range clamping.
   - Zero-overhead opt-in chronological JSONL trace (`ISAAC_RADEON_TRACE_LOG=/path/to/trace.jsonl`) recording layer, action, raw vs effective values, invalid/clamped env overrides, ABI handshakes, and HIP external-memory import/close lifecycle events.

## 3. Clean-Room Architectural Comparison with Project Ghost (`Void-Compute/AMD-Ghost-Enviroment`)

### Provenance & License Boundary

- **`Void-Compute/AMD-Ghost-Enviroment`** and **`Void-Compute/Technical-Docs`** are licensed under **GNU AGPL-3.0**.
- **`isaac-radeon-bridge`** is licensed under **Apache-2.0** and remains strictly clean-room.
- **Zero code, data tables, or text were copied** from Project Ghost. Only high-level architectural concepts from its public overview documents (`01_Ghost_System_Architecture.md`, `06_Diagnostics_and_Trace_Infrastructure.md`) were evaluated against our Linux/Radeon requirements and `AGENTS.md` rules.

### Comparison Matrix

| Design Dimension | Project Ghost (Windows x64, AGPL-3.0) | `isaac-radeon-bridge` (Linux x86_64, Apache-2.0) | Adoption Decision |
|---|---|---|---|
| **Device Identity** | Hardware identity spoofing profiles (maps AMD RDNA cards to synthetic NVIDIA RTX profiles via `void_shim.dll` / JIT `nvml.dll` stubs) | Explicit, honest AMD/ROCm/Vulkan/CPU identities at every boundary; zero fabrication of RTX/DLSS/TensorRT capabilities | **Reject spoofing** — violates `AGENTS.md` backend portability boundary and hides real hardware failures behind fragile lies. |
| **Rendering / Ray Tracing** | OptiX-to-Vulkan translation layer (targeting Cycles / future Isaac RTX) | Native OpenUSD Hydra Render Delegate (`HdRadeonPathTracer v7.3`) + standalone C ABI (`libradeon_pathtracer_engine.so`) + Replicator SDG annotators | **Keep native Hydra/Vulkan delegate** — avoids closed RTX/OptiX ABI coupling and delivers verified 103.8 FPS upscaled path tracing + 8/8 SDG annotators today. |
| **Layered Configuration & Kill Switches** | Per-component kill switches + additive reversible deployment (`clean`) | Centralized typed `compat/python/radeon_config.py` + per-subsystem opt-out env vars (`ISAAC_RADEON_DISABLE_ROCM_TORCH`, `ISAAC_RADEON_CAMERA_FALLBACK=0`, etc.) + non-destructive overlay | **Adopt conceptually (clean-room)** — unified typed env parsing eliminates split-config drift (`#1`, `#12`). |
| **Trace-First Multi-Layer Diagnostics** | Unified chronological trace log (`ghost_trace.log`) attributing every decision to its layer | Opt-in machine-parseable JSONL trace (`ISAAC_RADEON_TRACE_LOG`) across `ENV`, `PT_ENV`, `PT_CAPI`, `HIP_INTEROP`, `ROCM_TORCH`, `SINGLE_GPU` | **Adopt conceptually (clean-room)** — JSONL integrates directly with pytest/CI receipts and `--report` hardware diagnostics while staying zero-overhead by default. |
| **Upstream Contribution Model** | Downstream binary/DLL router wrapper | Upstream-first atomic PRs (`vosen/ZLUDA#707`–`#725`, `RenderKit/oidn#312`) shrinking local patch debt | **Keep upstream-first** — reduces long-term maintenance surface structurally. |
