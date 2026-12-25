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

Rather than adding more point patches, seven structural invariants now prevent these entire bug classes by construction:

1. **Canonical C ABI Header + Mandatory Load-Time Handshake (`plugins/hdRadeonPathTracer/radeon_pathtracer_capi.h`, ABI v4)**
   - Single `extern "C"` source of truth for `RptMeshDesc`, `RptMaterialDesc`, `RptLightDesc`, `RPT_ABI_VERSION` (`4u`), and every `rpt_*` symbol (including `rpt_device_pci_bus_id`).
   - `rpt_abi_version()` and `rpt_struct_sizes()` are unconditionally required and verified inside `_load_engine_library()` in `compat/isaaclab_radeon_renderer.py`: any missing symbol, ABI version mismatch, or struct padding drift fails closed immediately at load time instead of corrupting memory at runtime.
   - Deterministic offline pytest (`tests/test_pathtracer_v73_and_sdg.py`) parses `radeon_pathtracer_capi.h` and enforces 100% function-name and parameter-arity parity with Python `ctypes` bindings before any GPU run.
2. **Fail-Closed Vulkan ↔ HIP Physical-Device PCI BDF Coherence Gate (`VK_EXT_pci_bus_info` ↔ `hipDeviceGetPCIBusId`)**
   - `PathTracerEngine::init()` queries `VkPhysicalDevicePCIBusInfoPropertiesEXT` on the selected Vulkan physical device and exports canonical `dddd:bb:dd.f` via `rpt_device_pci_bus_id()` (standalone C ABI) and `hdRadeonPathTracerDevicePciBusId()` (Hydra plugin).
   - `verify_vulkan_hip_device_coherence()` in `compat/radeon_pathtracer_tensor_bridge.py` compares Vulkan's PCI BDF against ROCm's `hipDeviceGetPCIBusId()` **before** any `VK_KHR_external_memory_fd` OPAQUE_FD export or `hipImportExternalMemory` call (both in `RadeonPathTracerTensorBridge.map_aov()` and `RadeonPathTracerRenderer.initialize()`).
   - Fails closed on missing, malformed, or mismatched PCI BDFs (e.g. RX 7800 XT `0000:03:00.0` vs Ryzen iGPU `0000:73:00.0`), emitting `device_bdf_mismatch` / `device_bdf_missing` / `device_bdf_malformed` JSONL trace events and naming both devices plus exact remediation instead of opaque `hipImportExternalMemory rc=2` crashes.
3. **Single-Authority Monotonic AOV Generation Token (`renderTargetGen_` → `rpt_aov_generation` / `hdRadeonPathTracerAovGeneration`)**
   - Reuses `PathTracerEngine::renderTargetGen_` (already incremented on every `ensureRenderTargets()` reallocation in `radeon_pathtracer_vk.hpp`) instead of guessing staleness from Python `(width, height, scale)` tuples.
   - `RadeonPathTracerRenderer._get_mapped_aov()` keys cached HIP external-memory mappings directly by `(aov_name, aov_generation)`, making stale Vulkan-buffer UAF structurally impossible across resizes, render-scale changes, batch/single transitions, or resets.
4. **Single-Authority HIP External-Memory Importer & Safe Readback (`compat/radeon_pathtracer_tensor_bridge.py`)**
   - `import_external_memory_aov_fd()` is the **sole** Python caller of `hipImportExternalMemory` / `hipExternalMemoryGetMappedBuffer` across the entire repository (enforced by automated pytest guard).
   - Unconditionally closes the exported POSIX FD in `finally:` (both success and failure paths), cleans up `ext_mem` on partial mapping failure, supports `with ... as h:` RAII context management, and provides `MappedAovHandle.to_cpu_numpy()` (GPU-clone before D2H to avoid ROCm KFD SDMA faults).
5. **Unified Cross-Language Chronological JSONL Decision Trace (`compat/radeon_trace.h` + `compat/python/radeon_config.py`)**
   - One opt-in trace variable (`ISAAC_RADEON_TRACE_LOG=/path/to/trace.jsonl`, with legacy alias `ISAAC_RADEON_COMPAT_TRACE`) spans all three language layers:
     - **C shim** (`compat/zluda-radv-uuid-shim.c`, layer `SHIM`)
     - **C++ Vulkan/Hydra/OIDN** (`radeon_pathtracer_vk.hpp` layer `PT_VK`, `hdRadeonPathTracer.cpp` layer `PT_HYDRA`, `oidn_denoiser.hpp` layer `OIDN`)
     - **Python** (`radeon_config.py`, `isaaclab_radeon_renderer.py`, `radeon_pathtracer_tensor_bridge.py`, `sitecustomize.py`, layers `ENV`/`PT_ENV`/`PT_CAPI`/`HIP_INTEROP`/`ROCM_TORCH`/`SINGLE_GPU`)
   - Uses atomic `O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC` writes with JSON escaping in C/C++ and zero I/O when unset.
6. **Cross-Language Typed Env Parsing & Canonical `ENV_CATALOG` (`compat/radeon_env.hpp` + `compat/python/radeon_config.py`)**
   - Replaces raw `std::atoi`/`std::strtof` in `radeon_pathtracer_vk.hpp` and `hdRadeonPathTracer.cpp` with fail-closed `isaac_radeon::envBool`/`envInt`/`envFloat`, matching Python's `parse_env_*` finite-float validation, clamping, and invalid-input tracing.
   - `ENV_CATALOG` in `compat/python/radeon_config.py` provides one machine-inspectable registry of supported `ISAAC_RADEON_*` switches and bounds.
7. **Quoted-Heredoc Docker Verification (`scripts/verify-ros2-rolling-colcon-docker.sh`)**
   - Replaced outer `bash -lc '...'` single-quote shell embedding with `docker run --rm -i ... bash -s <<'DOCKER_EOF'` (guarded by pytest), structurally eliminating inner C++ single-quote escaping bugs.

## 3. Clean-Room Architectural Comparison with Project Ghost (`Void-Compute/AMD-Ghost-Enviroment`)

### Provenance & License Boundary

- **`Void-Compute/AMD-Ghost-Enviroment`** and **`Void-Compute/Technical-Docs`** are licensed under **GNU AGPL-3.0**.
- **`isaac-radeon-bridge`** is licensed under **Apache-2.0** and remains strictly clean-room.
- **Zero code, data tables, or text were copied** from Project Ghost. Only high-level architectural concepts from its public overview documents (`01_Ghost_System_Architecture.md`, `06_Diagnostics_and_Trace_Infrastructure.md`) were evaluated against our Linux/Radeon requirements and `AGENTS.md` rules.

### Comparison Matrix

| Design Dimension | Project Ghost (Windows x64, AGPL-3.0) | `isaac-radeon-bridge` (Linux x86_64, Apache-2.0) | Adoption Decision |
|---|---|---|---|
| **Device Identity** | Hardware identity spoofing profiles (maps AMD RDNA cards to synthetic NVIDIA RTX profiles via `void_shim.dll` / JIT `nvml.dll` stubs) | Explicit, honest AMD/ROCm/Vulkan/CPU identities at every boundary; zero fabrication of RTX/DLSS/TensorRT capabilities | **Reject spoofing** — violates `AGENTS.md` backend portability boundary and hides real hardware failures behind fragile lies. |
| **Rendering / Ray Tracing** | OptiX-to-Vulkan translation layer (targeting Cycles / future Isaac RTX) | Native OpenUSD Hydra Render Delegate (`HdRadeonPathTracer v8.0`: World-Space Radiance Hash-Grid Cache, Motion-Vector TAAU, 6-Stage Wavefront SER, Specular ReSTIR, Vulkan `VK_KHR_cooperative_matrix` FP16 WMMA Neural Denoiser, Physical Post-FX) + standalone C ABI (`libradeon_pathtracer_engine.so`) + Replicator SDG annotators | **Keep native Hydra/Vulkan delegate** — avoids closed RTX/OptiX ABI coupling, requires zero NVIDIA spoofing, and delivers verified `80.6 FPS` (`12.41 ms`) 4-bounce 1080p TAAU + WMMA Neural path tracing + `8/8` SDG annotators on RX 7800 XT today. |
| **Layered Configuration & Kill Switches** | Per-component kill switches + additive reversible deployment (`clean`) | Centralized typed `compat/python/radeon_config.py` + per-subsystem opt-out env vars (`ISAAC_RADEON_DISABLE_ROCM_TORCH`, `ISAAC_RADEON_CAMERA_FALLBACK=0`, etc.) + non-destructive overlay | **Adopt conceptually (clean-room)** — unified typed env parsing eliminates split-config drift (`#1`, `#12`). |
| **Trace-First Multi-Layer Diagnostics** | Unified chronological trace log (`ghost_trace.log`) attributing every decision to its layer | Opt-in machine-parseable JSONL trace (`ISAAC_RADEON_TRACE_LOG`) across `ENV`, `PT_ENV`, `PT_CAPI`, `HIP_INTEROP`, `ROCM_TORCH`, `SINGLE_GPU` | **Adopt conceptually (clean-room)** — JSONL integrates directly with pytest/CI receipts and `--report` hardware diagnostics while staying zero-overhead by default. |
| **Upstream Contribution Model** | Downstream binary/DLL router wrapper | Upstream-first atomic PRs (`vosen/ZLUDA#707`–`#725`, `RenderKit/oidn#312`) shrinking local patch debt | **Keep upstream-first** — reduces long-term maintenance surface structurally. |

## 4. Path Tracer v8.0 Clean-Room RTX Real-Time 2.0 Parity Architecture (2026-12-25)

Without emulating or spoofing NVIDIA RTX/OptiX/DLSS/NRD/NRC/SER APIs, `HdRadeonPathTracer v8.0` implements every architectural pillar of real-time hardware path tracing natively on open Vulkan 1.2 + RDNA2/3/4 hardware:

| RTX Real-Time 2.0 Concept | `HdRadeonPathTracer v8.0` Native Vulkan/AMD Implementation | Live RX 7800 XT Receipt (1080p) |
|---|---|---|
| **NRC (Neural Radiance Cache)** | 262,144-entry World-Space Spatiotemporal Radiance Hash-Grid Cache (`radeon-pathtracer-rc-resolve.comp`) with camera-adaptive LOD, 6-face normal hashing, EMA updates & idle eviction | `+2.51` sRGB 2-bounce infinite-GI gain at `~0.3 ms` overhead |
| **DLSS-RR / NRD Neural Denoiser** | Vulkan `VK_KHR_cooperative_matrix` 16×16×16 FP16 WMMA 3-layer Neural Denoiser (`radeon-pathtracer-neural-wmma.comp`, parallel Wave32 4-scale `17×17` pyramid, trained on 3.26M RX 7800 XT pixels via ROCm PyTorch) + bit-compatible RDNA2 ALU fallback (`radeon-pathtracer-neural-alu.comp`) | `2.1 ms` WMMA pass (`26.58 ms` total vs `33.11 ms` 5-pass À-Trous), `3.31×` noise drop, `0.107/255` WMMA↔ALU RMSE |
| **DLSS / FSR2 Temporal Upscaling** | Motion-Vector TAAU (`radeon-pathtracer-taau.comp`: 3×3 closest-depth velocity dilation, 5-tap Catmull-Rom history reprojection, YCoCg variance clipping + glass reactive mask, contrast-gated RCAS) | `12.41 ms` (`80.6 FPS`, `2.67×` over native À-Trous, `|mean diff|=0.29`, `lap=1.86`) |
| **SER (Shader Execution Reordering)** | 6-stage Wavefront Path Tracing (`wf-{raygen,intersect,sort,shade,shadow,resolve}.comp`) with 16-bucket Material×Direction radix scatter, dual-channel FP16 shadow rays, and `vkCmdDispatchIndirect` | `25.90 ms` (`1.28×` over Megakernel `33.11 ms`); `20.23 ms` (`49.4 FPS`) paired with WMMA |
| **ReSTIR Glossy Reflections + Post-FX** | Pass 1.6 Specular ReSTIR (`radeon-pathtracer-restir-spec.comp`) + 6-mode GPU Post-FX (`radeon-pathtracer-post.comp`: 64-bin log-luma Auto-Exposure, Karis Bloom, Depth-Aware Motion Blur) | `0.51 ms` ReSTIR-Spec; clean auto-exposure + physical bloom |
