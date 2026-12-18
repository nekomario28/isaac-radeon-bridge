# AMD Radeon Hardware Compatibility Matrix

This matrix records **verified** live test results on real AMD Radeon hardware.
Unverified GPUs are marked **Community Report Needed** (never assumed working without live evidence).

Want to add your GPU? Run `./isaac-sim.compatibility_check.sh` and `./scripts/probe-official-compat-suite.sh`, then submit a [Hardware Compatibility Report](https://github.com/nekomario28/isaac-radeon-bridge/issues/new?template=hardware_report.yml).

| GPU | Architecture (`gfx`) | Distro / Driver | Official CLI & Scripts | Path Tracer v3 + Storm Shadows | Stock GPU-PhysX (485/485) & `physx.tensors` | Newton & Isaac Lab v3.0.0 RL | Vulkan Ray-Query & ROS 2 IPC | Notes |
|---|---|---|---|---|---|---|---|---|
| **Radeon RX 7800 XT** (16 GB) | RDNA3 (`gfx1101`) | CachyOS / Arch, Linux 7.3, Mesa 26.3.1 RADV, ROCm 10.2 | **PASS** (11/11 + single-GPU dGPU+iGPU `0` noise + in-process ROCm PyTorch GPU) | **PASS** (Zero-copy `588 FPS` conv / `77.3 FPS` anim / `47.9 FPS` textured 2-SPP / `0.61 GB` idle VRAM @ 720p, FXAA 3.11, Albedo-Demod 5-pass SVGF, Obj MV, ReSTIR-DI 24L, OIDN, bindless `VkImage`, DoF/Ortho, Curves/Points, MDL 4/4, `UsdSkel`, 8 AOVs, Storm 4/4) | **PASS** (485/485 kernels, 50/50 syms, `ArticulationView`/`RigidContactView`, convexHull, PBD fluid) | **PASS** (1.78M env-steps/s Graph; Isaac Lab Cartpole 228.4k, Go2/AnymalD/G1, Franka/UR10/Shadow Hand, Vision CNN, 4 RL libs) | **PASS** (ROS 2 Rolling `dma-buf` 0.053 ms, 2.12×, 7,133× wire cut; Nav2 & MoveIt) | Reference validation host (`v0.7.9`) |
| Radeon RX 7900 XT / XTX | RDNA3 (`gfx1100`) | Ubuntu / Fedora / Arch | Community Report Needed | Community Report Needed | Community Report Needed | Community Report Needed | Community Report Needed | Native ROCm `gfx1100` target |
| Radeon RX 7700 XT / 7600 | RDNA3 (`gfx1101`/`gfx1102`) | Ubuntu / Fedora / Arch | Community Report Needed | Community Report Needed | Community Report Needed | Community Report Needed | Community Report Needed | RX 7600 may require `HSA_OVERRIDE_GFX_VERSION=11.0.2` |
| Radeon RX 6700 XT / 6800 XT / 6900 XT | RDNA2 (`gfx1030`/`gfx1031`) | Ubuntu / Fedora / Arch | Community Report Needed | Community Report Needed | Community Report Needed | Community Report Needed | Community Report Needed | May require `HSA_OVERRIDE_GFX_VERSION=10.3.0` |
| Radeon 890M / 8060S (Strix / Strix Halo) | RDNA3.5 (`gfx1150`/`gfx1151`) | Ubuntu / Fedora / Arch | Community Report Needed | Community Report Needed | Community Report Needed | Community Report Needed | Community Report Needed | Unified memory APU |
| Radeon AI PRO R9700 (32 GB) | RDNA4 (`gfx1201`, `1002:7551`) | Ubuntu / Fedora / Arch | Community Report Needed | Community Report Needed | Community Report Needed | Community Report Needed | Community Report Needed | 32 GB VRAM workstation Navi 48; Linux 6.14+ / Mesa 25.0+ / ROCm 6.4+ |
| Radeon RX 9070 / 9070 XT | RDNA4 (`gfx1201`, `1002:7550`) | Ubuntu / Fedora / Arch | Community Report Needed | Community Report Needed | Community Report Needed | Community Report Needed | Community Report Needed | Requires Linux 6.14+ / Mesa 25.0+ / ROCm 6.4+ |
| Radeon RX 9060 / 9060 XT | RDNA4 (`gfx1200`, `1002:7590`) | Ubuntu / Fedora / Arch | Community Report Needed | Community Report Needed | Community Report Needed | Community Report Needed | Community Report Needed | Navi 44 (`gfx1200`); Linux 6.14+ / Mesa 25.0+ / ROCm 6.4+ |

## Legend
- **PASS**: Verified live on physical hardware with structured assertion markers and zero tracebacks.
- **Community Report Needed**: Expected to work with the documented setup in [`INSTALL_AND_TROUBLESHOOTING.md`](INSTALL_AND_TROUBLESHOOTING.md), awaiting live verification receipt.
