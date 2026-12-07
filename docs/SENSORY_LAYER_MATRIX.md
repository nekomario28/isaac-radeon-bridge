# Sensory layer matrix — Radeon/Storm path

Status is deliberately conservative. “CPU physics” describes measurement computation; a high-level Python wrapper may still import a native plugin that is hard-linked to CUDA, so v14 separates wrapper, native-interface, CPU-provider, and lower-level fallback gates.

| Modality | Preferred v0 path | Radeon status | Notes |
|---|---|---:|---|
| Vision / RGB | PXR/Storm viewport + `omni.kit.viewport.utility` capture | PROBE NOW | Vulkan/RADV path; verify actual buffer capture. |
| Depth / normals / IDs | PXR AOV capability probe | PROBE | Do not assume RTX annotators or all AOVs exist under Storm. |
| Touch / contact | Isaac physics ContactSensor, or PhysX Contact Report fallback | PROBE | Physics-based sensors compute from CPU physics; high-level extension dependency graph must be tested. |
| Force / effort | EffortSensor / joint state | PROBE | CPU-physics measurement. |
| Proprioception | JointStateSensor + IMUSensor | PROBE | Position/velocity/effort + inertial data. |
| LiDAR-like range | PhysX RaycastSensor; fallback `sensory_lite/raycast_lite.py` | YES-FALLBACK | Avoid RTX Lidar for AMD v0. |
| Proximity / beam | PhysX scene queries / raycast | YES-FALLBACK | `raycast_any` or `raycast_closest`. |
| Hearing / ultrasonic-lite | `sensory_lite/acoustic_lite.py` | EXPERIMENTAL | LOS attenuation + PhysX occlusion, not WPM fidelity. |
| Full room acoustics | pyroomacoustics bridge | CANDIDATE | CPU/C++ ISM + ray tracing; sync geometry/materials separately. |
| High-throughput ray backend | Radeon Rays Vulkan | CANDIDATE | Vulkan ray intersection library; useful for batched range/acoustic rays. |
| HIP ray backend | HIPRT | CANDIDATE | RX 7000 supported upstream; requires a custom geometry sync layer. |
| Smell / gas | GADEN -> scalar field bridge | CANDIDATE | ROS gas dispersion / olfaction simulator; not embedded by default. |
| Temperature / chemical contact | generic scalar field (`field_sensor.py`) | SCAFFOLD | Feed from CFD/GADEN/custom grid. |
| RTX Lidar/Radar/Acoustic | NVIDIA RTX Sensor SDK | BLOCKED-NATIVE | Keep disabled on native Radeon path. |
| RTX CameraSensor annotators | RTX renderer path | BLOCKED-NATIVE | Use PXR capture first. |
| Vision-based tactile (TACTO) | external research option | NOT DEFAULT | Upstream archived; not a primary dependency. |
| TacSL / IsaacLab visuotactile | future investigation | NOT DEFAULT | Current path involves tiled camera/torch and needs AMD-specific validation. |

## v0 sensory bus

```text
USD / PhysX state
  |
  +-- PXR/Storm -- Vulkan/RADV --> RGB viewport capture
  |
  +-- PhysX CPU ----------------> contact / IMU / joints / effort
  |                               raycast range / occlusion
  |
  +-- external scalar fields ---> smell / temperature
  |
  +-- optional acoustic engine --> microphone/RIR layer
                |
          SensoryFrame envelope
                |
          ROS 2 / logging / RL
```

## Important current-port caveat

The existing AMD run reached `app ready`, but `isaacsim.core.experimental.primdata.plugin.so` was observed failing to load because `libcuda.so.1` was absent. Therefore v14 does **not** equate “CPU physics sensor” with “guaranteed CUDA-free Python import”. The probe records this separately, and `omni.physx` scene queries are the first fallback.

## v14 provider path

The stock CUDA-capable primdata implementation is no longer treated as the only
possible backend. `isaacsim.core.experimental.prims` exposes a configurable
provider extension setting. v14 uses that hook for an experimental CPU provider.
The first supported subset is world transforms / RigidBody transform views for a
static official Raycast sensor; IMU/contact/articulation remain separate gates.
