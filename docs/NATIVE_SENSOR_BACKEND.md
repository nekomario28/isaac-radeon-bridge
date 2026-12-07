# Native physics sensor backend bypass

## Why this exists

`isaacsim.sensors.experimental.physics.__init__` imports the compiled
`bindings._physics_sensors` module and then eagerly imports `.impl`.

The high-level `.impl` authoring layer depends on
`isaacsim.core.experimental.prims`. In the captured Radeon run that dependency
failed after `isaacsim.core.experimental.primdata` could not load because
`libcuda.so.1` was absent.

The official sensor extension nevertheless contains a separate C++ Carbonite
backend and a separate `_physics_sensors` pybind module. Its extension startup
acquires five interfaces from the binding:

- IImuSensor
- IContactSensor
- IEffortSensor
- IJointStateSensor
- IRaycastSensor

## Important limitation

The official build currently calls `add_cuda_dependencies()` for the native
physics-sensor plugin. This means a direct-binding bypass is **not assumed to be
CUDA-free**. v14 measures the installed binaries instead of guessing.

## v14 diagnostic gates

Static:

```fish
python3 scripts/audit-native-sensor-backend.py     $ISAAC > results/native-sensor-backend-v14.json
```

Runtime, no RX 7800 XT required:

```fish
./scripts/run-native-sensor-binding.sh     $ISAAC results/native-sensor-binding-v14.log

python3 scripts/classify-first-failure.py     results/native-sensor-binding-v14.log
```

`PASS_NATIVE_SENSOR_INTERFACE_LOAD` proves only that the binding/backend can be
loaded and the five Carbonite interfaces can be acquired. It does **not** prove
functional sensor readings: the sensor implementations still consume
`IPrimDataReader` / `IPrimDataReaderManager`. v14 therefore tests the custom CPU
provider separately and targets official static Raycast first.

If it fails specifically because the native sensor plugin has a hard
`libcuda.so.1` dependency, the supported fallback remains `omni.physx` scene
queries plus our lightweight sensor layer; do not add a CUDA shim merely to
make these wrappers import.

## Pinned-source CUDA-use audit

After `prepare-provider-source.sh`, run:

```fish
python3 scripts/audit-pinned-sensor-source.py \
    $ISAAC_SOURCE_ROOT > results/pinned-sensor-source-v14.json
```

This scans the **6.0.1-pinned plugin source itself** for `.cu/.cuh`, CUDA includes, and common CUDA runtime/driver calls, separately from the Premake `add_cuda_dependencies()` call. `cpu_only_rebuild_candidate=true` is deliberately only a source-level heuristic, not a claim that a rebuilt backend will link/load.
