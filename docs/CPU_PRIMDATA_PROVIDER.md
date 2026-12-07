# CPU IPrimDataReader provider v0

## Why this is the preferred hook

`isaacsim.core.experimental.prims` exposes a configurable setting:

`/exts/isaacsim.core.experimental.prims/prim_data_reader_provider_extension`

The stock value is `isaacsim.core.experimental.primdata`, but the prims
extension reads this setting at startup, enables the configured provider, and
then acquires `IPrimDataReader`.

Therefore a Radeon/CPU provider can be implemented as a separate extension
without modifying the stock prims extension.

## v0 scope

Implemented:
- CPU-only device ordinal `-1`
- world position/orientation from USD
- `getPrimWorldTransform`
- Xform views
- Rigid-body views with transform support
- buffer allocation contract sufficient for bring-up

Not implemented:
- live rigid-body velocities
- articulation data
- contact reports
- GPU buffers
- regex path expansion

The first functional target is the official Raycast backend with
`rayTimeOffsets=[]`. The official Raycast implementation performs the actual
intersection through `IPhysicsSceneQuery`; it only needs the primdata reader
for transform/rigid-body state.

This is a compatibility experiment, not yet a full replacement for stock
`isaacsim.core.experimental.primdata`.

## Functional Raycast gate

After the provider builds/imports, `run-cpu-provider-raycast.sh` authors a
kinematic sensor body at the origin and a 2 m cube centered at x=5. A single
+x ray should hit the near face at approximately 4 m. The probe requires a
valid official `IRaycastSensor` reading and `abs(depth - 4.0) <= 0.25`.

## Pinned source fallback for Isaac-specific headers

The provider targets official Isaac Sim 6.0.1 source commit
`987015050efebfd0cd5d3736ae47fffe5adee308`. If the standalone installation does not contain
`IPrimDataReader*.h`, use:

```fish
./scripts/prepare-provider-source.sh
set -x ISAAC_SOURCE_ROOT $PWD/_deps/isaacsim-source-6.0.1
./scripts/probe-provider-sdk.sh $ISAAC $ISAAC_SOURCE_ROOT
```

The Carbonite `carb/PluginUtils.h` header is still expected from the installed
Kit/SDK; this project does not vendor NVIDIA proprietary Carbonite headers.
