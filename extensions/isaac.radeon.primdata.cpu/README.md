# isaac.radeon.primdata.cpu

Experimental provider for the public `IPrimDataReader` / `IPrimDataReaderManager`
provider hook exposed by `isaacsim.core.experimental.prims`.

v0 intentionally supports only a narrow CPU contract:

- `IXformDataView`: world pose and `getPrimWorldTransform`
- `IRigidBodyDataView`: same transform path; velocities currently unavailable
  (null / count 0)
- CPU buffer device ordinal: `-1`
- exact path lists only; regex expansion is not implemented

Explicitly unsupported in v0:

- articulation views
- contact reports
- GPU/device buffers
- Newton callback setup
- runtime rigid-body velocity data

This is enough to test the provider-switch contract and is aimed first at the
official Raycast sensor path, whose renderer-independent ray intersection is
performed by `IPhysicsSceneQuery`. Ray time offsets should remain empty until
velocity support is implemented.

This extension is not a replacement for the stock primdata provider yet.

## Buffer size semantics

`getBufferSize()` intentionally returns the allocation **element count**, matching
Isaac Sim 6.0.1 stock primdata and its Python tests. This differs from an older
interface comment that describes the value as a byte size.
