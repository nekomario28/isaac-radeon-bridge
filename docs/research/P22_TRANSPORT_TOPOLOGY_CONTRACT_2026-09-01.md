# P22 transport topology contract — 2026-09-01

## Purpose

P22 selects transport according to the observed endpoint topology. It must not pretend one mechanism works for both same-host and cross-host communication, and it must preserve P21 as the sole allocation/lifetime/completion authority.

## Route classes

### `LOCAL_HANDLE`

Same-host Linux route for a receiver that can import the producer's supported external Vulkan objects.

The ROS/DDS path carries a bounded descriptor and transfer identity. The actual local external objects remain outside the serialized application payload. A successful descriptor operation is not completion; canonical P21 READY/COMPLETE and reuse rules remain unchanged.

### `NETWORK_PAYLOAD`

Cross-host route, or fallback when local object import is not valid.

This route uses the serialization/staging required by the selected ROS/RMW/network implementation. It may copy. It must not be labelled zero-copy unless end-to-end evidence proves the payload stayed in the required memory domain.

### `COMPUTE_COMPAT`

Separate from transport. It describes how an observed Isaac/CUDA workload is realized on Radeon, for example through Vulkan, HIP/ROCm, bounded ZLUDA, or an explicit CPU fallback. Compute compatibility never proves transport zero-copy, and transport selection never erases compute-backend identity.

## Resolver inputs

Only explicit observations may change the route, such as:

```text
same_host
publisher_backend
subscriber_acceptable_backends
physical_device_identity
external_object_export_support
external_object_import_support
rmw_identity
message_buffer_capability
network_boundary
```

Missing decision-changing inputs produce `UNKNOWN` or an explicit fallback, never a fabricated accelerated route.

## Resolver output

Recommended typed result:

```text
TransportDecision {
  route: LOCAL_HANDLE | NETWORK_PAYLOAD | REFUSE | UNKNOWN,
  compute_route: NATIVE_VULKAN | NATIVE_HIP | ZLUDA | CPU_FALLBACK | NOT_APPLICABLE,
  reason,
  source_endpoint,
  destination_endpoint,
  rmw,
  backend,
  evidence_refs[]
}
```

Transport and compute are intentionally separate dimensions.

## Same-host qualification order

`LOCAL_HANDLE` is admitted only after these boundaries are green:

1. intended peer is visible in the ROS graph;
2. RMW endpoint compatibility is satisfied;
3. buffer-backend negotiation admits `vulkan-radeon`;
4. producer has a current canonical P21 lease;
5. producer can export the exact supported external objects;
6. receiver is confirmed to be on the same host;
7. target physical device can import those objects;
8. transfer identity is still current when handoff occurs.

The first non-green boundary is the authoritative first failure.

## Cross-host boundary

The current P22 local-handle mechanism is same-host only. Cross-host acceleration, if added later, must be a distinct route/backend with its own native semantics and physical evidence. It must not be represented as a same-host handle transfer.

## Copy-count evidence

A performance receipt records the selected route and every observed staging/copy boundary. A small DDS descriptor alone does not prove that the large payload stayed in place.

## Typed failure classes

```text
GRAPH_DISCOVERY_MISSING
ENDPOINT_INCOMPATIBLE
BACKEND_NEGOTIATION_REJECTED
LOCALITY_UNPROVEN
DEVICE_IDENTITY_MISMATCH
EXPORT_UNSUPPORTED
IMPORT_UNSUPPORTED
STALE_TRANSFER_IDENTITY
TRANSFER_FAILED
IMPORT_FAILED
CONSUME_FAILED
COMPLETION_FAILED
```

Later failures must not overwrite an earlier first-failure classification.

## Authority preservation

This resolver decides how data should be transported or realized. It does not own P21 slot lifecycle, READY/COMPLETE, allocation reuse, ROS graph truth, native RMW match state, physical Vulkan device truth, or application timestamp/frame/pose semantics.

Commonize the decision and evidence mechanism; preserve native owner truth and authority.