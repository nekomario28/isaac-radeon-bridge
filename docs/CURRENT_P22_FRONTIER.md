# Current P22 frontier — repaired FD alias / Hosted requalification blocked

Updated 2026-12-08. P22 local Linux Vulkan external-memory, DMA-BUF/DRM timeline loan, and same-allocation OPAQUE_FD↔DMA_BUF parity primitives are verified on `main`; two-process ROS `rosidl::BufferBackend` endpoint matching remains open future work.

## Authority

```text
P18 async loaned GPU LiDAR
-> P19 compaction
-> P20 external memory/timeline
-> P21 completion/deferred retirement/reacquire/reuse authority
-> P22 transport adaptation
```

P21 remains sole authority for allocation identity, READY/COMPLETE, cancellation, retirement, reacquire, and reuse. P22 must not create a second lifecycle/completion authority.

Pinned ROS:

```text
ros@sha256:812a4b6ab03877842545398d99cf15dc25a01ff8065e8c1e117cd3750c7ca5c8
rmw_fastrtps_cpp 9.5.2
```

## Decision-changing source

```text
Open future frontier (not yet merged to `main`)
branch: diag/p22-backend-endpoint-match-control
head: 6dc0f564ef52debad145f54ee49038d6eac2aa9f
status: closed diagnostic branch / not a direct main merge target
```

Last hardware-qualified parent:

```text
head: 109d204841af3fedd5f80786de57622ad179522b
run: 33653987688
hosted static: 100327807652 SUCCESS
self-hosted hardware: 100327882653 FAILURE
artifact: 9862490256
sha256: cab36a09f9c48f4d8eca99fdb7f8dea35b38647d8dea180c1cf9547346104935
```

Gate A reached the same-UID four-FD relay and first failed at `os.fstat(target) -> EBADF`; received source FDs `4,5,6,7` overlapped canonical targets `3,4,5,6`. #49 contains only the bounded stale-source cleanup repair plus overlap regression.

```text
P22_FD_RELAY_TRANSPORT_COPY_OWNERSHIP=CONSISTENT
P21_AUTHORITY_TRANSFERRED_TO_RELAY=false
HARDWARE_REQUALIFICATION_REQUIRED=true
```

## Hosted blocker

All five Hosted workflows attached to exact #49 head still stop before repository steps. Latest observations include:

```text
p22-buffer-descriptor-hosted      job 100528638643  steps=null  logs=null
p22-isaac-parent-synthetic static job 100528638892  steps=null  logs=null
p22-canonical-synthetic-hosted    job 100528638966  steps=null  logs=null
p22-backend-endpoint-match-hosted job 100528638025  steps=null  logs=null
p22-bwrap-fd-relay-hosted         job 100725831574  steps=[]    logs=null
```

Relay run remains:

```text
run: 33717154493
run metadata attempt: 8
head: 6dc0f564ef52debad145f54ee49038d6eac2aa9f
conclusion: FAILURE
```

A targeted rerun against a prior relay job returned 404 while the jobs endpoint later exposed `100725831574`. Do not infer a newer attempt number. The decision-changing fact remains:

```text
repository_steps_started=false
exact Hosted-controlled cause=unproven
```

Receipt:

```text
docs/research/GITHUB_HOSTED_PRESTART_RECHECK_2026-09-04.md
```

Stop additional Hosted recovery reruns until a meaningful external state change is observed.

## Next decision sequence

```text
1. wait for a meaningful Hosted-side state change;
2. when one minimal job actually starts a step, requalify exact #49 head on affected Hosted gates;
3. only if GREEN, execute self-hosted Gate A;
4. only if Gate A GREEN, execute Gate B;
5. preserve exact head/run/job/artifact/log;
6. seal exact Gate B evidence as mode=single-lease-gate-b;
7. on RED, fix only the first newly observed false transition.
```

## Gate B claim boundary

Current Gate B may prove:

```text
canonical P21 allocation
-> transport-only payload/sidecar/timeline FD copies
-> canonical ROS Buffer publish
-> receiver DMA-BUF/timeline import
-> UUID-matched P21VulkanConsumer acquire/submission
-> READY wait / COMPLETE signal
-> remote COMPLETE acknowledgment
-> canonical P21 reacquire / retirement empty
```

It deliberately does not re-read/checksum payload bytes:

```text
Gate B GREEN != payload byte/hash correctness newly proven by ROS
```

Zero producer payload readback plus zero steady-state `vkDeviceWaitIdle` is also not a general zero-copy proof.

## Post-GREEN preparation — non-authoritative

```text
branch: prep/p22-post-green-lifecycle-20260903
head: 6492e949f566bbe0d930e697bb3e7249230d8e4a
workflow: manual-only while Hosted pre-start is broken
```

Prepared mechanisms include strict receipt/handoff verification, bounded repeat/FD/crash evidence, deterministic evidence sealing, READY-safe P20-style GPU semantic summary, additive P21 sidecar observation, a separate ROS diagnostic target, isolated SPIR-V build reuse, exact one-lease qualification, and guarded post-GREEN source admission.

### Current admission rule

Evidence remains bound to the exact hardware-qualified Gate B source head. The current prep head may be a descendant containing prep-only commits.

Admission requires:

```text
qualified Gate B head is ancestor of current clean prep HEAD
exact one-lease Gate B classifier PASS
mode=single-lease-gate-b deterministic seal
positive run_id/job_id/artifact_id required at seal time
exact sealed log path/size/SHA256
exact bundle SHA256 and exact schema key set
log/bundle/evidence paths repo-rooted with no symlink components
P21 header/source + backend CMake git mode/type/blob OID == qualified head
working bytes of those three owner targets == qualified head
both source patchers dry-run clean
```

Direct individual patcher mutation is rejected. `--apply` requires the admission helper's scoped marker:

```text
ISAAC_RADEON_P22_POST_GREEN_GUARDED_APPLY=1
```

The helper injects that marker only for admitted apply subprocesses and restores the parent environment afterwards.

Caught patch-step failures are restored from byte snapshots, but this is deliberately **not** described as a crash-atomic transaction:

```text
source_apply_atomic=false
source_apply_exception_rollback=true   # on the admitted success path / caught patch failures
source_apply_crash_atomic=false
```

For an early failure before a fact is established, unresolved receipt fields remain `null` rather than being converted to false. This preserves `UNKNOWN != FALSE`.

Regression coverage includes prep-only descendant acceptance plus rejection of owner content drift, chmod/mode drift, symlink replacement, unrelated history, evidence-path aliases, unknown evidence schema fields, unguarded direct source apply, and overbroad rollback claims.

Newest hardening receipt:

```text
docs/research/P22_POST_GREEN_ADMISSION_HARDENING_2026-09-04.md
```

Earlier governing prep receipts remain:

```text
docs/research/P22_POST_GREEN_SALVAGE_MANIFEST_2026-09-03.md
docs/research/P22_POST_GREEN_EVIDENCE_HARDENING_ADDENDUM_2026-09-03.md
docs/research/P22_PAYLOAD_SEMANTIC_SUMMARY_PREP_ADDENDUM_2026-09-04.md
docs/research/P22_PAYLOAD_SUMMARY_BUILD_PREP_ADDENDUM_2026-09-04.md
docs/research/P22_PAYLOAD_SUMMARY_DIAGNOSTIC_PREP_ADDENDUM_2026-09-04.md
docs/research/P22_POST_GREEN_APPLY_GUARD_ADDENDUM_2026-09-04.md
docs/research/P22_POST_GREEN_APPLY_GUARD_CORRECTION_2026-09-04.md
```

The semantic-summary lane remains limited to:

```text
count / minRangeBits / checksum / sourceRayCount
```

Even a future GREEN proves only P20-style semantic parity, not byte-exact equality, cryptographic hash parity, or general end-to-end zero-copy.

All prep tooling remains non-authoritative:

```text
authority_promoted=false
hardware_claim_promoted=false
classification_promoted=false   # evidence seal only
```

No Hosted GREEN exists yet for the newest prep cut. Never wholesale merge/cherry-pick the prep branch; salvage only manifest/addendum-listed mechanisms after exact Gate A+B GREEN.

## Claims still forbidden

No current-head hardware evidence proves canonical RX 7800 XT ROS closure, P21 COMPLETE/reacquire through ROS, payload byte/hash correctness through ROS, GPU semantic-summary parity through ROS, end-to-end zero-copy, cross-host transport, crash-atomic source preparation, or P22 completion as a whole.
