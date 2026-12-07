# Research-first integration policy

This policy applies to the whole `isaac-radeon-bridge` project.

## Default development order

Before implementing a new capability or substantial redesign:

1. **Inspect the current repository state and measured evidence.**
   - Identify the current proven gate, active backend boundary, open PRs, and the first real bottleneck.
   - Do not optimize a path whose failure or cost has not been measured.
2. **Search broadly before designing locally.**
   - Current upstream implementations and official specifications.
   - Older systems whose mechanisms have survived multiple generations.
   - Adjacent fields: graphics, kernels, networking, media, robotics middleware, storage, databases, HPC, real-time systems.
   - Papers when they contribute an algorithm, measurement method, or failure model rather than only terminology.
3. **Classify every candidate before reuse.**
   - Direct code reuse / dependency.
   - Small pattern or ABI reuse.
   - Measurement/test methodology reuse.
   - Concept only.
   - Reject, with the reason recorded.
4. **Prefer proven upstream pieces over local reinvention when the dependency cost is justified.**
   - Pin external source or tool revisions when reproducibility matters.
   - Record URL, exact revision, license, reused files, local modifications, and purpose in `third_party/manifest.lock` when source enters the build/runtime.
   - Preserve notices and licenses.
5. **Design around the reused mechanism before writing the local implementation.**
   - Keep compatibility boundaries narrow.
   - Avoid importing an entire framework when a stable primitive or ABI is enough.
   - Fail closed for unsupported semantics; do not fabricate device/API behavior.
6. **Implement the smallest measurable gate.**
   - Correctness first.
   - Performance is evidence until repeated measurements justify a threshold.
   - Separate runtime failure, timeout/unresolved state, and correctness failure.
7. **Run the real hardware/integration path and preserve evidence.**
   - Same-head regression gates when the change can affect older capabilities.
   - Persist structured classification and the measurements needed to reproduce the decision.
8. **Update the repository's canonical status and research notes.**
   - What was reused.
   - What was rejected.
   - What remains unproven.
   - What the next bottleneck is.

## Reuse rules

- Prefer official specifications and primary repositories for implementation contracts.
- Research repositories may inform architecture even when their code cannot be reused because of license, platform, or dependency constraints.
- Never copy code whose license/provenance has not been checked.
- Never pull CUDA-only infrastructure into the Radeon path merely because a NVIDIA project demonstrates a useful higher-level pattern; extract the transport/lifetime/scheduling concept instead.
- Do not add a dependency only to save a few lines of code. Add it when it removes a class of correctness, lifetime, allocator, synchronization, or maintenance bugs.
- Keep historical probes that are needed to reproduce compatibility decisions, but mark them as historical rather than presenting them as current APIs.

## Evidence rule

A new backend path is not considered proven because it initializes successfully. A gate should, where applicable, establish:

- exact target device/backend;
- real operation rather than capability presence;
- a trusted oracle or independent reference for correctness;
- explicit lifetime/synchronization behavior;
- bounded resource behavior under repetition;
- diagnostic evidence that identifies the first failure;
- regression compatibility with the previously proven path.

## Cross-project use

This workflow should also be used when ideas are brought in from the user's other projects. Reuse is preferred when an implementation already exists and its assumptions match; otherwise reuse its test harness, data model, failure classifier, or architecture rather than duplicating incompatible code.
