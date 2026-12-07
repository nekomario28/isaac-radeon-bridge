# AGENTS.md

This repository is evidence-gated compatibility work on real Radeon/Isaac paths. Read this file before research, code or CI changes.

## Canonical reading order

1. `README.md`
2. `docs/CURRENT_STATUS.md`
3. `docs/README.md`
4. `scripts/README.md`
5. `docs/research/CI_PHASE_ROUTING.md`
6. the current active phase/gate documents and tests
7. the exact live PR/head/CI evidence for the work being changed

Historical phase documents remain evidence/reference, but the live repository state and current exact head determine what is active. Do not treat an old chat or stale README phase sentence as current authority when newer repository evidence exists.

## Priorities

`correctness > resource/lifetime safety > exact evidence > authority reuse > scope discipline > performance > feature count`

## Reuse-first rule

Before adding a backend, allocator, frame pool, state machine, lifetime mechanism, CI helper or compatibility shim:

- search this repository and the wider portfolio for the existing authority/implementation;
- search upstream repositories, specifications, papers and older prior art;
- record provenance/license constraints;
- prefer transport/adapter overlays around the canonical authority over duplicated state;
- implement only the missing delta.

A new phase must not duplicate a proven allocator/lifetime/state machine merely because it adds a new transport or backend.

## Backend portability boundary

A compatibility shim may normalize a bounded API spelling or calling convention, but it must not fabricate backend capability or erase backend/device/transport identity.

- Keep CUDA, HIP/ROCm, Vulkan and CPU identities explicit at admission and evidence boundaries.
- If a backend-specific optimization or instruction has no valid equivalent, use an explicitly valid semantics-preserving fallback or fail closed; do not emulate success with an unproven alias.
- Cross-compilation overrides are build intent, not proof of the physically visible runtime device. Prefer current runtime/device identity when a physical claim depends on it.
- Do not add a shared ROCm/toolchain abstraction until a concrete local build boundary requires it and the helper beats the simpler project-native mechanism.
- Preserve the canonical allocator/lifetime/transport authority when adding a new backend; portability is not permission to create a second owner.

## CI/validation authority

`ci/phase-impact.json` and `docs/research/CI_PHASE_ROUTING.md` define the impact-based hardware routing model.

- During normal PR iteration run only affected phase gates/dependency closure.
- **Batch validation by logical dependency group, not by edit.** Before executing tests, reason from the changed authority/files and dependency graph, collect all changes that share the same affected closure into one coherent batch, then run one aggregate affected validation for that batch. Do not run a test after every small edit, file, or commit.
- Prefer source inspection, type/contract reasoning, and existing immutable evidence while assembling a batch. Execute an intermediate validation only when it can change the next implementation decision, when a risky assumption cannot be resolved statically, or when the batch has reached a coherent boundary.
- After a batch failure, repair the concrete first failure and rerun that same aggregate group; do not fan out into many nearby probes unless the aggregate result is insufficient to identify the boundary.
- If multiple checks prove the same claim on the same immutable head, keep the smallest authoritative aggregate check and avoid redundant reruns. Hardware/runtime tests are especially expensive and should normally be one run per affected logical group plus, when required, one final exact-head regression.
- An unclassified runtime/shared change widens conservatively.
- Docs/Markdown-only changes do not require historical hardware gates unless a local contract explicitly says otherwise.
- Stop at the first concrete failure; do not queue later phases after an earlier required gate fails.
- Final runtime/shared candidates use the explicit exact-head final regression contract, once after the candidate is stable rather than repeatedly during implementation.
- Never weaken a classifier threshold, resource guard, timeout, invariant or phase gate merely to obtain green.
- Treat each preflight as a named evidence tier. A disk/GPU/runtime/import preflight proves only what it actually checks; target execution is admitted only when the target's required dependency/import/toolchain closure is present. Failure before the target assertion because that stronger closure is absent is environment-blocked / NOT RUN, not product RED.
- A semantic failure classifier is authoritative only when it receives all decision-relevant channels: exit status plus relevant stdout/stderr and any artifacts/logs used by the local contract. If a required channel was omitted, supersede the classification rather than treating it as product evidence.
- For compatibility, packaging or runtime-policy claims, close the evidence chain from prose to the canonical authority/config file, exact diff and exact validation command. A green bypass path does not prove an unchanged authority file implements the prose claim.

## Hardware/evidence rules

- A zero exit code is not sufficient when a phase has a structured evidence classifier.
- Bind evidence to exact source SHA, runner/device identity and phase-specific artifact/result metadata.
- Hardware evidence from an older relevant head does not prove a newer relevant head.
- Simulation/static evidence never silently becomes real-device evidence.
- Record what a parity/benchmark gate proves and what remains unproven.
- Prefer bounded physical experiments with exact-SHA inputs, writable temporary state fenced under the runner-owned temp root, explicit allowed/forbidden authority, structured proved/not-proved claims, and exact cleanup. Ambient runner state must not silently become an unrecorded scientific input.

## Resource/lifetime rules

Resource lifetime has one canonical authority. Extensions should reuse it and add only the new semantic boundary. Failure/cancellation paths must return the existing authority to a valid reusable state before a new phase is considered green.

Do not add steady-state global synchronization or host readback without measuring and justifying it.

## Agent/write freshness

Before consequential mutation, refresh current branch/head/PR state. If a plan was formed against an older head, revalidate the affected scope before applying it.

Parallel work must have explicit non-overlapping authority or be serialized; process liveness alone is not proof of write authority.

## Research record

Material cross-domain research, reuse decisions and rejected alternatives belong in `docs/research/`. A new dependency/mechanism should survive comparison with the immediately simpler existing configuration.

## Shared portfolio policy

Cross-project agent/development-engineering research and adoption decisions are maintained in `nekomario28/project-incubator`. This repository remains authoritative for Radeon/Isaac phase semantics, device evidence and CI dependency closure.
