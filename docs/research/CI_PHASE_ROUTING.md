# CI phase routing and exact-head final regression

Issue: #24

## Problem

The repository uses a single self-hosted Radeon runner, while P6 through P21 each have a real-device workflow. Triggering every historical workflow for every phase-local PR edit creates queue amplification without reducing useful uncertainty.

This change separates the normal development loop from the final merge-candidate proof:

- normal PR iteration: only hardware Gates that can be affected by the changed paths;
- final runtime/shared-contract candidate: one explicit P6-P21 exact-head regression;
- docs/static-only edits: GitHub-hosted static validation, no self-hosted hardware work.

No runtime Gate body, classifier threshold, disk/resource guard, Warp pin, Radeon selector, or heavy-runner safety mechanism is weakened by this routing change.

## Validation batching policy

The impact map is also the unit for deciding **when** to test. The efficient default is not edit -> test -> edit -> test. Instead:

1. derive the affected dependency closure before running anything expensive;
2. collect compatible fixes/refactors for that same closure into one coherent implementation batch;
3. use static/source reasoning while the batch is still being assembled;
4. run one aggregate affected validation when the batch reaches a decision boundary;
5. if RED, repair the first concrete failure and rerun that same group once; split into narrower probes only when the aggregate result cannot identify the failure;
6. after the candidate stabilizes, run the required exact-head final regression once, not after every intermediate commit.

A validation run is justified when its result can change the next decision, closes a claim that static reasoning cannot close, or satisfies an explicit release/hardware evidence contract. Merely having changed another nearby line is not by itself a reason to rerun. Existing evidence may be reused only when it is genuinely bound to unchanged relevant source/input identity.

Typical grouping examples:

- several ROS 2 CPU/RGB/depth edits that share one Radeon daily-use runtime closure -> one combined daily-use acceptance group;
- several P18-owned fixes that all propagate through P18-P21 -> one P18-P21 affected group rather than four test cycles per edit;
- docs-only policy updates -> one lightweight aggregate static/diff check, no hardware run;
- final runtime/shared release candidate -> one exact-head final regression after implementation is frozen.

This batching policy reduces test count without weakening semantic classifiers, real-device evidence requirements, or first-failure honesty.

## Prior art and GitHub semantics

Primary references:

- GitHub Actions workflow syntax, path filters: https://docs.github.com/en/actions/reference/workflows-and-actions/workflow-syntax#onpushpull_requestpull_request_targetpathspaths-ignore
- GitHub `GITHUB_TOKEN` behavior: https://docs.github.com/en/actions/concepts/security/github_token
- GitHub REST workflow dispatch endpoint: https://docs.github.com/en/rest/actions/workflows#create-a-workflow-dispatch-event
- GitHub reusable workflows: https://docs.github.com/en/actions/how-tos/reuse-automations/reuse-workflows

Relevant conclusions:

1. `pull_request.paths-ignore` is evaluated against the PR changed-file set. If every changed path is ignored, the hardware workflow is not created; if any path is not ignored, it runs.
2. `workflow_dispatch` is an explicit exception to the normal `GITHUB_TOKEN` recursion suppression rule, so an Actions workflow can intentionally dispatch another workflow with the repository token.
3. The workflow-dispatch REST endpoint accepts a workflow filename and a branch/tag `ref`, and requires Actions write permission.
4. Reusable workflows are a valid centralization mechanism, but converting all already-proven P6-P21 workflows to `workflow_call` would enlarge this infrastructure change and modify every workflow entry contract. Stage A therefore keeps their proven manual entry points and uses native path routing for PRs.

## Central impact model

`ci/phase-impact.json` is the source of truth used by routing tests and the standalone classifier.

The current dependency shape is intentionally asymmetric:

- P6-P12 are independent phase-local CPU/UI/device Gates.
- P13 is the Vulkan compute base.
- P14-P21 form the downstream Vulkan dependency chain.
- A P18-owned change therefore maps to P18, P19, P20, P21.
- A P21-owned change maps to P21 only.
- An unclassified non-static/shared path maps conservatively to every hardware phase.
- `docs/**` and Markdown are static-only.

The per-workflow `paths-ignore` lists are generated conceptually from the same `workflow_inputs` relation and are pinned against that map by `tests/test_ci_phase_routing.py`. This prevents one workflow from silently drifting away from the declared dependency closure.

## Python glob compatibility

The classifier is used as a local/static oracle, while GitHub itself evaluates the workflow globs. Python's `fnmatch` does not treat a leading `**/` as matching zero directory levels, so `README.md` would not match Python `**/*.md` even though the routing contract intends root Markdown to be static-only.

`ci_phase_impact.py` therefore checks both the literal pattern and, for a leading `**/`, the zero-directory form. The test suite explicitly pins both root `README.md` and nested Markdown as hardware-free changes.

## Normal PR routing

Each P6-P21 workflow retains:

- `pull_request` on `main`;
- `workflow_dispatch` for deliberate targeted/final execution;
- its existing per-phase concurrency group;
- its existing self-hosted Gate implementation and evidence persistence.

Only `paths-ignore` is added to the PR trigger. Examples:

- P21-only source/test change: P21 only.
- P20-owned change: P20 and P21.
- P18-owned change: P18-P21.
- P12-owned change: P12 only.
- `scripts/common-env.sh` or another unclassified runtime/shared path: P6-P21.
- docs/Markdown only: no hardware workflow.

A newer commit can therefore cancel an obsolete run only inside the same phase's existing concurrency group; it does not create unrelated historical phase jobs merely to cancel them.

## Required-check caveat

GitHub documents that a workflow skipped by path filtering can leave its associated required check pending. Therefore individual P6-P21 workflows must not all be configured as unconditional required branch-protection checks after this routing policy is adopted. The always-running GitHub-hosted static/routing validation should be used for ordinary PR CI policy; runtime/shared phase releases additionally require the explicit final-regression evidence described below.

The GitHub connector used during implementation does not expose repository branch-protection/ruleset reads, so this repository setting must be verified in the GitHub UI/API before relying on path-skipped checks for protected-branch merge enforcement.

## Exact-head final regression

`.github/workflows/ci-final-regression.yml` is manual-only and takes `expected_head_sha`.

The orchestrator:

1. refuses to start unless the selected workflow ref currently resolves to `expected_head_sha`;
2. creates a unique temporary branch `ci-final/<run>-<sha>` pointing at that immutable candidate commit;
3. dispatches P6, waits for its exact-SHA run to succeed, then P7, and so on through P21;
4. stops the chain at the first failed phase instead of queueing all sixteen jobs on the single self-hosted runner;
5. checks `.ci/p6/meta.json` through `.ci/p21/meta.json` from `ci-results` and requires every `source_sha` to equal the exact candidate SHA;
6. rejects any persisted classification that is not `PASS_*`;
7. writes `.ci/final/<sha>.json` with `PASS_FINAL_P6_P21_EXACT_HEAD`, per-phase run IDs, runner names, source SHAs, and classifications;
8. removes the temporary candidate branch even after failure.

The dispatcher also filters the discovered run by `event=workflow_dispatch`, temporary branch, and exact `head_sha`, so an older successful run cannot satisfy the final candidate.

Because `GITHUB_TOKEN`-originated `workflow_dispatch` events are explicitly allowed to create new workflow runs, this does not require a long-lived PAT. Orchestration jobs receive `actions: write`; the heavy phase workflows keep their existing permissions and execution logic.

## Why the final regression is sequential

The hardware fleet currently has one runner. Dispatching all P6-P21 runs at once would recreate the queue stampede that #24 is removing. Sequential dispatch has three useful properties:

- at most one final-regression hardware job is queued/running from the orchestrator;
- the first concrete failure is immediately the next debugging target;
- later phases are not executed after an earlier phase has already invalidated the candidate.

This costs no hardware parallelism because the current fleet cannot execute those jobs concurrently anyway.

## Validation contract

`tests/test_ci_phase_routing.py` pins:

- phase-local and dependency-closure examples;
- conservative shared-runtime routing;
- root and nested Markdown behavior;
- every P6-P21 workflow's `paths-ignore` contract against `phase-impact.json`;
- retention of both PR and manual entry points;
- manual-only, exact-head final regression;
- P6-P21 sequential dispatch coverage;
- dispatcher shell syntax and exact-head run filtering.

The normal GitHub-hosted static workflow runs these routing tests on pull requests. The #24 implementation PR itself changes all historical workflow routing blocks, so it is expected to receive one final broad hardware regression wave. After merge, a tiny P21-only test change is the direct acceptance probe: it must create P21 and must not create P6-P20 hardware runs.

## Deferred work

A full `workflow_call` conversion may still be useful if future phase workflows need substantial shared job definitions. It is deliberately not part of this change because it would alter the invocation contract of sixteen proven hardware Gates without being necessary to eliminate the current queue amplification.
