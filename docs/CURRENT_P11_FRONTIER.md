# Current P11 frontier — isolated normal-map material semantics

Updated 2026-12-08. Native 2048×2048 dynamic Storm shadow maps, tangent-space normal maps, PBR materials, UV textures, and studio DomeLight IBL are now verified on `main` via `scripts/run-radeon-visual-fidelity.sh` (`compat/pxr-storm-shadow-shim.cpp`). Historical P11 milestone notes remain below for reference.

## Merged visual evidence

P11 already has real RX 7800 XT / RADV / Hydra Storm framebuffer evidence for:

1. USD geometry/transforms and `displayColor`;
2. real viewport PNG capture;
3. file-backed UV texture through `UsdPrimvarReader_float2 -> UsdUVTexture -> UsdPreviewSurface`;
4. authored scene backdrop independently visible from the file texture;
5. file-backed LDR lat-long DomeLight illumination;
6. DomeLight camera-background behavior measured separately from illumination.

Latest merged Dome receipt:

```text
qualified head: 91d3e7d2d93f2eb28dba1d8ecf23074692306d81
merge: f6538cce12fdb95a3e82c8b3b721d50fd3b388f3
run: 33720514898
job: 100538517948 SUCCESS
artifact: 9880052655
sha256: 70a3aef2af3ce70f25e4310b33bf0fe0a34d68417af50108647b81ea899d4fca
receipt: docs/research/P11_DOME_SEPARATION_HARDWARE_RESULT_2026-09-03.md
```

Dome claim remains bounded:

```text
P11_DOME_ILLUMINATION=OBSERVED
P11_DOME_CAMERA_BACKGROUND=OBSERVED
hdr_dynamic_range_proven=false
real_hdri_asset_proven=false
```

## Current decision-changing source

```text
Superseded by `scripts/run-radeon-visual-fidelity.sh` on `main` (normal-map relief + native dynamic cast shadows verified on RX 7800 XT)
branch: feat/p11-normal-map-gate-20260903
head: a1ad6fe4d28be868fb404c946db6368796d579b4
status: preserved on remote branch
priority: after P22 current frontier
changed files: 10
```

The ten-file diff is the normal-map gate plus its evidence tooling: workflow, preparation receipt, probe, independent classifier, artifact validator, shared static checker, runner, and three unit-test groups.

The workflow remains `workflow_dispatch`-only while private-repo GitHub-hosted jobs fail before step 1. Re-enable the affected-only pull-request trigger only after P22's authoritative minimal Hosted recovery job actually starts a repository step.

Latest P22 Hosted recovery observation remains:

```text
run: 33717154493
relay-unit latest job observed: 100725831574
head: 6dc0f564ef52debad145f54ee49038d6eac2aa9f
conclusion: FAILURE
steps: null
logs: unavailable
```

This does not invalidate #57 source.

## Paired control

Exactly one material semantic changes:

```text
same mesh / UVs / camera / base color / roughness / metallic / DistantLight

A: file-backed flat tangent-space normal control
B: file-backed deterministic patterned tangent-space normal control
```

Normal graph:

```text
UsdPrimvarReader_float2
-> UsdUVTexture
   sourceColorSpace=raw
   scale=(2,2,2,1)
   bias=(-1,-1,-1,0)
-> UsdPreviewSurface.inputs:normal
```

DomeLight is deliberately excluded because its qualified camera-background behavior would contaminate a non-black silhouette mask. The gate uses the previously qualified camera-invisible DistantLight control and no authored backdrop.

Required isolation:

```text
directional_light_control=true
background_dark_control=true
viewport_active=true
```

Positive effect requires:

```text
normal_region_mean_abs_rgb_delta >= 3.0
subject_mask_iou >= 0.98
P11_NORMAL_MAP_EFFECT=OBSERVED
```

A complete measurement with no qualifying effect is exactly:

```text
NEGATIVE_P11_NORMAL_MAP_EFFECT_NOT_OBSERVED
```

and does not authorize progression to roughness.

## Three-layer evidence chain

### 1. Canonical real probe

Produces the bounded raw PASS / NEGATIVE / FAIL receipt plus framebuffer/control metadata.

### 2. Independent classifier

Fails closed on malformed or contradictory evidence. It independently checks strict JSON/schema shape, exact booleans/integers, capture dimensions/non-uniformity, distinct paths, finite metrics, effect-threshold consistency, embedded classification consistency, and claim-boundary false values.

Invalid evidence is:

```text
FAIL_P11_NORMAL_MAP_EVIDENCE
normal_map_result=UNRESOLVED
```

not a typed negative.

### 3. Independent artifact-integrity validator

Validates raw receipt/classifier/artifact agreement without promoting the render claim:

```text
viewport_active exact true
raw classification == classifier classification
classifier result mapping consistent
four expected PNGs present/non-empty
PNG signature/chunks/CRC/dimensions/non-uniformity independently valid
receipt framebuffer path/bytes match actual files
flat/pattern normal controls byte-distinct
PASS effect -> paired framebuffer bytes distinct
```

It always keeps:

```text
authority_promoted=false
hardware_claim_promoted=false
normal_map_effect_promoted=false
```

## Typed runner state machine

The real probe uses `rc=3` for a complete typed NEGATIVE. Runner outcome:

```text
probe rc == classifier rc
artifact validator rc == 0

0 -> PASS
3 -> typed NEGATIVE
2 -> evidence FAIL
other probe rc / mismatch -> evidence FAIL
```

A pure fake-process unit exercises this shell state machine, including `3 -> 3 -> 0` preservation.

## Shared qualification

Pure syntax/unit/source-contract checks are centralized in:

```text
scripts/check-p11-normal-map-static.sh
```

Hosted static and exact-source hardware preflight use the same checker. Self-hosted preflight does not replace GitHub-hosted qualification authority. The hardware workflow records exact source/run provenance plus a SHA256 manifest and verifies it before positive promotion.

## Next action

P22 remains first priority. Once a P22 minimal Hosted recovery job actually starts a step:

```text
1. finish the P22 decision-changing frontier;
2. restore affected-only PR trigger for #57;
3. qualify exact #57 head a1ad6fe4... with Hosted static/unit checks;
4. only if GREEN, execute RX 7800 XT paired framebuffer hardware gate;
5. inspect classifier receipt, artifact-integrity receipt, and PNGs directly;
6. only if positive evidence closes, seal normal-map semantics and move to roughness;
7. if NEGATIVE or FAIL, preserve it and investigate only the first boundary.
```

## Claims still forbidden

Until real normal-map hardware closes, do not claim normal-map runtime semantics, HDR/OpenEXR dynamic range, representative HDRI behavior, roughness/metallic/opacity semantics, representative real Isaac visual-fidelity closure, or RTX renderer parity.
