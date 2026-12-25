// Copyright 2026 isaac-radeon-bridge contributors
// SPDX-License-Identifier: Apache-2.0
//
// Shared GPU scene descriptors for the Radeon Path Tracer compute stages.
// Included via `#extension GL_GOOGLE_include_directive : require`.
//
// PURE STRUCT DEFINITIONS ONLY: no `layout(binding=..)` buffers, no push
// constants, no I/O variables. Every stage declares its own `layout(std430,
// binding = N)` block with the same struct type because binding numbers differ
// between the megakernel, the wavefront stages and the denoisers.

#ifndef ISAAC_RADEON_INCLUDE_COMMON_STRUCTS_GLSL
#define ISAAC_RADEON_INCLUDE_COMMON_STRUCTS_GLSL

// 3x4 normal + 3x4 model + 3x4 previous-model rows, packed as vec4 rows (std430-safe)
struct InstanceData {
    uint indexOffset;
    uint vertexOffset;
    uint materialId;
    uint flags;
    vec4 normalRow0;
    vec4 normalRow1;
    vec4 normalRow2;
    vec4 modelRow0;
    vec4 modelRow1;
    vec4 modelRow2;
    vec4 prevModelRow0;
    vec4 prevModelRow1;
    vec4 prevModelRow2;
};

struct MaterialData {
    vec4 albedoMetallic;
    vec4 roughnessIorTrans;
    vec4 emissiveStrength;
    vec4 glassTintPad;
    ivec4 texIds;
    int opacityTexId;
    float opacityConst;
    float opacityThreshold;
    uint opacityFlags;
    vec4 uvXform[10];
    vec4 coatParams;
    vec4 anisoParams;
    vec4 sssColorWeight;
    vec4 sheenColorRough;
    ivec4 extraTexIds;
    vec4 extraParams;
};

struct LightData {
    vec4 posDirType;
    vec4 colorIntensity;
    vec4 sizeParams;
    vec4 rightVec;
    vec4 upVec;
};

#endif // ISAAC_RADEON_INCLUDE_COMMON_STRUCTS_GLSL
