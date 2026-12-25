// Copyright 2026 isaac-radeon-bridge contributors
// SPDX-License-Identifier: Apache-2.0
//
// Shared world-space spatiotemporal radiance hash-grid cache addressing for the
// Radeon Path Tracer stages (megakernel, wavefront shade/resolve, rc-resolve).
// Included via `#extension GL_GOOGLE_include_directive : require`.
//
// PURE CONSTANTS AND HASH FUNCTIONS ONLY: no `layout(binding=..)` buffers, no
// push constants, no I/O variables. The cache read/accum/tag blocks stay in each
// shader because their binding numbers differ.

#ifndef ISAAC_RADEON_INCLUDE_RADIANCE_CACHE_GLSL
#define ISAAC_RADEON_INCLUDE_RADIANCE_CACHE_GLSL

#include "include/pbr_ggx.glsl" // hashU32

const uint kRcTableMask  = 262143u; // 2^18 - 1 direct-mapped slots
const float kRcQ10Scale  = 1024.0;  // Q10 fixed-point radiance deposit scale
const vec3 kRcMaxRadiance = vec3(32.0);

// Multi-resolution camera-adaptive 3D spatial + 6-face normal hash for the radiance cache
void rcCellSlotTag(vec3 P, vec3 N, vec3 camPos, out uint outSlot, out uint outTag) {
    float camDist = length(P - camPos);
    uint lod = uint(clamp(int(floor(log2(max(camDist * 0.35, 1.0)))), 0, 7));
    float voxelSize = 0.12 * exp2(float(lod));
    // Shift slightly along surface normal + irrational phase so axis-aligned walls/floors
    // (z=0, x=2.9, etc.) NEVER straddle a voxel boundary across primary vs secondary hits!
    vec3 pShifted = P + N * (0.15 * voxelSize) + vec3(0.137, 0.271, 0.419) * voxelSize;
    ivec3 cell = ivec3(floor(pShifted / voxelSize));
    vec3 an = abs(N);
    uint nFace = (an.x >= an.y && an.x >= an.z)
        ? (N.x >= 0.0 ? 0u : 1u)
        : ((an.y >= an.z) ? (N.y >= 0.0 ? 2u : 3u) : (N.z >= 0.0 ? 4u : 5u));
    uint h1 = hashU32(uint(cell.x) * 73856093u ^ hashU32(uint(cell.y) * 19349663u ^ hashU32(uint(cell.z) * 83492791u)));
    uint h2 = hashU32(h1 ^ ((lod << 3u) | nFace));
    outSlot = h2 & kRcTableMask;
    uint tag = hashU32(h1 ^ (uint(cell.x) + uint(cell.y) * 31u + uint(cell.z) * 997u) ^ ((lod + 1u) * 2654435761u) ^ (nFace * 1597334677u));
    outTag = (tag == 0u) ? 1u : tag;
}

// Stochastic tangent-plane jittered cache addressing (NVIDIA SHaRC technique):
// eliminates discrete voxel grid lines when queried from smooth mirrors / chrome / glass!
void rcCellSlotTagJittered(vec3 P, vec3 N, vec3 camPos, float u1, float u2, out uint outSlot, out uint outTag) {
    float camDist = length(P - camPos);
    uint lod = uint(clamp(int(floor(log2(max(camDist * 0.35, 1.0)))), 0, 7));
    float voxelSize = 0.12 * exp2(float(lod));
    vec3 t, b;
    buildBasis(N, t, b);
    vec3 pJit = P + (t * (u1 - 0.5) + b * (u2 - 0.5)) * (0.85 * voxelSize);
    rcCellSlotTag(pJit, N, camPos, outSlot, outTag);
}

#endif // ISAAC_RADEON_INCLUDE_RADIANCE_CACHE_GLSL
