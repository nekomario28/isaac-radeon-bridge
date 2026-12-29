// Copyright 2026 isaac-radeon-bridge contributors
// SPDX-License-Identifier: Apache-2.0
//
// Shared structs and pure math helpers for native Vulkan compute tile-based
// 3D Gaussian Splatting (3DGS) hybrid compositing alongside USD path tracing.
// PURE FUNCTIONS ONLY: no `layout(binding=...)`, no push constants, no I/O.

#ifndef ISAAC_RADEON_INCLUDE_GAUSSIAN_SPLAT_GLSL
#define ISAAC_RADEON_INCLUDE_GAUSSIAN_SPLAT_GLSL

#include "color_math.glsl"

// 64 bytes per Gaussian (matches `GpuGaussianData` & `RptGaussianDesc`)
// colorPad.w stores float(group_id): 0 = static background, >= 1 = dynamic rigid body.
struct GaussianData {
    vec4 posOpacity; // xyz = world/local position, w = opacity [0..1]
    vec4 quatXyzw;   // unit quaternion (x, y, z, w)
    vec4 scaleSh;    // xyz = positive scales, w = sh_degree (0 or 1)
    vec4 colorPad;   // rgb = linear base color (DC / SH0), w = float(group_id)
};

// 32 bytes per rigid-body dynamic 3DGS group transform
struct GaussianGroupXform {
    vec4 posScale;   // xyz = world position, w = uniform scale
    vec4 quatXyzw;   // unit quaternion (x, y, z, w)
};

// 48 bytes per projected screen-space splat
struct ProjectedSplat {
    vec4 xyDepthOp;    // xy = center pixel, z = cam distance, w = opacity (<=0 means culled)
    vec4 conicTileMin; // xyz = inverse 2D covariance conic (a, b, c), w = packed (txMin | (tyMin << 16))
    vec4 rgbTileMax;   // rgb = linear SH-evaluated color, w = packed (txMax | (tyMax << 16))
};

mat3 gsQuatToMat3(vec4 q) {
    float n2 = dot(q, q);
    if (n2 < 1e-12) {
        return mat3(1.0);
    }
    q *= inversesqrt(n2);
    float x = q.x, y = q.y, z = q.z, w = q.w;
    float xx = x * x, yy = y * y, zz = z * z;
    float xy = x * y, xz = x * z, yz = y * z;
    float wx = w * x, wy = w * y, wz = w * z;
    // Columns are local X, Y, Z axes in world space
    return mat3(
        vec3(1.0 - 2.0 * (yy + zz), 2.0 * (xy + wz),       2.0 * (xz - wy)),
        vec3(2.0 * (xy - wz),       1.0 - 2.0 * (xx + zz), 2.0 * (yz + wx)),
        vec3(2.0 * (xz + wy),       2.0 * (yz - wx),       1.0 - 2.0 * (xx + yy))
    );
}

// Exact Inria SH1 evaluation in sRGB space, returned as clamped linear RGB
vec3 gsEvalColor(
    vec3 baseLinearRgb,
    float shDegree,
    vec3 viewDir,
    vec3 sh1Y,
    vec3 sh1Z,
    vec3 sh1X,
    bool hasSh1) {
    if (shDegree < 0.5 || !hasSh1) {
        return max(baseLinearRgb, vec3(0.0));
    }
    const float C1 = 0.4886025119029199;
    vec3 delta = C1 * (-viewDir.y * sh1Y + viewDir.z * sh1Z - viewDir.x * sh1X);
    vec3 baseSrgb = linearToSrgb(clamp(baseLinearRgb, vec3(0.0), vec3(1.0)));
    return srgbToLinear(max(baseSrgb + delta, vec3(0.0)));
}

// Exact analytical quadratic inverse of Narkowicz ACES filmic tone-mapping
vec3 invAcesToneMap(vec3 y) {
    y = clamp(y, vec3(0.0), vec3(0.998));
    vec3 A = max(vec3(2.51) - 2.43 * y, vec3(1e-4));
    vec3 B = 0.59 * y - vec3(0.03);
    vec3 C = 0.14 * y;
    return max((B + sqrt(max(B * B + 4.0 * A * C, vec3(0.0)))) / (2.0 * A), vec3(0.0));
}

#endif // ISAAC_RADEON_INCLUDE_GAUSSIAN_SPLAT_GLSL
