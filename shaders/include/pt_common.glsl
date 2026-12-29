// Copyright 2026 isaac-radeon-bridge contributors
// SPDX-License-Identifier: Apache-2.0
//
// Shared path-tracer types, constants, octahedral normal packing, Jacobian,
// cone attenuation, UV projection and normal-guard helpers.
// Included via `#extension GL_GOOGLE_include_directive : require`.
//
// PURE DEFINITIONS ONLY: no `layout(binding=..)` buffers, no push constants,
// no I/O variables.

#ifndef ISAAC_RADEON_INCLUDE_PT_COMMON_GLSL
#define ISAAC_RADEON_INCLUDE_PT_COMMON_GLSL

#include "common_structs.glsl"
#include "pbr_ggx.glsl"
#include "color_math.glsl"

const uint kRcTableMask = 262143u; // 2^18 - 1

// Multi-view atlas per-camera matrices (active when uCam.tileParams.w > 1u)
struct ViewCameraData {
    mat4 invView;
    mat4 invProj;
    mat4 viewProj;
    mat4 prevViewProj;
    vec4 prevCamPos;
};

uint packOctNormal(vec3 n) {
    float s = abs(n.x) + abs(n.y) + abs(n.z);
    vec2 p = (s > 1e-6) ? (n.xy / s) : vec2(0.0);
    if (n.z < 0.0) {
        vec2 o = vec2(1.0 - abs(p.y), 1.0 - abs(p.x));
        p = vec2(p.x >= 0.0 ? o.x : -o.x, p.y >= 0.0 ? o.y : -o.y);
    }
    return packSnorm2x16(clamp(p, vec2(-1.0), vec2(1.0)));
}

vec3 unpackOctNormal(uint packed) {
    vec2 f = unpackSnorm2x16(packed);
    vec3 n = vec3(f.x, f.y, 1.0 - abs(f.x) - abs(f.y));
    float t = max(-n.z, 0.0);
    n.x += (n.x >= 0.0) ? -t : t;
    n.y += (n.y >= 0.0) ? -t : t;
    float l = length(n);
    return (l > 1e-6) ? (n / l) : vec3(0.0, 0.0, 1.0);
}

float computeGiJacobian(vec3 x_src, vec3 x_dst, vec3 x_s, vec3 n_s) {
    vec3 d_src = x_src - x_s;
    vec3 d_dst = x_dst - x_s;
    float dist2_src = dot(d_src, d_src);
    float dist2_dst = dot(d_dst, d_dst);
    if (dist2_src < 1e-3 || dist2_dst < 1e-3) return 0.0;
    float cos_src = dot(n_s, d_src * inversesqrt(dist2_src));
    float cos_dst = dot(n_s, d_dst * inversesqrt(dist2_dst));
    if (cos_src <= 0.08 || cos_dst <= 0.08) return 0.0;
    float jac = (cos_dst / cos_src) * (dist2_src / dist2_dst);
    if (jac < 0.05 || jac > 10.0 || isnan(jac) || isinf(jac)) return 0.0;
    return clamp(jac, 0.1, 3.0);
}

vec2 boxProjectUv(vec3 pos, vec3 n) {
    vec3 an = abs(n);
    if (an.z >= an.x && an.z >= an.y) {
        return vec2(pos.x, pos.y);
    } else if (an.x >= an.y) {
        return vec2(pos.y, pos.z);
    } else {
        return vec2(pos.x, pos.z);
    }
}

float opacityMono(vec4 t, uint mode) {
    if (mode == 0u) return t.a;
    if (mode == 1u) return (t.r + t.g + t.b) * (1.0 / 3.0);
    if (mode == 2u) return dot(t.rgb, vec3(0.2126, 0.7152, 0.0722));
    return max(t.r, max(t.g, t.b));
}

float coneAttenuation(float cosOffAxis, float halfAngleRad, float softness, float focus) {
    float atten = 1.0;
    if (focus > 1e-4) {
        if (cosOffAxis <= 0.0) return 0.0;
        atten *= pow(cosOffAxis, min(focus, 128.0));
    }
    if (halfAngleRad <= 0.0 || halfAngleRad >= PI) return atten;
    float cosCut = cos(halfAngleRad);
    if (softness <= 1e-4) return atten * step(cosCut, cosOffAxis);
    float cosStart = cos(halfAngleRad * (1.0 - clamp(softness, 0.0, 1.0)));
    if (abs(cosStart - cosCut) < 1e-5) return atten * step(cosCut, cosOffAxis);
    return atten * smoothstep(cosCut, cosStart, cosOffAxis);
}

vec3 sampleCosineHemisphereU2(vec3 n, float u1, float u2) {
    float r = sqrt(clamp(u1, 0.0, 0.999999));
    float phi = 2.0 * PI * u2;
    vec3 t, b;
    buildBasis(n, t, b);
    return normalize(t * (r * cos(phi)) + b * (r * sin(phi)) + n * sqrt(max(0.0, 1.0 - u1)));
}

vec3 ensureValidReflection(vec3 Ng, vec3 V, vec3 N) {
    vec3 R = 2.0 * dot(N, V) * N - V;
    float threshold = min(0.9 * max(dot(Ng, V), 0.0), 0.02);
    if (dot(Ng, R) >= threshold) {
        return N;
    }
    vec3 Rtan = R - dot(R, Ng) * Ng;
    float rtLen2 = dot(Rtan, Rtan);
    vec3 Rsafe;
    if (rtLen2 > 1e-8) {
        float sinSafe = sqrt(max(1.0 - threshold * threshold, 0.0));
        Rsafe = normalize(Rtan * (sinSafe * inversesqrt(rtLen2)) + Ng * threshold);
    } else {
        Rsafe = Ng;
    }
    vec3 Nsafe = V + Rsafe;
    float nsLen = length(Nsafe);
    return (nsLen > 1e-6) ? (Nsafe / nsLen) : Ng;
}

#endif // ISAAC_RADEON_INCLUDE_PT_COMMON_GLSL
