// Copyright 2026 isaac-radeon-bridge contributors
// SPDX-License-Identifier: Apache-2.0
//
// Shared scalar math constants, full-avalanche hash / PCG32 RNG and Cook-Torrance
// GGX sampling helpers for the Radeon Path Tracer compute stages.
// Included via `#extension GL_GOOGLE_include_directive : require`.
//
// PURE DEFINITIONS ONLY: no `layout(binding=..)` buffers, no push constants, no
// I/O variables. Bindings stay in each shader because every stage assigns its
// own binding numbers to the same logical buffers.

#ifndef ISAAC_RADEON_INCLUDE_PBR_GGX_GLSL
#define ISAAC_RADEON_INCLUDE_PBR_GGX_GLSL

const float PI = 3.14159265359;
const float INV_PI = 0.31830988618;
const float EPS = 1e-4;

// Full-avalanche integer hash (zero pixel collisions)
uint hashU32(uint v) {
    v ^= v >> 16u;
    v *= 0x7feb352du;
    v ^= v >> 15u;
    v *= 0x846ca68bu;
    v ^= v >> 16u;
    return v;
}

uint pcgNext(inout uint state) {
    state = state * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

float rand01(inout uint rng) {
    return float(pcgNext(rng)) * (1.0 / 4294967296.0);
}

// Branchless orthonormal basis around n (Duff et al.)
void buildBasis(vec3 n, out vec3 t, out vec3 b) {
    float s = (n.z >= 0.0) ? 1.0 : -1.0;
    float a = -1.0 / (s + n.z);
    float c = n.x * n.y * a;
    t = vec3(1.0 + s * n.x * n.x * a, s * c, -s * n.x);
    b = vec3(c, s + n.y * n.y * a, -n.y);
}

vec3 F_Schlick(float cosTheta, vec3 F0) {
    return F0 + (vec3(1.0) - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

float D_GGX(float NdotH, float alpha) {
    float a2 = alpha * alpha;
    float d = NdotH * NdotH * (a2 - 1.0) + 1.0;
    return a2 / max(PI * d * d, 1e-7);
}

float G1_GGX(float NdotX, float alpha) {
    float a2 = alpha * alpha;
    float denom = NdotX + sqrt(a2 + (1.0 - a2) * NdotX * NdotX);
    return (2.0 * NdotX) / max(denom, 1e-7);
}

vec3 sampleCosineHemisphere(vec3 N, inout uint rng) {
    float u1 = rand01(rng);
    float u2 = rand01(rng);
    float r = sqrt(u1);
    float phi = 2.0 * PI * u2;
    vec3 t, b;
    buildBasis(N, t, b);
    return normalize(t * (r * cos(phi)) + b * (r * sin(phi)) + N * sqrt(max(1.0 - u1, 0.0)));
}

vec3 sampleGGX_VNDF(vec3 N, vec3 V, float alpha, inout uint rng) {
    vec3 t, b;
    buildBasis(N, t, b);
    vec3 Ve = vec3(dot(V, t), dot(V, b), max(dot(V, N), 1e-4));
    vec3 Vh = normalize(vec3(alpha * Ve.x, alpha * Ve.y, Ve.z));
    float lensq = Vh.x * Vh.x + Vh.y * Vh.y;
    vec3 T1 = (lensq > 1e-7) ? (vec3(-Vh.y, Vh.x, 0.0) * inversesqrt(lensq)) : vec3(1.0, 0.0, 0.0);
    vec3 T2 = cross(Vh, T1);
    float r = sqrt(rand01(rng));
    float phi = 2.0 * PI * rand01(rng);
    float t1 = r * cos(phi);
    float t2 = r * sin(phi);
    float s = 0.5 * (1.0 + Vh.z);
    t2 = (1.0 - s) * sqrt(max(1.0 - t1 * t1, 0.0)) + s * t2;
    vec3 Nh = t1 * T1 + t2 * T2 + sqrt(max(0.0, 1.0 - t1 * t1 - t2 * t2)) * Vh;
    vec3 Ne = normalize(vec3(alpha * Nh.x, alpha * Nh.y, max(0.0, Nh.z)));
    return normalize(t * Ne.x + b * Ne.y + N * Ne.z);
}

#endif // ISAAC_RADEON_INCLUDE_PBR_GGX_GLSL
