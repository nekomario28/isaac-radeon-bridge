// Copyright 2026 isaac-radeon-bridge contributors
// SPDX-License-Identifier: Apache-2.0
//
// Shared Advanced Surface BSDF helpers (Anisotropic GGX VNDF, Clearcoat,
// Charlie Microfiber Sheen, Dielectric Fresnel, and split Cook-Torrance BRDF).
// Included via `#extension GL_GOOGLE_include_directive : require`.
//
// PURE DEFINITIONS ONLY: no `layout(binding=..)` buffers, no push constants,
// no I/O variables.

#ifndef ISAAC_RADEON_INCLUDE_PT_BSDF_GLSL
#define ISAAC_RADEON_INCLUDE_PT_BSDF_GLSL

#include "pbr_ggx.glsl"

// Advanced Surface BSDF Parameters (Aniso GGX + Clearcoat + SSS + Sheen)
struct SurfaceBSDF {
    vec3 albedo;
    float metallic;
    float ax;
    float ay;
    vec3 T;
    vec3 B;
    float clearcoat;
    float coatAlpha;
    float coatF0;
    vec3 coatColor;
    float sssWeight;
    vec3 sssColor;
    float sssRadius;
    float sheenWeight;
    vec3 sheenColor;
    float sheenRough;
    float coatProb;
    float specProb;
};

float G_Smith(float NdotV, float NdotL, float alpha) {
    return G1_GGX(NdotV, alpha) * G1_GGX(NdotL, alpha);
}

float D_GGX_Aniso(vec3 H, vec3 N, vec3 T, vec3 B, float ax, float ay) {
    float NdotH = max(dot(N, H), 0.0);
    float TdotH = dot(T, H) / max(ax, 1e-4);
    float BdotH = dot(B, H) / max(ay, 1e-4);
    float d = TdotH * TdotH + BdotH * BdotH + NdotH * NdotH;
    return 1.0 / max(PI * ax * ay * d * d, 1e-7);
}

float G1_GGX_Aniso(vec3 W, vec3 N, vec3 T, vec3 B, float ax, float ay) {
    float NdotW = max(dot(N, W), 1e-5);
    float tx = dot(T, W) * ax;
    float by = dot(B, W) * ay;
    float lambda = 0.5 * (-1.0 + sqrt(1.0 + (tx * tx + by * by) / (NdotW * NdotW)));
    return 1.0 / (1.0 + lambda);
}

// Estevez & Kulla (2017) Charlie Microfiber Sheen NDF for cloth/velvet/elastomer
float D_Charlie(float NdotH, float sheenRough) {
    float invR = 1.0 / max(sheenRough * sheenRough, 0.02);
    float cos2h = NdotH * NdotH;
    float sin2h = max(1.0 - cos2h, 0.0078125);
    return (2.0 + invR) * pow(sin2h, invR * 0.5) / (2.0 * PI);
}

float misPowerHeuristic(float pdfA, float pdfB) {
    float a2 = pdfA * pdfA;
    float b2 = pdfB * pdfB;
    return a2 / max(a2 + b2, 1e-12);
}

float evalBrdfPdf(vec3 N, vec3 V, vec3 L, SurfaceBSDF bsdf) {
    float NdotL = max(dot(N, L), 0.0);
    float NdotV = max(dot(N, V), 1e-5);
    if (NdotL <= 0.0) return 0.0;
    vec3 H = normalize(V + L);
    float NdotH = max(dot(N, H), 0.0);
    float pdfSpec = (D_GGX_Aniso(H, N, bsdf.T, bsdf.B, bsdf.ax, bsdf.ay) *
                     G1_GGX_Aniso(V, N, bsdf.T, bsdf.B, bsdf.ax, bsdf.ay)) / max(4.0 * NdotV, 1e-6);
    float pdfCoat = (bsdf.coatProb > 0.0)
        ? ((D_GGX(NdotH, bsdf.coatAlpha) * G1_GGX(NdotV, bsdf.coatAlpha)) / max(4.0 * NdotV, 1e-6))
        : 0.0;
    float pdfDiff = NdotL * INV_PI;
    float diffProb = max(1.0 - bsdf.coatProb - bsdf.specProb, 0.0);
    return bsdf.coatProb * pdfCoat + bsdf.specProb * pdfSpec + diffProb * pdfDiff;
}

float F_Dielectric(float cosThetaI, float etaI, float etaT) {
    float sinThetaT2 = (etaI / etaT) * (etaI / etaT) * max(0.0, 1.0 - cosThetaI * cosThetaI);
    if (sinThetaT2 >= 1.0) return 1.0;
    float cosThetaT = sqrt(max(0.0, 1.0 - sinThetaT2));
    float rPar = ((etaT * cosThetaI) - (etaI * cosThetaT)) / max((etaT * cosThetaI) + (etaI * cosThetaT), 1e-6);
    float rPer = ((etaI * cosThetaI) - (etaT * cosThetaT)) / max((etaI * cosThetaI) + (etaT * cosThetaT), 1e-6);
    return clamp(0.5 * (rPar * rPar + rPer * rPer), 0.0, 1.0);
}

// Heitz (2018) Anisotropic GGX Visible Normal Distribution Function (VNDF) sampling
vec3 sampleGGX_Aniso_VNDF_U2(vec3 N, vec3 T, vec3 B, vec3 V, float ax, float ay, float u1, float u2) {
    vec3 Ve = vec3(dot(V, T), dot(V, B), max(dot(V, N), 1e-4));
    vec3 Vh = normalize(vec3(ax * Ve.x, ay * Ve.y, Ve.z));
    float lensq = Vh.x * Vh.x + Vh.y * Vh.y;
    vec3 T1 = (lensq > 1e-7) ? vec3(-Vh.y, Vh.x, 0.0) * inversesqrt(lensq) : vec3(1.0, 0.0, 0.0);
    vec3 T2 = cross(Vh, T1);

    float r = sqrt(clamp(u1, 0.0, 0.999999));
    float phi = 2.0 * PI * u2;
    float t1 = r * cos(phi);
    float t2 = r * sin(phi);
    float s = 0.5 * (1.0 + Vh.z);
    t2 = (1.0 - s) * sqrt(max(0.0, 1.0 - t1 * t1)) + s * t2;

    vec3 Nh = t1 * T1 + t2 * T2 + sqrt(max(0.0, 1.0 - t1 * t1 - t2 * t2)) * Vh;
    vec3 Ne = normalize(vec3(ax * Nh.x, ay * Nh.y, max(0.0, Nh.z)));
    return normalize(T * Ne.x + B * Ne.y + N * Ne.z);
}

vec3 sampleGGX_Aniso_VNDF(vec3 N, vec3 T, vec3 B, vec3 V, float ax, float ay, inout uint rng) {
    return sampleGGX_Aniso_VNDF_U2(N, T, B, V, ax, ay, rand01(rng), rand01(rng));
}

// Isotropic GGX VNDF wrapper (used for dielectric glass & clearcoat layer)
vec3 sampleGGX_VNDF_U2(vec3 N, vec3 V, float alpha, float u1, float u2) {
    vec3 t, b;
    buildBasis(N, t, b);
    return sampleGGX_Aniso_VNDF_U2(N, t, b, V, alpha, alpha, u1, u2);
}

void evalCookTorranceBRDFSplit(
    vec3 N, vec3 V, vec3 L, SurfaceBSDF bsdf,
    out vec3 outDiffIrrad, out vec3 outSpec) {
    outDiffIrrad = vec3(0.0);
    outSpec = vec3(0.0);
    float NdotL = max(dot(N, L), 0.0);
    float NdotV = max(dot(N, V), 1e-5);
    if (NdotL <= 0.0) return;
    vec3 hv = V + L;
    float hvLen = length(hv);
    if (hvLen < 1e-6) return;
    vec3 H = hv / hvLen;
    float NdotH = max(dot(N, H), 0.0);
    float VdotH = max(dot(V, H), 0.0);

    vec3 F0 = mix(vec3(0.04), bsdf.albedo, bsdf.metallic);
    vec3 F = F_Schlick(VdotH, F0);
    float D = D_GGX_Aniso(H, N, bsdf.T, bsdf.B, bsdf.ax, bsdf.ay);
    float G = G1_GGX_Aniso(V, N, bsdf.T, bsdf.B, bsdf.ax, bsdf.ay) *
              G1_GGX_Aniso(L, N, bsdf.T, bsdf.B, bsdf.ax, bsdf.ay);

    vec3 spec = (D * G * F) / max(4.0 * NdotV * NdotL, 1e-6);
    vec3 kd = (vec3(1.0) - F) * (1.0 - bsdf.metallic);
    float diffScale = (1.0 - bsdf.sssWeight * 0.55) * (1.0 - bsdf.sheenWeight * 0.25);
    vec3 diffIrrad = kd * INV_PI * diffScale;

    vec3 sheenRad = vec3(0.0);
    if (bsdf.sheenWeight > 1e-4) {
        float Dc = D_Charlie(NdotH, bsdf.sheenRough);
        float denom = max(4.0 * (NdotL + NdotV - NdotL * NdotV), 0.12);
        sheenRad = bsdf.sheenWeight * bsdf.sheenColor * (Dc / denom) * (1.0 - bsdf.metallic);
    }

    if (bsdf.clearcoat > 1e-4) {
        vec3 Fc = F_Schlick(VdotH, vec3(bsdf.coatF0)) * bsdf.clearcoat;
        float Dc = D_GGX(NdotH, bsdf.coatAlpha);
        float Gc = G_Smith(NdotV, NdotL, bsdf.coatAlpha);
        vec3 coatSpec = (Dc * Gc * Fc) / max(4.0 * NdotV * NdotL, 1e-6);
        vec3 coatAtten = mix(vec3(1.0), bsdf.coatColor * (vec3(1.0) - Fc), bsdf.clearcoat);
        diffIrrad *= coatAtten;
        sheenRad *= coatAtten;
        spec = spec * coatAtten + coatSpec;
    }

    if (bsdf.sheenWeight > 1e-4) {
        vec3 diffDenom = max(bsdf.albedo, vec3(0.05));
        diffIrrad = diffIrrad * (bsdf.albedo / diffDenom) + sheenRad / diffDenom;
    }
    outDiffIrrad = diffIrrad;
    outSpec = spec;
}

vec3 evalCookTorranceBRDF(vec3 N, vec3 V, vec3 L, SurfaceBSDF bsdf) {
    vec3 dIrr, sp;
    evalCookTorranceBRDFSplit(N, V, L, bsdf, dIrr, sp);
    vec3 diffAlb = (bsdf.sheenWeight > 1e-4) ? max(bsdf.albedo, vec3(0.05)) : bsdf.albedo;
    return dIrr * diffAlb + sp;
}

#endif // ISAAC_RADEON_INCLUDE_PT_BSDF_GLSL
