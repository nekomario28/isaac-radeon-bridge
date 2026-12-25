// Copyright 2026 isaac-radeon-bridge contributors
// SPDX-License-Identifier: Apache-2.0
//
// Single source of truth for Split-NRD SVGF & Vulkan WMMA/ALU Neural Denoiser
// material classification, roughness-lobe filter caps, and chroma edge-stopping.
// Shared across radeon-pathtracer-denoise.comp, neural-wmma.comp, and neural-alu.comp
// so glass/mirror/chrome edge rules can never drift across backends.

#ifndef RADEON_PT_DENOISE_COMMON_GLSL
#define RADEON_PT_DENOISE_COMMON_GLSL

bool isGlassSurface(float specAlbAlpha) {
    return (specAlbAlpha < -0.5);
}

bool isMirrorSurface(bool isGlass, float rough) {
    return (!isGlass && rough < 0.025);
}

// Maximum A-Trous step size for the specular lobe:
//  - Clear/frosted optical glass: step <= 4 (or 8 for heavy frost), protected by glassChromaWeight()
//  - Perfect mirrors (r < 0.025): 0 (Pass-0 1px firefly clamp only, zero spatial blur)
//  - Polished metals / chrome (r < 0.085): tight step <= 2 (preserves crisp dark/bright reflection edges)
//  - Brushed metals & clearcoat floors (r < 0.18): step <= 4
//  - Mid/rough specular: widens smoothly to step 8..16
float maxSpecFilterStep(float rough, bool isGlass) {
    if (isGlass) {
        if (rough < 0.04) return 4.0;
        return (rough < 0.14) ? 4.0 : 8.0;
    }
    if (rough < 0.025) return 0.0;
    if (rough < 0.085) return 2.0;
    if (rough < 0.18) return 4.0;
    if (rough < 0.30) return 8.0;
    return 16.0;
}

float specNormalPower(float rough, bool isGlass) {
    return isGlass ? 16.0 : mix(96.0, 20.0, smoothstep(0.025, 0.45, rough));
}

// Preserves sharp specular highlights and color-refraction silhouettes inside optical glass
// while smoothly denoising noisy refracted diffuse GI interiors.
float glassChromaWeight(vec3 sCol, vec3 centerSpec, float centerLuma, float slope) {
    float glassChroma = length(sCol - centerSpec) / max(centerLuma + 0.18, 0.18);
    return exp(-glassChroma * slope);
}

float specEffectiveBlend(float blendFactor, float rough, bool isGlass) {
    return isGlass
        ? clamp(blendFactor, 0.0, 1.0)
        : clamp(blendFactor * smoothstep(0.022, 0.065, rough), 0.0, 1.0);
}

float neuralSpecScale(float rough, bool isGlass) {
    return isGlass ? 0.55 : smoothstep(0.035, 0.28, rough);
}

#endif // RADEON_PT_DENOISE_COMMON_GLSL
