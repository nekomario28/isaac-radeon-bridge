// Copyright 2026 isaac-radeon-bridge contributors
// SPDX-License-Identifier: Apache-2.0
//
// Shared color, luminance and tone-mapping helpers for the Radeon Path Tracer
// post-processing stages (post-FX, TAAU, neural denoisers, wavefront resolve).
// Included via `#extension GL_GOOGLE_include_directive : require`.
//
// PURE FUNCTIONS ONLY: no `layout(binding=..)` buffers, no push constants, no
// I/O variables.
//
// sanitizeHdr  : NaN/Inf -> 0, clamp to FP16 max (65504)
// luma         : Rec.709 luminance (linear HDR)
// acesToneMap  : Narkowicz ACES filmic curve on sanitized HDR input
// linearToSrgb / srgbToLinear : exact sRGB transfer functions
// srgbLuma     : Rec.601 luma on display-encoded values

#ifndef ISAAC_RADEON_INCLUDE_COLOR_MATH_GLSL
#define ISAAC_RADEON_INCLUDE_COLOR_MATH_GLSL

vec3 sanitizeHdr(vec3 x) {
    return vec3(
        (isnan(x.r) || isinf(x.r)) ? 0.0 : clamp(x.r, 0.0, 65504.0),
        (isnan(x.g) || isinf(x.g)) ? 0.0 : clamp(x.g, 0.0, 65504.0),
        (isnan(x.b) || isinf(x.b)) ? 0.0 : clamp(x.b, 0.0, 65504.0));
}

float luma(vec3 c) {
    return dot(c, vec3(0.2126, 0.7152, 0.0722));
}

vec3 acesToneMap(vec3 x) {
    x = sanitizeHdr(x);
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

vec3 linearToSrgb(vec3 c) {
    vec3 lo = c * 12.92;
    vec3 hi = 1.055 * pow(max(c, vec3(0.0)), vec3(1.0 / 2.4)) - 0.055;
    return mix(lo, hi, greaterThan(c, vec3(0.0031308)));
}

vec3 srgbToLinear(vec3 s) {
    vec3 lo = s * (1.0 / 12.92);
    vec3 hi = pow(max((s + 0.055) / 1.055, vec3(0.0)), vec3(2.4));
    return mix(lo, hi, greaterThan(s, vec3(0.04045)));
}

float srgbLuma(vec3 s) {
    return dot(s, vec3(0.299, 0.587, 0.114));
}

#endif // ISAAC_RADEON_INCLUDE_COLOR_MATH_GLSL
