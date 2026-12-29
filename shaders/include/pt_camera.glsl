// Copyright 2026 isaac-radeon-bridge contributors
// SPDX-License-Identifier: Apache-2.0
//
// Camera ray generation: tent filter, thin-lens concentric disk DoF,
// perspective/orthographic projection, and OpenCV pinhole/fisheye distortion.
// Included from `radeon-pathtracer.comp` after descriptor bindings.

#ifndef ISAAC_RADEON_INCLUDE_PT_CAMERA_GLSL
#define ISAAC_RADEON_INCLUDE_PT_CAMERA_GLSL

// Exact inverse CDF of symmetric Tent pixel filter on [-1, 1] for crisp anti-aliased silhouettes
float tentFilter(float u) {
    float t = u * 2.0;
    return (t < 1.0) ? (sqrt(max(t, 0.0)) - 1.0) : (1.0 - sqrt(max(2.0 - t, 0.0)));
}

// Shirley-Chiu concentric unit disk sampling for physical thin-lens Depth of Field
vec2 sampleConcentricDisk(float u1, float u2) {
    float sx = 2.0 * u1 - 1.0;
    float sy = 2.0 * u2 - 1.0;
    if (abs(sx) < 1e-6 && abs(sy) < 1e-6) return vec2(0.0);
    float r, theta;
    if (abs(sx) > abs(sy)) {
        r = sx;
        theta = (PI * 0.25) * (sy / sx);
    } else {
        r = sy;
        theta = (PI * 0.5) - (PI * 0.25) * (sx / sy);
    }
    return vec2(r * cos(theta), r * sin(theta));
}

bool generateCameraRay(
    uint localX,
    uint localY,
    uint tileW,
    uint tileH,
    uint sampleIdx,
    float shiftX,
    float shiftY,
    bool isOrtho,
    bool useCameraWideJitter,
    int lensModel,
    mat4 vInvView,
    mat4 vInvProj,
    inout uint rng,
    out vec3 rayOrig,
    out vec3 rayDir) {
    float fx;
    float fy;
    if (useCameraWideJitter) {
        // Uniform camera-wide Halton(2,3) jitter for post-denoise DLAA/TAAU:
        // keeps every primary G-buffer pixel 100% pure single-surface (zero mixed-object silhouette halo!).
        fx = 0.5 + uCam.clipRange.z;
        fy = 0.5 + uCam.clipRange.w;
    } else {
        float jx = fract(shiftX + float(sampleIdx) * 0.7548776662466927);
        float jy = fract(shiftY + float(sampleIdx) * 0.5698402909980532);
        // 1.5px-wide Tent filter importance sampling for unbiased raw MC / OIDN convergence
        fx = 0.5 + tentFilter(jx) * 0.75;
        fy = 0.5 + tentFilter(jy) * 0.75;
    }
    float u = (float(localX) + fx) / float(tileW);
    float v = (float(localY) + fy) / float(tileH);
    if (uCam.counts.z != 0u) {
        v = 1.0 - v;
    }
    vec2 ndc = vec2(u * 2.0 - 1.0, 1.0 - v * 2.0);

    vec3 vNear;
    vec3 vDir;
    bool lensRayValid = true;
    if (!isOrtho && lensModel > 0 && uCam.lensIntrinsics.x > 1e-4 && uCam.lensIntrinsics.y > 1e-4) {
        float imgW = (uCam.lensMeta.y > 0.5) ? uCam.lensMeta.y : float(tileW);
        float imgH = (uCam.lensMeta.z > 0.5) ? uCam.lensMeta.z : float(tileH);
        float px = u * imgW;
        float py = v * imgH;
        float xd = (px - uCam.lensIntrinsics.z) / uCam.lensIntrinsics.x;
        float yd = (py - uCam.lensIntrinsics.w) / uCam.lensIntrinsics.y;
        vNear = vec3(0.0);
        if (lensModel == 2) {
            // OpenCV Fisheye (Kannala-Brandt equidistant: r_d = theta * (1 + k1*t^2 + k2*t^4 + k3*t^6 + k4*t^8))
            float rd = length(vec2(xd, yd));
            float k1 = uCam.lensDist0.x;
            float k2 = uCam.lensDist0.y;
            float k3 = uCam.lensDist0.z;
            float k4 = uCam.lensDist0.w;
            float maxTheta = (uCam.lensMeta.w > 0.1) ? min(uCam.lensMeta.w, 1.56) : 1.56;
            float theta = clamp(rd, 0.0, maxTheta);
            for (int it = 0; it < 6; ++it) {
                float t2 = theta * theta;
                float t4 = t2 * t2;
                float t6 = t4 * t2;
                float t8 = t4 * t4;
                float poly = 1.0 + k1 * t2 + k2 * t4 + k3 * t6 + k4 * t8;
                float dpoly = 1.0 + 3.0 * k1 * t2 + 5.0 * k2 * t4 + 7.0 * k3 * t6 + 9.0 * k4 * t8;
                float stepT = (theta * poly - rd) / (abs(dpoly) > 1e-5 ? dpoly : 1.0);
                theta = clamp(theta - stepT, 0.0, 1.65);
            }
            if (theta > maxTheta + 0.02 || rd > maxTheta * 2.5) {
                lensRayValid = false;
                vDir = vec3(0.0, 0.0, -1.0);
            } else if (rd > 1e-7) {
                float sT = sin(theta);
                vDir = normalize(vec3((xd / rd) * sT, -(yd / rd) * sT, -cos(theta)));
            } else {
                vDir = vec3(0.0, 0.0, -1.0);
            }
        } else {
            // OpenCV Pinhole Rational (k1..k6 radial + p1,p2 tangential) via damped fixed-point inversion
            float k1 = uCam.lensDist0.x;
            float k2 = uCam.lensDist0.y;
            float k3 = uCam.lensDist0.z;
            float k4 = uCam.lensDist0.w;
            float k5 = uCam.lensDist1.x;
            float k6 = uCam.lensDist1.y;
            float p1 = uCam.lensDist1.z;
            float p2 = uCam.lensDist1.w;
            float xu = xd;
            float yu = yd;
            for (int it = 0; it < 8; ++it) {
                float r2 = min(xu * xu + yu * yu, 16.0);
                float r4 = r2 * r2;
                float r6 = r4 * r2;
                float num = 1.0 + k1 * r2 + k2 * r4 + k3 * r6;
                float den = 1.0 + k4 * r2 + k5 * r4 + k6 * r6;
                float kr = clamp(num / (abs(den) > 1e-4 ? den : 1.0), 0.1, 10.0);
                float dx = 2.0 * p1 * xu * yu + p2 * (r2 + 2.0 * xu * xu);
                float dy = p1 * (r2 + 2.0 * yu * yu) + 2.0 * p2 * xu * yu;
                xu = (xd - dx) / kr;
                yu = (yd - dy) / kr;
            }
            vDir = normalize(vec3(xu, -yu, -1.0));
        }
    } else {
        vec4 pNear = vInvProj * vec4(ndc, -1.0, 1.0);
        vec4 pMid  = vInvProj * vec4(ndc,  0.0, 1.0);
        vNear = pNear.xyz / (abs(pNear.w) > 1e-7 ? pNear.w : 1.0);
        vec3 vMid = pMid.xyz / (abs(pMid.w) > 1e-7 ? pMid.w : 1.0);
        vDir = normalize(vMid - vNear);
    }

    if (!lensRayValid) {
        rayOrig = vec3(0.0);
        rayDir = vec3(0.0, 0.0, -1.0);
        return false;
    }

    if (!isOrtho && uCam.dofParams.x > 1e-6 && uCam.dofParams.y > 1e-4) {
        // Physical thin-lens Depth of Field: all rays converge exactly on plane z = -focusDistance
        float focusDist = uCam.dofParams.y;
        float tFocus = focusDist / max(-vDir.z, 1e-4);
        vec3 vFocus = vDir * tFocus;
        vec2 lens = sampleConcentricDisk(rand01(rng), rand01(rng)) * uCam.dofParams.x;
        vec3 vOrig = vec3(lens.x, lens.y, 0.0);
        rayOrig = (vInvView * vec4(vOrig, 1.0)).xyz;
        rayDir  = normalize((vInvView * vec4(vFocus - vOrig, 0.0)).xyz);
    } else {
        rayOrig = (vInvView * vec4(vNear, 1.0)).xyz;
        rayDir  = normalize((vInvView * vec4(vDir, 0.0)).xyz);
    }
    return true;
}

#endif // ISAAC_RADEON_INCLUDE_PT_CAMERA_GLSL
