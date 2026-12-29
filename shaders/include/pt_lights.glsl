// Copyright 2026 isaac-radeon-bridge contributors
// SPDX-License-Identifier: Apache-2.0
//
// Analytical/emissive light evaluation, HDRI importance sampling, shadow ray
// transmittance, power-weighted CDF sampling, and MIS-weighted direct lighting.
// Included from `radeon-pathtracer.comp` after descriptor bindings & `pt_material.glsl`.

#ifndef ISAAC_RADEON_INCLUDE_PT_LIGHTS_GLSL
#define ISAAC_RADEON_INCLUDE_PT_LIGHTS_GLSL

// ── 2D HDRI Importance Sampling (Marginal + Conditional CDF + Exact PDF) ─────
float evalHdriPdf(vec3 dir) {
    if (uCam.hdriParams.x < 0 || uCam.hdriParams.w == 0) return 0.0;
    float totalW = envCdf[0];
    if (totalW <= 1e-8) return 0.0;
    float fw = envCdf[1];
    float fh = envCdf[2];
    bool domeLocalZUp = (uCam.counts.w & 4u) != 0u;
    vec3 dEnv = normalize(transpose(envToWorldMat()) * dir);
    float phi = domeLocalZUp ? atan(dEnv.y, dEnv.x) : atan(dEnv.z, dEnv.x);
    float up = clamp(domeLocalZUp ? dEnv.z : dEnv.y, -1.0, 1.0);
    float u = fract(phi * (0.5 * INV_PI) + 0.5);
    float v = acos(up) * INV_PI;
    vec3 hdri = sampleTex2D(uCam.hdriParams.x, vec2(u, v), true).rgb;
    float lum = max(dot(hdri, vec3(0.2126, 0.7152, 0.0722)), 1e-5);
    return (lum * fw * fh) / (2.0 * PI * PI * totalW);
}

bool sampleHdriImportance(inout uint rng, out vec3 outDir, out vec3 outRad, out float outPdf) {
    outDir = vec3(0.0, 0.0, 1.0);
    outRad = vec3(0.0);
    outPdf = 0.0;
    if (uCam.hdriParams.x < 0 || uCam.hdriParams.w == 0) return false;
    float totalW = envCdf[0];
    uint ew = uint(envCdf[1] + 0.5);
    uint eh = uint(envCdf[2] + 0.5);
    if (totalW <= 1e-8 || ew < 2u || eh < 2u) return false;

    float u1 = rand01(rng);
    float u2 = rand01(rng);

    // Binary search marginal CDF for row y in [0, eh - 1]
    uint lo = 0u, hi = eh - 1u;
    while (lo < hi) {
        uint mid = (lo + hi) >> 1u;
        if (envCdf[4u + mid] < u1) lo = mid + 1u;
        else hi = mid;
    }
    uint y = lo;

    // Binary search conditional CDF for col x in [0, ew - 1]
    uint rowBase = 4u + eh + y * ew;
    lo = 0u; hi = ew - 1u;
    while (lo < hi) {
        uint mid = (lo + hi) >> 1u;
        if (envCdf[rowBase + mid] < u2) lo = mid + 1u;
        else hi = mid;
    }
    uint x = lo;

    float u = (float(x) + rand01(rng)) / float(ew);
    float v = (float(y) + rand01(rng)) / float(eh);
    float theta = v * PI;
    float phi = (u - 0.5) * (2.0 * PI);
    float sinT = sin(theta);
    float cosT = cos(theta);
    bool domeLocalZUp = (uCam.counts.w & 4u) != 0u;
    vec3 localDir = domeLocalZUp
        ? normalize(vec3(sinT * cos(phi), sinT * sin(phi), cosT))
        : normalize(vec3(sinT * cos(phi), cosT, sinT * sin(phi)));
    outDir = normalize(envToWorldMat() * localDir);

    vec3 hdri = sampleTex2D(uCam.hdriParams.x, vec2(u, v), true).rgb;
    float lum = max(dot(hdri, vec3(0.2126, 0.7152, 0.0722)), 1e-5);
    outPdf = (lum * float(ew * eh)) / (2.0 * PI * PI * totalW);
    outRad = hdri * uCam.envParams.rgb;
    return outPdf > 1e-7;
}

// ── Shadow Ray with Alpha Cutout + Glass Transmission Support ────────────────
vec3 traceShadowTransmittance(vec3 origin, vec3 dir, float maxDist) {
    vec3 transmittance = vec3(1.0);
    vec3 ro = origin;
    float remaining = maxDist;
    uint rFlags = ((uCam.counts.w & 2u) != 0u) ? gl_RayFlagsNoneEXT : gl_RayFlagsOpaqueEXT;

    for (int step = 0; step < 3; ++step) {
        rayQueryEXT rq;
        rayQueryInitializeEXT(
            rq, uTlas,
            rFlags,
            0xFF, ro, EPS * 2.0, dir, max(remaining - EPS * 4.0, EPS)
        );
        while (rayQueryProceedEXT(rq)) {
            if (rayQueryGetIntersectionTypeEXT(rq, false) == gl_RayQueryCandidateIntersectionTriangleEXT) {
                uint cInst = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, false);
                uint cPrim = rayQueryGetIntersectionPrimitiveIndexEXT(rq, false);
                vec2 cBary = rayQueryGetIntersectionBarycentricsEXT(rq, false);
                if (checkCandidateAlpha(cInst, cPrim, cBary)) {
                    rayQueryConfirmIntersectionEXT(rq);
                }
            }
        }

        if (rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionNoneEXT) {
            return transmittance;
        }

        uint instIdx = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, true);
        uint primIdx = rayQueryGetIntersectionPrimitiveIndexEXT(rq, true);
        uint matId = resolveTriMaterialId(instIdx, instances[instIdx].indexOffset, primIdx);
        float trans = materials[matId].roughnessIorTrans.z;
        if (trans <= 0.05) {
            return vec3(0.0);
        }

        vec3 tint = mix(vec3(0.95), materials[matId].glassTintPad.rgb, 0.55);
        transmittance *= tint * (0.35 + 0.55 * trans);
        float tHit = rayQueryGetIntersectionTEXT(rq, true);
        ro = ro + dir * (tHit + EPS * 4.0);
        remaining -= (tHit + EPS * 4.0);
        if (remaining <= EPS * 4.0) return transmittance;
    }
    return transmittance;
}

// ── Analytical Area Light Intersection for Veach Power-Heuristic MIS ─────────
// Ensures glossy/mirror bounces cleanly sample RectLight / SphereLight / DiskLight
// with exact softbox reflections and zero fireflies!
vec3 evalAreaLightIntersection(
    vec3 ro,
    vec3 rd,
    float maxT,
    bool isPrimary,
    float prevBrdfPdf,
    bool prevWasDelta,
    out float hitLightT) {
    hitLightT = maxT;
    vec3 hitRad = vec3(0.0);
    uint numLights = min(uCam.counts.x, 512u);
    bool useCdf = ((uCam.counts.w & 32u) != 0u);
    float cdfK = max(uCam.dofParams.w, 1.0);

    for (uint i = 0u; i < numLights; ++i) {
        LightData L = lights[i];
        if (L.sizeParams.w < 0.5) continue;
        int ltype = int(L.posDirType.w + 0.5);
        if (ltype == 0 || ltype == 4 || ltype == 6 || ltype == 7) continue;

        float t = -1.0;
        float pdfLight = 0.0;

        if (ltype == 1) {
            // SphereLight intersection
            float radius = max(L.sizeParams.x, 0.02);
            vec3 oc = ro - L.posDirType.xyz;
            float b = dot(oc, rd);
            float c = dot(oc, oc) - radius * radius;
            float disc = b * b - c;
            if (disc > 0.0) {
                float cand = -b - sqrt(disc);
                if (cand > EPS * 4.0 && cand < hitLightT) {
                    t = cand;
                    float area = PI * radius * radius;
                    pdfLight = (t * t) / max(area, 1e-5);
                }
            }
        } else if (ltype == 2) {
            // RectLight intersection
            vec3 lightN = normalize(cross(L.rightVec.xyz, L.upVec.xyz));
            float denom = dot(rd, lightN);
            if (abs(denom) > 1e-5) {
                float cand = dot(L.posDirType.xyz - ro, lightN) / denom;
                if (cand > EPS * 4.0 && cand < hitLightT) {
                    vec3 p = ro + rd * cand;
                    vec3 d = p - L.posDirType.xyz;
                    float hw = max(L.sizeParams.x, 0.05) * 0.5;
                    float hh = max(L.sizeParams.y, 0.05) * 0.5;
                    if (abs(dot(d, L.rightVec.xyz)) <= hw && abs(dot(d, L.upVec.xyz)) <= hh) {
                        t = cand;
                        float area = max(L.sizeParams.x, 0.05) * max(L.sizeParams.y, 0.05);
                        pdfLight = (t * t) / max(area * abs(denom), 1e-5);
                    }
                }
            }
        } else if (ltype == 3) {
            // DiskLight intersection
            vec3 lightN = normalize(cross(L.rightVec.xyz, L.upVec.xyz));
            float denom = dot(rd, lightN);
            if (abs(denom) > 1e-5) {
                float cand = dot(L.posDirType.xyz - ro, lightN) / denom;
                if (cand > EPS * 4.0 && cand < hitLightT) {
                    vec3 p = ro + rd * cand;
                    vec3 d = p - L.posDirType.xyz;
                    float radius = max(L.sizeParams.x, 0.05);
                    if (dot(d, d) <= radius * radius) {
                        t = cand;
                        float area = PI * radius * radius;
                        pdfLight = (t * t) / max(area * abs(denom), 1e-5);
                    }
                }
            }
        } else if (ltype == 5) {
            // CylinderLight intersection (axis along rightVec, length = sizeParams.y, radius = sizeParams.x)
            vec3 axis = normalize(L.rightVec.xyz);
            float radius = max(L.sizeParams.x, 0.02);
            float halfLen = max(L.sizeParams.y, 0.05) * 0.5;
            vec3 oc = ro - L.posDirType.xyz;
            vec3 rdP = rd - axis * dot(rd, axis);
            vec3 ocP = oc - axis * dot(oc, axis);
            float a = dot(rdP, rdP);
            float b = dot(ocP, rdP);
            float c = dot(ocP, ocP) - radius * radius;
            float disc = b * b - a * c;
            if (a > 1e-8 && disc > 0.0) {
                float cand = (-b - sqrt(disc)) / a;
                if (cand > EPS * 4.0 && cand < hitLightT) {
                    vec3 p = ro + rd * cand;
                    vec3 rel = p - L.posDirType.xyz;
                    float axCoord = dot(rel, axis);
                    if (abs(axCoord) <= halfLen) {
                        t = cand;
                        vec3 hitN = normalize(rel - axis * axCoord);
                        float cosL = max(dot(hitN, -rd), 1e-4);
                        float area = PI * radius * (2.0 * halfLen);
                        pdfLight = (t * t) / max(area * cosL, 1e-5);
                    }
                }
            }
        }

        if (t > 0.0) {
            float coneAtten = 1.0;
            if ((L.sizeParams.z > 0.0 && L.sizeParams.z < PI) || L.upVec.w > 1e-4) {
                vec3 spotAxis = normalize(cross(L.upVec.xyz, L.rightVec.xyz));
                coneAtten = coneAttenuation(dot(spotAxis, -rd), L.sizeParams.z, L.rightVec.w, L.upVec.w);
            }
            hitLightT = t;
            float effPdfLight = useCdf ? (pdfLight * max(lightCdf[i].y, 1e-6) * cdfK) : pdfLight;
            float w = (isPrimary || prevWasDelta) ? 1.0 : misPowerHeuristic(prevBrdfPdf, effPdfLight);
            hitRad = L.colorIntensity.rgb * L.colorIntensity.a * w * coneAtten;
        }
    }
    return hitRad;
}

uint sampleLightIndexCdf(uint numLights, float u, out float pmf) {
    uint lo = 0u;
    uint hi = numLights - 1u;
    for (int it = 0; it < 10; ++it) {
        if (lo >= hi) break;
        uint mid = (lo + hi) >> 1u;
        if (lightCdf[mid].x < u) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    pmf = max(lightCdf[lo].y, 1e-6);
    return lo;
}

// ── ReSTIR-DI Deterministic Candidate Evaluation Helper ──────────────────────
float evalLightSampleUnshadowed(
    uint lightIdx,
    vec2 luv,
    vec3 P, vec3 N, vec3 V,
    SurfaceBSDF bsdf,
    out vec3 lDir,
    out float lDist,
    out vec3 outDiffIrrad,
    out vec3 outSpecRad) {
    lDir = vec3(0.0, 0.0, 1.0);
    lDist = 1e5;
    outDiffIrrad = vec3(0.0);
    outSpecRad = vec3(0.0);

    LightData L = lights[lightIdx];
    if (L.sizeParams.w < 0.5) return 0.0;
    int ltype = int(L.posDirType.w + 0.5);
    if (ltype == 4) return 0.0;

    vec3 li = vec3(0.0);
    if (ltype == 0) {
        vec3 sunDir = normalize(L.posDirType.xyz);
        float sinHalf = max(L.sizeParams.x, 0.005);
        vec3 t, b;
        buildBasis(sunDir, t, b);
        float r = sqrt(luv.x) * sinHalf;
        float phi = 2.0 * PI * luv.y;
        lDir = normalize(sunDir + t * (r * cos(phi)) + b * (r * sin(phi)));
        lDist = 1e5;
        li = L.colorIntensity.rgb * L.colorIntensity.a;
    } else if (ltype == 1) {
        vec3 toCenter = L.posDirType.xyz - P;
        float dist2 = dot(toCenter, toCenter);
        float dist = sqrt(max(dist2, 1e-6));
        float radius = max(L.sizeParams.x, 0.02);
        vec3 dirC = toCenter / dist;
        vec3 t, b;
        buildBasis(dirC, t, b);
        float r = sqrt(luv.x) * radius;
        float phi = 2.0 * PI * luv.y;
        vec3 samplePos = L.posDirType.xyz + t * (r * cos(phi)) + b * (r * sin(phi));
        vec3 toSample = samplePos - P;
        float sDist2 = dot(toSample, toSample);
        lDist = sqrt(max(sDist2, 1e-6));
        lDir = toSample / lDist;
        float area = PI * radius * radius;
        float pdfLight = max(sDist2, 0.04) / max(area, 1e-5);
        li = (L.colorIntensity.rgb * L.colorIntensity.a) / pdfLight;
    } else if (ltype == 2) {
        float w = max(L.sizeParams.x, 0.05);
        float h = max(L.sizeParams.y, 0.05);
        float sx = (luv.x - 0.5) * w;
        float sy = (luv.y - 0.5) * h;
        vec3 samplePos = L.posDirType.xyz + L.rightVec.xyz * sx + L.upVec.xyz * sy;
        vec3 lightN = normalize(cross(L.rightVec.xyz, L.upVec.xyz));
        vec3 toSample = samplePos - P;
        float sDist2 = dot(toSample, toSample);
        lDist = sqrt(max(sDist2, 1e-6));
        lDir = toSample / lDist;
        float cosLight = abs(dot(lightN, -lDir));
        if (cosLight < 1e-4) return 0.0;
        float area = w * h;
        float pdfLight = max(sDist2, 0.04) / max(area * cosLight, 1e-5);
        li = (L.colorIntensity.rgb * L.colorIntensity.a) / pdfLight;
    } else if (ltype == 3) {
        float radius = max(L.sizeParams.x, 0.05);
        float r = sqrt(luv.x) * radius;
        float phi = 2.0 * PI * luv.y;
        vec3 samplePos = L.posDirType.xyz + L.rightVec.xyz * (r * cos(phi)) + L.upVec.xyz * (r * sin(phi));
        vec3 lightN = normalize(cross(L.rightVec.xyz, L.upVec.xyz));
        vec3 toSample = samplePos - P;
        float sDist2 = dot(toSample, toSample);
        lDist = sqrt(max(sDist2, 1e-6));
        lDir = toSample / lDist;
        float cosLight = abs(dot(lightN, -lDir));
        if (cosLight < 1e-4) return 0.0;
        float area = PI * radius * radius;
        float pdfLight = max(sDist2, 0.04) / max(area * cosLight, 1e-5);
        li = (L.colorIntensity.rgb * L.colorIntensity.a) / pdfLight;
    } else if (ltype == 5) {
        vec3 axis = normalize(L.rightVec.xyz);
        float radius = max(L.sizeParams.x, 0.02);
        float len = max(L.sizeParams.y, 0.05);
        vec3 dCenter = P - L.posDirType.xyz;
        vec3 dPerp = dCenter - axis * dot(dCenter, axis);
        vec3 uRad = (length(dPerp) > 1e-5) ? normalize(dPerp) : normalize(L.upVec.xyz);
        vec3 vRad = normalize(cross(axis, uRad));
        float sLen = (luv.x - 0.5) * len;
        float phi = (luv.y - 0.5) * PI;
        vec3 radial = uRad * cos(phi) + vRad * sin(phi);
        vec3 samplePos = L.posDirType.xyz + axis * sLen + radial * radius;
        vec3 toSample = samplePos - P;
        float sDist2 = dot(toSample, toSample);
        lDist = sqrt(max(sDist2, 1e-6));
        lDir = toSample / lDist;
        float cosLight = dot(radial, -lDir);
        if (cosLight < 1e-4) return 0.0;
        float area = PI * radius * len;
        float pdfLight = max(sDist2, 0.04) / max(area * cosLight, 1e-5);
        li = (L.colorIntensity.rgb * L.colorIntensity.a) / pdfLight;
    } else if (ltype == 6) {
        float w = max(L.sizeParams.x, 0.05);
        float h = max(L.sizeParams.y, 0.05);
        float sx = (luv.x - 0.5) * w;
        float sy = (luv.y - 0.5) * h;
        vec3 samplePos = L.posDirType.xyz + L.rightVec.xyz * sx + L.upVec.xyz * sy;
        vec3 portalN = normalize(cross(L.rightVec.xyz, L.upVec.xyz));
        vec3 toSample = samplePos - P;
        float sDist2 = dot(toSample, toSample);
        float sDist = sqrt(max(sDist2, 1e-6));
        lDir = toSample / sDist;
        lDist = 1e5;
        float cosPortal = abs(dot(portalN, -lDir));
        if (cosPortal < 1e-4) return 0.0;
        float pdfPortal = max(sDist2, 0.04) / max(w * h * cosPortal, 1e-5);
        vec3 envRad = evalEnvironment(lDir, false, true);
        li = envRad / pdfPortal;
    } else if (ltype == 7) {
        float su = sqrt(luv.x);
        float b0 = 1.0 - su;
        float b1 = luv.y * su;
        vec3 samplePos = L.posDirType.xyz + L.rightVec.xyz * b0 + L.upVec.xyz * b1;
        vec3 crossE = cross(L.rightVec.xyz, L.upVec.xyz);
        float area = max(0.5 * length(crossE), 1e-6);
        vec3 lightN = normalize(crossE);
        vec3 toSample = samplePos - P;
        float sDist2 = dot(toSample, toSample);
        float sDist = sqrt(max(sDist2, 1e-6));
        lDir = toSample / sDist;
        lDist = max(sDist - max(sDist * 2e-3, EPS * 12.0), EPS);
        float cosLight = abs(dot(lightN, -lDir));
        if (cosLight < 1e-4) return 0.0;
        float pdfLight = max(sDist2, 0.04) / max(area * cosLight, 1e-5);
        li = (L.colorIntensity.rgb * L.colorIntensity.a) / pdfLight;
    } else {
        return 0.0;
    }

    float coneAtten = 1.0;
    if ((L.sizeParams.z > 0.0 && L.sizeParams.z < PI) || L.upVec.w > 1e-4) {
        vec3 spotAxis = (ltype == 0)
            ? -normalize(L.posDirType.xyz)
            : normalize(cross(L.upVec.xyz, L.rightVec.xyz));
        coneAtten = coneAttenuation(dot(spotAxis, -lDir), L.sizeParams.z, L.rightVec.w, L.upVec.w);
        if (coneAtten <= 1e-5) return 0.0;
    }

    float NdotL = dot(N, lDir);
    if (NdotL <= 0.0) return 0.0;

    vec3 dIrr, sp;
    evalCookTorranceBRDFSplit(N, V, lDir, bsdf, dIrr, sp);
    vec3 scaleLi = li * (NdotL * coneAtten);
    outDiffIrrad = dIrr * scaleLi;
    outSpecRad = sp * scaleLi;
    vec3 diffAlb = (bsdf.sheenWeight > 1e-4) ? max(bsdf.albedo, vec3(0.05)) : bsdf.albedo;
    vec3 contribNoVis = outDiffIrrad * diffAlb + outSpecRad;
    return max(dot(contribNoVis, vec3(0.2126, 0.7152, 0.0722)), 0.0);
}

// ── Next Event Estimation (MIS-Weighted Split Direct Lighting; Power-CDF for >8 lights) ─
void evalDirectLightingSplit(
    vec3 P, vec3 N, vec3 Ng, vec3 V,
    SurfaceBSDF bsdf,
    bool useQmcLight,
    vec2 qmcLightUv,
    inout uint rng,
    out vec3 outDiffIrrad,
    out vec3 outSpecRad) {
    outDiffIrrad = vec3(0.0);
    outSpecRad = vec3(0.0);
    uint numLights = min(uCam.counts.x, 512u);
    bool useCdf = ((uCam.counts.w & 32u) != 0u) && (numLights > 8u);
    uint sampleCount = useCdf ? uint(clamp(uCam.dofParams.w, 1.0, 16.0)) : numLights;
    float invK = useCdf ? (1.0 / float(sampleCount)) : 1.0;
    vec3 diffAlb = (bsdf.sheenWeight > 1e-4 || bsdf.sssWeight > 0.01) ? max(bsdf.albedo, vec3(0.05)) : bsdf.albedo;
    vec3 diffDenom = max(bsdf.albedo, vec3(0.05));

    for (uint sIdx = 0u; sIdx < sampleCount; ++sIdx) {
        uint i = sIdx;
        float lightPmf = 1.0;
        if (useCdf) {
            float uStrat = (float(sIdx) + rand01(rng)) * invK;
            i = sampleLightIndexCdf(numLights, uStrat, lightPmf);
        }
        float weightScale = useCdf ? (invK / lightPmf) : 1.0;
        LightData L = lights[i];
        if (L.sizeParams.w < 0.5) continue;
        int ltype = int(L.posDirType.w + 0.5);
        if (ltype == 4) continue;

        float lu1 = (useQmcLight && sIdx == 0u) ? qmcLightUv.x : rand01(rng);
        float lu2 = (useQmcLight && sIdx == 0u) ? qmcLightUv.y : rand01(rng);

        vec3 lDir = vec3(0.0);
        float lDist = 1e6;
        vec3 li = vec3(0.0);
        float pdfLight = 0.0;
        bool useMis = false;

        if (ltype == 0) {
            vec3 sunDir = normalize(L.posDirType.xyz);
            float sinHalf = max(L.sizeParams.x, 0.005);
            vec3 t, b;
            buildBasis(sunDir, t, b);
            float r = sqrt(lu1) * sinHalf;
            float phi = 2.0 * PI * lu2;
            lDir = normalize(sunDir + t * (r * cos(phi)) + b * (r * sin(phi)));
            lDist = 1e5;
            li = L.colorIntensity.rgb * L.colorIntensity.a;
        } else if (ltype == 1) {
            vec3 toCenter = L.posDirType.xyz - P;
            float dist2 = dot(toCenter, toCenter);
            float dist = sqrt(max(dist2, 1e-6));
            float radius = max(L.sizeParams.x, 0.02);
            vec3 dirC = toCenter / dist;
            vec3 t, b;
            buildBasis(dirC, t, b);
            float r = sqrt(lu1) * radius;
            float phi = 2.0 * PI * lu2;
            vec3 samplePos = L.posDirType.xyz + t * (r * cos(phi)) + b * (r * sin(phi));
            vec3 toSample = samplePos - P;
            float sDist2 = dot(toSample, toSample);
            lDist = sqrt(max(sDist2, 1e-6));
            lDir = toSample / lDist;
            float area = PI * radius * radius;
            pdfLight = max(sDist2, 0.04) / max(area, 1e-5);
            li = (L.colorIntensity.rgb * L.colorIntensity.a) / pdfLight;
            useMis = true;
        } else if (ltype == 2) {
            float w = max(L.sizeParams.x, 0.05);
            float h = max(L.sizeParams.y, 0.05);
            float sx = (lu1 - 0.5) * w;
            float sy = (lu2 - 0.5) * h;
            vec3 samplePos = L.posDirType.xyz + L.rightVec.xyz * sx + L.upVec.xyz * sy;
            vec3 lightN = normalize(cross(L.rightVec.xyz, L.upVec.xyz));
            vec3 toSample = samplePos - P;
            float sDist2 = dot(toSample, toSample);
            lDist = sqrt(max(sDist2, 1e-6));
            lDir = toSample / lDist;
            float cosLight = abs(dot(lightN, -lDir));
            if (cosLight < 1e-4) continue;
            float area = w * h;
            pdfLight = max(sDist2, 0.04) / max(area * cosLight, 1e-5);
            li = (L.colorIntensity.rgb * L.colorIntensity.a) / pdfLight;
            useMis = true;
        } else if (ltype == 3) {
            float radius = max(L.sizeParams.x, 0.05);
            float r = sqrt(lu1) * radius;
            float phi = 2.0 * PI * lu2;
            vec3 samplePos = L.posDirType.xyz + L.rightVec.xyz * (r * cos(phi)) + L.upVec.xyz * (r * sin(phi));
            vec3 lightN = normalize(cross(L.rightVec.xyz, L.upVec.xyz));
            vec3 toSample = samplePos - P;
            float sDist2 = dot(toSample, toSample);
            lDist = sqrt(max(sDist2, 1e-6));
            lDir = toSample / lDist;
            float cosLight = abs(dot(lightN, -lDir));
            if (cosLight < 1e-4) continue;
            float area = PI * radius * radius;
            pdfLight = max(sDist2, 0.04) / max(area * cosLight, 1e-5);
            li = (L.colorIntensity.rgb * L.colorIntensity.a) / pdfLight;
            useMis = true;
        } else if (ltype == 5) {
            vec3 axis = normalize(L.rightVec.xyz);
            float radius = max(L.sizeParams.x, 0.02);
            float len = max(L.sizeParams.y, 0.05);
            vec3 dCenter = P - L.posDirType.xyz;
            vec3 dPerp = dCenter - axis * dot(dCenter, axis);
            vec3 uRad = (length(dPerp) > 1e-5) ? normalize(dPerp) : normalize(L.upVec.xyz);
            vec3 vRad = normalize(cross(axis, uRad));
            float sLen = (rand01(rng) - 0.5) * len;
            float phi = (rand01(rng) - 0.5) * PI;
            vec3 radial = uRad * cos(phi) + vRad * sin(phi);
            vec3 samplePos = L.posDirType.xyz + axis * sLen + radial * radius;
            vec3 toSample = samplePos - P;
            float sDist2 = dot(toSample, toSample);
            lDist = sqrt(max(sDist2, 1e-6));
            lDir = toSample / lDist;
            float cosLight = dot(radial, -lDir);
            if (cosLight < 1e-4) continue;
            float area = PI * radius * len;
            pdfLight = max(sDist2, 0.04) / max(area * cosLight, 1e-5);
            li = (L.colorIntensity.rgb * L.colorIntensity.a) / pdfLight;
            useMis = true;
        } else if (ltype == 6) {
            float w = max(L.sizeParams.x, 0.05);
            float h = max(L.sizeParams.y, 0.05);
            float sx = (rand01(rng) - 0.5) * w;
            float sy = (rand01(rng) - 0.5) * h;
            vec3 samplePos = L.posDirType.xyz + L.rightVec.xyz * sx + L.upVec.xyz * sy;
            vec3 portalN = normalize(cross(L.rightVec.xyz, L.upVec.xyz));
            vec3 toSample = samplePos - P;
            float sDist2 = dot(toSample, toSample);
            float sDist = sqrt(max(sDist2, 1e-6));
            lDir = toSample / sDist;
            lDist = 1e5;
            float cosPortal = abs(dot(portalN, -lDir));
            if (cosPortal < 1e-4) continue;
            pdfLight = max(sDist2, 0.04) / max(w * h * cosPortal, 1e-5);
            vec3 envRad = evalEnvironment(lDir, false, true);
            li = envRad / pdfLight;
            useMis = true;
        } else if (ltype == 7) {
            float su = sqrt(rand01(rng));
            float b0 = 1.0 - su;
            float b1 = rand01(rng) * su;
            vec3 samplePos = L.posDirType.xyz + L.rightVec.xyz * b0 + L.upVec.xyz * b1;
            vec3 crossE = cross(L.rightVec.xyz, L.upVec.xyz);
            float area = max(0.5 * length(crossE), 1e-6);
            vec3 lightN = normalize(crossE);
            vec3 toSample = samplePos - P;
            float sDist2 = dot(toSample, toSample);
            float sDist = sqrt(max(sDist2, 1e-6));
            lDir = toSample / sDist;
            lDist = max(sDist - max(sDist * 2e-3, EPS * 12.0), EPS);
            float cosLight = abs(dot(lightN, -lDir));
            if (cosLight < 1e-4) continue;
            pdfLight = max(sDist2, 0.04) / max(area * cosLight, 1e-5);
            li = (L.colorIntensity.rgb * L.colorIntensity.a) / pdfLight;
            useMis = true;
        }

        float coneAtten = 1.0;
        if ((L.sizeParams.z > 0.0 && L.sizeParams.z < PI) || L.upVec.w > 1e-4) {
            vec3 spotAxis = (ltype == 0)
                ? -normalize(L.posDirType.xyz)
                : normalize(cross(L.upVec.xyz, L.rightVec.xyz));
            coneAtten = coneAttenuation(dot(spotAxis, -lDir), L.sizeParams.z, L.rightVec.w, L.upVec.w);
            if (coneAtten <= 1e-5) continue;
        }

        float NdotL = dot(N, lDir);
        if (NdotL <= 0.0) {
            // Physical backlit Subsurface Scattering (thickness-aware Beer-Lambert slab transmittance)
            if (bsdf.sssWeight > 0.01 && bsdf.metallic < 0.99) {
                float backDot = max(-NdotL, 0.0);
                vec3 backOrig = P - Ng * EPS * 4.0;
                float maxProbe = min(lDist, max(bsdf.sssRadius * 8.0, 0.08));
                rayQueryEXT rqSss;
                rayQueryInitializeEXT(rqSss, uTlas, gl_RayFlagsOpaqueEXT, 0xFF, backOrig, EPS, lDir, maxProbe);
                while (rayQueryProceedEXT(rqSss)) {}
                if (rayQueryGetIntersectionTypeEXT(rqSss, true) != gl_RayQueryCommittedIntersectionNoneEXT) {
                    float dSlab = rayQueryGetIntersectionTEXT(rqSss, true);
                    vec3 exitPos = backOrig + lDir * (dSlab + EPS * 4.0);
                    float remDist = max(lDist - dSlab - EPS * 4.0, EPS);
                    vec3 visBack = traceShadowTransmittance(exitPos, lDir, remDist);
                    if (max(visBack.r, max(visBack.g, visBack.b)) > 0.0) {
                        vec3 sigma = (vec3(1.0) - clamp(bsdf.sssColor, vec3(0.02), vec3(0.99))) / max(bsdf.sssRadius, 0.004);
                        vec3 beer = exp(-sigma * dSlab);
                        float wrapBack = 0.25 + 0.75 * backDot;
                        vec3 sssContrib = bsdf.sssWeight * (1.0 - bsdf.metallic) * bsdf.sssColor * beer * li * visBack * wrapBack * coneAtten * INV_PI * weightScale;
                        float cLum = dot(sssContrib, vec3(0.2126, 0.7152, 0.0722));
                        if (cLum > 24.0) sssContrib *= (24.0 / cLum);
                        outDiffIrrad += sssContrib / diffDenom;
                    }
                }
            }
            continue;
        }

        vec3 vis = traceShadowTransmittance(P + Ng * EPS * 2.0, lDir, lDist);
        if (max(vis.r, max(vis.g, vis.b)) <= 0.0) continue;

        vec3 dIrr, sp;
        evalCookTorranceBRDFSplit(N, V, lDir, bsdf, dIrr, sp);
        float wMis = 1.0;
        if (useMis) {
            float pdfBrdf = evalBrdfPdf(N, V, lDir, bsdf);
            float effPdfLight = useCdf ? (pdfLight * lightPmf * float(sampleCount)) : pdfLight;
            wMis = misPowerHeuristic(effPdfLight, pdfBrdf);
        }
        vec3 scaleL = li * vis * (NdotL * wMis * coneAtten * weightScale);
        vec3 dC = dIrr * scaleL;
        vec3 sC = sp * scaleL;
        // Front-side subsurface wrap scatter softens terminator & tints penumbra with sssColor
        if (bsdf.sssWeight > 0.01 && bsdf.metallic < 0.99) {
            if (bsdf.sheenWeight <= 1e-4) {
                dC *= (bsdf.albedo / diffDenom);
            }
            float wrap = clamp(0.35 + bsdf.sssRadius * 1.5, 0.35, 0.75);
            float wrapTerm = max(0.0, (NdotL + wrap) / ((1.0 + wrap) * (1.0 + wrap)));
            vec3 sssFront = bsdf.sssWeight * (1.0 - bsdf.metallic) * 0.55 * bsdf.sssColor * li * vis * wrapTerm * wMis * coneAtten * INV_PI * weightScale;
            dC += sssFront / diffDenom;
        }
        // Soft firefly guard on extreme direct grazing spikes
        float cLum = dot(dC * diffAlb + sC, vec3(0.2126, 0.7152, 0.0722));
        if (cLum > 40.0) {
            float sc = 40.0 / cLum;
            dC *= sc;
            sC *= sc;
        }
        outDiffIrrad += dC;
        outSpecRad += sC;
    }

    // Importance-sample equirectangular HDRI DomeLight with Veach Power-Heuristic MIS
    if (uCam.hdriParams.x >= 0 && uCam.hdriParams.w != 0) {
        vec3 hDir, hRad;
        float hPdf;
        if (sampleHdriImportance(rng, hDir, hRad, hPdf)) {
            float NdotL = dot(N, hDir);
            if (NdotL > 0.0) {
                vec3 vis = traceShadowTransmittance(P + Ng * EPS * 2.0, hDir, 1e5);
                if (max(vis.r, max(vis.g, vis.b)) > 0.0) {
                    vec3 dIrr, sp;
                    evalCookTorranceBRDFSplit(N, V, hDir, bsdf, dIrr, sp);
                    float pdfBrdf = evalBrdfPdf(N, V, hDir, bsdf);
                    float wMis = misPowerHeuristic(hPdf, pdfBrdf);
                    vec3 scaleH = (hRad * vis * NdotL * wMis) / max(hPdf, 1e-6);
                    vec3 dC = dIrr * scaleH;
                    if (bsdf.sssWeight > 0.01 && bsdf.sheenWeight <= 1e-4) {
                        dC *= (bsdf.albedo / diffDenom);
                    }
                    vec3 sC = sp * scaleH;
                    float cLum = dot(dC * diffAlb + sC, vec3(0.2126, 0.7152, 0.0722));
                    if (cLum > 32.0) {
                        float sc = 32.0 / cLum;
                        dC *= sc;
                        sC *= sc;
                    }
                    outDiffIrrad += dC;
                    outSpecRad += sC;
                }
            }
        }
    }
}

vec3 evalDirectLighting(
    vec3 P, vec3 N, vec3 Ng, vec3 V,
    SurfaceBSDF bsdf,
    inout uint rng) {
    vec3 dIrr, sp;
    evalDirectLightingSplit(P, N, Ng, V, bsdf, false, vec2(0.0), rng, dIrr, sp);
    vec3 diffAlb = (bsdf.sheenWeight > 1e-4 || bsdf.sssWeight > 0.01) ? max(bsdf.albedo, vec3(0.05)) : bsdf.albedo;
    return dIrr * diffAlb + sp;
}

// ── ACES Filmic Tone Mapping + sRGB Encoding (shared via include/color_math.glsl) ──
vec3 sanitizeRadiance(vec3 x) {
    return sanitizeHdr(x);
}

#endif // ISAAC_RADEON_INCLUDE_PT_LIGHTS_GLSL
