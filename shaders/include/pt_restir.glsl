// Copyright 2026 isaac-radeon-bridge contributors
// SPDX-License-Identifier: Apache-2.0
//
// SHaRC world-space radiance hash-grid cache, ReSTIR-DI / ReSTIR-GI reservoir
// helpers, and static/temporal history accumulation & virtual-motion reprojection.
// Included from `radeon-pathtracer.comp` after `pt_lights.glsl`.

#ifndef ISAAC_RADEON_INCLUDE_PT_RESTIR_GLSL
#define ISAAC_RADEON_INCLUDE_PT_RESTIR_GLSL

// Multi-resolution camera-adaptive 3D spatial + 6-face normal hash for Radiance Cache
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

vec3 rcQuery(vec3 P, vec3 N, vec3 camPos, float minConf, out bool valid) {
    valid = false;
    uint slot, tag;
    rcCellSlotTag(P, N, camPos, slot, tag);
    if (rcTags[slot].x != tag) return vec3(0.0);
    vec4 entry = rcRead[slot];
    if (entry.a < minConf) return vec3(0.0);
    vec3 rad = entry.rgb;
    if (any(isnan(rad)) || any(isinf(rad))) return vec3(0.0);
    valid = true;
    return clamp(rad, vec3(0.0), vec3(32.0));
}

// Stochastic tangent-plane jittered SHaRC query (eliminates discrete voxel artifacts inside mirrors/chrome/glass!)
vec3 rcQueryJittered(vec3 P, vec3 N, vec3 camPos, float minConf, float u1, float u2, out bool valid) {
    float camDist = length(P - camPos);
    uint lod = uint(clamp(int(floor(log2(max(camDist * 0.35, 1.0)))), 0, 7));
    float voxelSize = 0.12 * exp2(float(lod));
    vec3 up = (abs(N.z) < 0.999) ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0);
    vec3 t = normalize(cross(up, N));
    vec3 b = cross(N, t);
    vec3 pJit = P + (t * (u1 - 0.5) + b * (u2 - 0.5)) * (0.85 * voxelSize);
    vec3 rad = rcQuery(pJit, N, camPos, minConf, valid);
    if (!valid) {
        rad = rcQuery(P, N, camPos, minConf, valid);
    }
    return rad;
}

void rcDeposit(vec3 P, vec3 N, vec3 camPos, vec3 rad) {
    if (any(isnan(rad)) || any(isinf(rad))) return;
    rad = clamp(rad, vec3(0.0), vec3(32.0));
    uint slot, tag;
    rcCellSlotTag(P, N, camPos, slot, tag);
    uint prev = atomicCompSwap(rcTags[slot].y, 0u, tag);
    if (prev == 0u || prev == tag) {
        uvec3 q = uvec3(clamp(rad * 1024.0, vec3(0.0), vec3(32768.0)));
        atomicAdd(rcAccum[slot].x, q.r);
        atomicAdd(rcAccum[slot].y, q.g);
        atomicAdd(rcAccum[slot].z, q.b);
        atomicAdd(rcAccum[slot].w, 1u);
    }
}

float computeExpectedPrevZ(
    vec3 prevWorldPos,
    vec4 prevClip,
    bool isOrtho,
    mat4 vPrevViewProj,
    vec3 vPrevCamPos) {
    if (isOrtho) {
        vec3 row2 = vec3(vPrevViewProj[0][2], vPrevViewProj[1][2], vPrevViewProj[2][2]);
        return (prevClip.z + 1.0) / max(length(row2), 1e-6);
    }
    return length(prevWorldPos - vPrevCamPos);
}

bool findPrevReprojectedPixel(
    vec3 prevWorldPos,
    vec3 curN,
    ivec2 curIds,
    bool isOrtho,
    mat4 vPrevViewProj,
    vec3 vPrevCamPos,
    uint width,
    uint tileX0,
    uint tileY0,
    uint tileW,
    uint tileH,
    out uint outPrevIdx,
    out float outExpectedPrevZ) {
    outPrevIdx = 0u;
    outExpectedPrevZ = 0.0;
    vec4 prevClip = vPrevViewProj * vec4(prevWorldPos, 1.0);
    if (isOrtho ? (abs(prevClip.w) <= 1e-6) : (prevClip.w <= 1e-6)) return false;
    vec2 prevNdc = prevClip.xy / prevClip.w;
    float pu = prevNdc.x * 0.5 + 0.5;
    float pv = 0.5 - prevNdc.y * 0.5;
    if (uCam.counts.z != 0u) {
        pv = 1.0 - pv;
    }
    int lx = int(floor(pu * float(tileW)));
    int ly = int(floor(pv * float(tileH)));
    if (lx < 0 || ly < 0 || lx >= int(tileW) || ly >= int(tileH)) return false;
    int sx = int(tileX0) + lx;
    int sy = int(tileY0) + ly;

    uint sIdx = uint(sy) * width + uint(sx);
    if (prevIds[sIdx] != curIds) return false;
    vec4 pND = prevGbufNormalDepth[sIdx];
    if (pND.w > 5e4) return false;
    float expectedPrevZ = computeExpectedPrevZ(prevWorldPos, prevClip, isOrtho, vPrevViewProj, vPrevCamPos);
    if (abs(pND.w - expectedPrevZ) > max(0.035 * expectedPrevZ, 0.025)) return false;
    float pnLen = length(pND.xyz);
    vec3 prevN = (pnLen > 1e-4) ? (pND.xyz / pnLen) : curN;
    if (dot(prevN, curN) < 0.88) return false;
    outPrevIdx = sIdx;
    outExpectedPrevZ = expectedPrevZ;
    return true;
}

void evalDirectLightingReSTIR(
    vec3 P, vec3 N, vec3 Ng, vec3 V,
    SurfaceBSDF bsdf,
    bool canReusePrev,
    uint prevPixelIdx,
    ivec2 curIds,
    float expectedPrevZ,
    uint width,
    int tileXMin,
    int tileYMin,
    int tileXMax,
    int tileYMax,
    inout uint rng,
    out vec4 outReservoir,
    out vec3 outDiffIrrad,
    out vec3 outSpecRad) {
    outDiffIrrad = vec3(0.0);
    outSpecRad = vec3(0.0);
    uint numLights = min(uCam.counts.x, 512u);
    uint mCand = 8u;
    float invM = 1.0 / float(mCand);

    uint yLight = 0xFFFFFFFFu;
    vec2 yUv = vec2(0.5);
    float yPhat = 0.0;
    vec3 yDir = vec3(0.0, 0.0, 1.0);
    float yDist = 1e5;
    vec3 yDiff = vec3(0.0);
    vec3 ySpec = vec3(0.0);
    float wSum = 0.0;

    // Stage 1: Local RIS (8 power-CDF candidates evaluated analytically — zero extra shadow rays!)
    for (uint c = 0u; c < mCand; ++c) {
        float srcPmf = 1.0;
        float uStrat = (float(c) + rand01(rng)) * invM;
        uint candIdx = sampleLightIndexCdf(numLights, uStrat, srcPmf);
        vec2 candUv = vec2(rand01(rng), rand01(rng));
        vec3 cDir, cDiff, cSpec;
        float cDist;
        float phat = evalLightSampleUnshadowed(candIdx, candUv, P, N, V, bsdf, cDir, cDist, cDiff, cSpec);
        float w = phat / max(srcPmf, 1e-6);
        if (w > 0.0) {
            wSum += w;
            if (rand01(rng) * wSum < w) {
                yLight = candIdx;
                yUv = candUv;
                yPhat = phat;
                yDir = cDir;
                yDist = cDist;
                yDiff = cDiff;
                ySpec = cSpec;
            }
        }
    }

    float M = float(mCand);
    float W = (yLight != 0xFFFFFFFFu && yPhat > 1e-6) ? (wSum / (M * yPhat)) : 0.0;
    W = min(W, 64.0);
    if (yPhat * W > 24.0) {
        W = 24.0 / max(yPhat, 1e-4);
    }
    vec3 vis = vec3(0.0);
    if (W > 0.0) {
        vis = traceShadowTransmittance(P + Ng * EPS * 2.0, yDir, yDist);
        if (max(vis.r, max(vis.g, vis.b)) <= 0.0) {
            W = 0.0;
        }
    }

    // Stage 2: Unbiased Spatiotemporal Reservoir Reuse (center temporal + 2 spatial neighbors from prevReservoirs)
    if (canReusePrev) {
        float wComb = yPhat * W * M;
        float mComb = M;
        bool pickedNeighbor = false;

        int baseX = int(prevPixelIdx % width);
        int baseY = int(prevPixelIdx / width);

        for (int tap = 0; tap < 3; ++tap) {
            uint nIdx = prevPixelIdx;
            float maxTapM = 20.0;
            if (tap > 0) {
                float rad = 1.5 + 3.0 * rand01(rng);
                float ang = 2.0 * PI * rand01(rng);
                int nx = baseX + int(round(cos(ang) * rad));
                int ny = baseY + int(round(sin(ang) * rad));
                if (nx < tileXMin || ny < tileYMin || nx > tileXMax || ny > tileYMax) continue;
                nIdx = uint(ny) * width + uint(nx);
                if (prevIds[nIdx] != curIds) continue;
                vec4 nND = prevGbufNormalDepth[nIdx];
                if (nND.w > 5e4) continue;
                if (abs(nND.w - expectedPrevZ) > max(0.04 * expectedPrevZ, 0.03)) continue;
                float nnLen = length(nND.xyz);
                vec3 nNorm = (nnLen > 1e-4) ? (nND.xyz / nnLen) : N;
                if (dot(nNorm, N) < 0.90) continue;
                maxTapM = 4.0;
            }

            vec4 prevR = prevReservoirs[nIdx];
            uint pLight = floatBitsToUint(prevR.x);
            float pW = prevR.y;
            float pM = min(prevR.z, maxTapM);
            if (pLight >= numLights || pW <= 0.0 || pM <= 0.0 || isnan(pW) || isinf(pW)) continue;
            pW = min(pW, 64.0);

            vec2 pUv = unpackUnorm2x16(floatBitsToUint(prevR.w));
            vec3 pDir, pDiff, pSpec;
            float pDist;
            float pPhat = evalLightSampleUnshadowed(pLight, pUv, P, N, V, bsdf, pDir, pDist, pDiff, pSpec);
            // Bound reused reservoir energy so a grazing low-phat neighbor can never explode into a fireball!
            if (pPhat * pW > 24.0) {
                pW = 24.0 / max(pPhat, 1e-4);
            }
            float wPrev = pPhat * pW * pM;
            mComb += pM;
            if (wPrev > 0.0) {
                wComb += wPrev;
                if (rand01(rng) * wComb < wPrev) {
                    yLight = pLight;
                    yUv = pUv;
                    yPhat = pPhat;
                    yDir = pDir;
                    yDist = pDist;
                    yDiff = pDiff;
                    ySpec = pSpec;
                    pickedNeighbor = true;
                }
            }
        }

        if (wComb > 0.0 && yPhat > 1e-6) {
            if (pickedNeighbor) {
                vis = traceShadowTransmittance(P + Ng * EPS * 2.0, yDir, yDist);
                W = (max(vis.r, max(vis.g, vis.b)) > 0.0) ? (wComb / (mComb * yPhat)) : 0.0;
            } else {
                W = wComb / (mComb * yPhat);
            }
            W = min(W, 64.0);
            if (yPhat * W > 24.0) {
                W = 24.0 / max(yPhat, 1e-4);
            }
            M = mComb;
        }
    }

    outReservoir = vec4(
        uintBitsToFloat(yLight),
        W,
        min(M, 20.0),
        uintBitsToFloat(packUnorm2x16(clamp(yUv, vec2(0.0), vec2(1.0)))));

    vec3 diffAlb = (bsdf.sheenWeight > 1e-4) ? max(bsdf.albedo, vec3(0.05)) : bsdf.albedo;
    if (W > 0.0) {
        vec3 dC = yDiff * vis * W;
        vec3 sC = ySpec * vis * W;
        vec3 totC = dC * diffAlb + sC;
        float cLum = dot(totC, vec3(0.2126, 0.7152, 0.0722));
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
                vec3 hvis = traceShadowTransmittance(P + Ng * EPS * 2.0, hDir, 1e5);
                if (max(hvis.r, max(hvis.g, hvis.b)) > 0.0) {
                    vec3 dIrr, sp;
                    evalCookTorranceBRDFSplit(N, V, hDir, bsdf, dIrr, sp);
                    float pdfBrdf = evalBrdfPdf(N, V, hDir, bsdf);
                    float wMis = misPowerHeuristic(hPdf, pdfBrdf);
                    vec3 scaleH = (hRad * hvis * NdotL * wMis) / max(hPdf, 1e-6);
                    vec3 dC = dIrr * scaleH;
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

// ── ReSTIR-GI 1-Bounce Indirect Diffuse Reservoir Temporal Reuse ─────────────
void resolveRestirGiSample(
    bool giHitValid,
    vec3 giOrigPos,
    vec3 giOrigN,
    vec3 giOrigNg,
    vec3 giPrevWorldPos,
    ivec2 giOrigIds,
    float giOrigTHit,
    vec3 giDiffBeforeIndirect,
    vec3 giB0Scale,
    float giKdAoScalar,
    float giCos0,
    vec3 giSamplePos,
    vec3 giSampleNormal,
    bool restirGiHasPrev,
    bool temporalActive,
    bool isOrtho,
    uint frameIdx,
    uint pixelIdx,
    uint width,
    uint tileX0,
    uint tileY0,
    uint tileW,
    uint tileH,
    mat4 vPrevViewProj,
    vec3 vPrevCamPos,
    inout vec3 sampleDiffIrrad,
    inout float frameGiKdAoSum,
    inout uint frameGiEligibleCount,
    inout vec3 frameGiPass1Sum,
    inout bool savedGiValid,
    inout vec4 savedGiPosW,
    inout vec4 savedGiRadM,
    inout vec3 savedGiVisPos,
    inout vec3 savedGiSampleN,
    inout float savedGiWSum,
    inout float savedGiMSum,
    inout float savedGiWinPhat,
    inout uint rng) {
    frameGiKdAoSum += giKdAoScalar;
    frameGiEligibleCount += 1u;

    vec3 candRad = vec3(0.0);
    float candPhat = 0.0;
    float wSum = 0.0;
    float mSum = 1.0;
    vec3 winPos = giSamplePos;
    vec3 winSampleN = giSampleNormal;
    vec3 winRad = vec3(0.0);
    float winPhat = 0.0;
    bool reusedWinner = false;
    vec3 samplePass1Gi = vec3(0.0);

    if (giHitValid) {
        vec3 rawIndirect = max(sampleDiffIrrad - giDiffBeforeIndirect, vec3(0.0));
        samplePass1Gi = rawIndirect;
        vec3 safeScale = max(giB0Scale, vec3(1e-4));
        candRad = rawIndirect / safeScale;
        candPhat = dot(candRad, vec3(0.2126, 0.7152, 0.0722)) * giCos0 * INV_PI;
        float candSrcPdf = giCos0 * INV_PI;
        winRad = candRad;
        winPhat = candPhat;
        wSum = (candPhat > 1e-6) ? (candPhat / max(candSrcPdf, 1e-4)) : 0.0;
    }

    if (restirGiHasPrev) {
        uint prevGiIdx = pixelIdx;
        bool canGiPrev = false;
        float expPrevZ = giOrigTHit;
        if (frameIdx > 0u) {
            canGiPrev = true;
            prevGiIdx = pixelIdx;
        } else if (temporalActive) {
            canGiPrev = findPrevReprojectedPixel(
                giPrevWorldPos, giOrigN, giOrigIds, isOrtho, vPrevViewProj, vPrevCamPos,
                width, tileX0, tileY0, tileW, tileH, prevGiIdx, expPrevZ);
        }
        if (canGiPrev) {
            uint pBase = prevGiIdx * 4u;
            vec4 pPosW = prevGiReservoirs[pBase + 0u];
            vec4 pRadM = prevGiReservoirs[pBase + 1u];
            vec4 pVisN = prevGiReservoirs[pBase + 2u];
            float pW = clamp(pPosW.w, 0.0, 24.0);
            float pM = clamp(pRadM.w, 0.0, 10.0);
            if (pM >= 0.5 && pW > 1e-6) {
                vec3 toS = pPosW.xyz - giOrigPos;
                float sDist = length(toS);
                if (sDist >= 0.08) {
                    vec3 sDir = toS / sDist;
                    float sCos = dot(giOrigN, sDir);
                    if (sCos > 0.05) {
                        vec3 pSampleN = unpackOctNormal(floatBitsToUint(pVisN.w));
                        float jac = computeGiJacobian(pVisN.xyz, giOrigPos, pPosW.xyz, pSampleN);
                        if (jac > 0.0) {
                            float pPhat = dot(pRadM.rgb, vec3(0.2126, 0.7152, 0.0722)) * sCos * INV_PI;
                            float wCand = pPhat * jac * pW * pM;
                            wSum += wCand;
                            mSum += pM;
                            if (wCand > 0.0 && rand01(rng) * wSum < wCand) {
                                winPos = pPosW.xyz;
                                winSampleN = pSampleN;
                                winRad = pRadM.rgb;
                                winPhat = pPhat;
                                reusedWinner = true;
                            }
                        }
                    }
                }
            } else if (pM >= 0.5) {
                // Valid empty/sky temporal sample still contributes to M (prevents outdoor bias)
                mSum += min(pM, 6.0);
            }
        }
    }

    float finalW = (winPhat > 1e-6 && mSum > 0.5)
        ? clamp(wSum / max(mSum * winPhat, 1e-6), 0.0, 24.0)
        : 0.0;
    if (reusedWinner && finalW > 0.0) {
        vec3 toW = winPos - giOrigPos;
        float wDist = length(toW);
        vec3 wDir = toW / max(wDist, 1e-5);
        vec3 visGi = traceShadowTransmittance(
            giOrigPos + giOrigNg * EPS * 2.0,
            wDir,
            max(wDist - max(wDist * 2e-3, EPS * 12.0), EPS));
        if (max(visGi.r, max(visGi.g, visGi.b)) <= 1e-4) {
            finalW = 0.0;
            if (giHitValid) {
                sampleDiffIrrad = giDiffBeforeIndirect;
                samplePass1Gi = vec3(0.0);
            }
        } else {
            float wCos = max(dot(giOrigN, wDir), 0.0);
            vec3 giContrib = giB0Scale * winRad * visGi * (wCos * INV_PI * finalW);
            float gLum = dot(giContrib, vec3(0.2126, 0.7152, 0.0722));
            if (gLum > 12.0) giContrib *= (12.0 / gLum);
            if (giHitValid) {
                sampleDiffIrrad = giDiffBeforeIndirect + giContrib;
            } else {
                sampleDiffIrrad += giContrib;
            }
            samplePass1Gi = giContrib;
        }
    } else if (reusedWinner && finalW <= 0.0) {
        if (giHitValid) {
            sampleDiffIrrad = giDiffBeforeIndirect;
            samplePass1Gi = vec3(0.0);
        }
    }
    frameGiPass1Sum += samplePass1Gi;

    // Combine all spp samples' reservoirs into per-pixel reservoir via RIS
    float sW = (winPhat > 1e-6 && finalW > 0.0) ? (winPhat * finalW * mSum) : 0.0;
    savedGiWSum += sW;
    savedGiMSum += mSum;
    if (!savedGiValid) {
        savedGiVisPos = giOrigPos;
        savedGiPosW = vec4(winPos, finalW);
        savedGiRadM = vec4(winRad, min(mSum, 12.0));
        savedGiSampleN = winSampleN;
        savedGiWinPhat = winPhat;
        savedGiValid = true;
    } else if (sW > 0.0 && rand01(rng) * savedGiWSum < sW) {
        savedGiVisPos = giOrigPos;
        savedGiPosW.xyz = winPos;
        savedGiRadM.rgb = winRad;
        savedGiSampleN = winSampleN;
        savedGiWinPhat = winPhat;
    }
}

// ── Static Progressive Accumulation (Exact MC + Silhouette-Safe G-Buffer) ───
void accumulateStaticHistory(
    uint pixelIdx,
    uint frameIdx,
    bool prevFrameWasTemporal,
    bool useCameraWideJitter,
    bool pixelIsGlass,
    vec3 frameRadiance,
    vec3 frameDiff,
    vec3 frameSpec,
    vec3 frameDiffRad,
    vec3 frameSpecRad,
    vec3 frameEmit,
    float curDiffLum,
    float curSpecLum,
    float avgSpecHitDist,
    vec4 frameNormalDist,
    vec4 frameAlbedoRough,
    vec4 frameSpecAlbedoMetal,
    inout vec3 avgLin,
    inout float staticFrames,
    inout vec3 avgDiff,
    inout float diffHistLen,
    inout float usedAlphaD,
    inout float diffM1,
    inout float diffM2,
    inout vec3 avgSpec,
    inout float specHistLen,
    inout float specM1,
    inout float specM2,
    inout vec4 outND,
    inout vec4 outAR,
    inout vec4 outSA,
    inout vec4 outEmit) {
    // 1. accumPixels is 100% EXACT unbiased progressive Monte Carlo (1 / (frameIdx + 1)) for OIDN & raw mode!
    vec4 prevTot = accumPixels[pixelIdx];
    staticFrames = float(frameIdx + 1u);
    float alphaStatic = 1.0 / staticFrames;
    avgLin = mix(prevTot.rgb, frameRadiance, alphaStatic);

    // 2. Silhouette-safe progressive G-buffer + split channel accumulation
    //    (never mix sky sentinel 1e5 or sky albedo with valid geometry coverage!)
    vec4 prevND = gbufNormalDepth[pixelIdx];
    vec4 prevAR = gbufAlbedo[pixelIdx];
    vec4 prevSA = gbufSpecAlbedo[pixelIdx];
    vec4 prevEm = emitGbuf[pixelIdx];
    bool prevWasSky = prevND.w > 5e4;
    bool curIsSky = frameNormalDist.w > 5e4;

    vec4 prevD = prevDiffAccum[pixelIdx];
    vec4 prevS = prevSpecAccum[pixelIdx];
    vec4 prevM = prevMoments[pixelIdx];
    if (!prevWasSky && !curIsSky) {
        // Check whether current Halton-jittered sample hits the SAME continuous surface as history.
        // When post-denoise DLAA/TAAU (useCameraWideJitter) steps across a silhouette edge between
        // two objects (e.g. foreground glass vs background wall), NEVER mix them in the denoiser
        // buffers -> keep each frame 100% pure single-surface and let DLAA/TAAU resolve crisp AA!
        bool prevIsGlass = (prevSA.a < -0.5);
        bool sameSurf = (abs(frameNormalDist.w - prevND.w) <= max(0.04 * min(prevND.w, frameNormalDist.w), 0.03))
            && (dot(prevND.xyz, frameNormalDist.xyz) >= 0.75)
            && (prevIsGlass == pixelIsGlass)
            && (abs(prevAR.a - frameAlbedoRough.a) < 0.25);

        if (useCameraWideJitter && !sameSurf) {
            avgDiff = frameDiff;
            avgSpec = frameSpec;
            diffHistLen = 1.0;
            specHistLen = 1.0;
            usedAlphaD = 1.0;
            diffM1 = curDiffLum;
            diffM2 = curDiffLum * curDiffLum;
            specM1 = curSpecLum;
            specM2 = curSpecLum * curSpecLum;
            outND = frameNormalDist;
            outAR = frameAlbedoRough;
            outSA = frameSpecAlbedoMetal;
            outEmit = vec4(frameEmit, avgSpecHitDist);
        } else {
            float baseDiffLen = (frameIdx == 1u && prevFrameWasTemporal) ? min(prevD.a, 2.0) : prevD.a;
            float baseSpecLen = (frameIdx == 1u && prevFrameWasTemporal) ? min(prevS.a, 2.0) : prevS.a;
            diffHistLen = baseDiffLen + 1.0;
            specHistLen = baseSpecLen + 1.0;
            float aD = 1.0 / diffHistLen;
            float aS = 1.0 / specHistLen;
            usedAlphaD = aD;
            vec3 outDiffAlb = mix(prevAR.rgb, frameAlbedoRough.rgb, alphaStatic);
            vec3 outSpecAlb = mix(prevSA.rgb, frameSpecAlbedoMetal.rgb, alphaStatic);
            vec3 avgDiffRad = mix(prevD.rgb * prevAR.rgb, frameDiffRad, aD);
            vec3 avgSpecRad = mix(prevS.rgb * prevSA.rgb, frameSpecRad, aS);
            avgDiff = vec3(
                (outDiffAlb.r > 1e-4) ? (avgDiffRad.r / outDiffAlb.r) : 0.0,
                (outDiffAlb.g > 1e-4) ? (avgDiffRad.g / outDiffAlb.g) : 0.0,
                (outDiffAlb.b > 1e-4) ? (avgDiffRad.b / outDiffAlb.b) : 0.0);
            avgSpec = vec3(
                (outSpecAlb.r > 1e-4) ? (avgSpecRad.r / outSpecAlb.r) : 0.0,
                (outSpecAlb.g > 1e-4) ? (avgSpecRad.g / outSpecAlb.g) : 0.0,
                (outSpecAlb.b > 1e-4) ? (avgSpecRad.b / outSpecAlb.b) : 0.0);
            diffM1 = mix(prevM.x, curDiffLum, aD);
            diffM2 = mix(prevM.y, curDiffLum * curDiffLum, aD);
            specM1 = mix(prevM.z, curSpecLum, aS);
            specM2 = mix(prevM.w, curSpecLum * curSpecLum, aS);

            if (sameSurf) {
                outND = mix(prevND, frameNormalDist, alphaStatic);
                float onLen = length(outND.xyz);
                if (onLen > 1e-4) outND.xyz /= onLen;
                outAR = vec4(outDiffAlb, mix(prevAR.a, frameAlbedoRough.a, alphaStatic));
                outSA = vec4(outSpecAlb, pixelIsGlass ? -1.0 : mix(max(prevSA.a, 0.0), max(frameSpecAlbedoMetal.a, 0.0), alphaStatic));
            } else if (frameNormalDist.w < prevND.w) {
                outND = frameNormalDist;
                outAR = vec4(outDiffAlb, frameAlbedoRough.a);
                outSA = vec4(outSpecAlb, pixelIsGlass ? -1.0 : max(frameSpecAlbedoMetal.a, 0.0));
            } else {
                outND = prevND;
                outAR = vec4(outDiffAlb, prevAR.a);
                outSA = vec4(outSpecAlb, prevIsGlass ? -1.0 : max(prevSA.a, 0.0));
            }
            float blendedHitDist = (prevEm.a < 500.0 && avgSpecHitDist < 500.0)
                ? mix(prevEm.a, avgSpecHitDist, alphaStatic)
                : min(prevEm.a, avgSpecHitDist);
            outEmit = vec4(mix(prevEm.rgb, frameEmit, alphaStatic), blendedHitDist);
        }
    } else if (!curIsSky) {
        // Transition from pure sky -> partial geometry coverage on silhouette pixel
        avgDiff = frameDiff;
        avgSpec = frameSpec;
        diffHistLen = 1.0;
        specHistLen = 1.0;
        outND = frameNormalDist;
        outAR = vec4(frameAlbedoRough.rgb * alphaStatic, frameAlbedoRough.a);
        outSA = vec4(frameSpecAlbedoMetal.rgb * alphaStatic, frameSpecAlbedoMetal.a);
        outEmit = vec4(mix(prevEm.rgb, frameEmit, alphaStatic), avgSpecHitDist);
    } else if (!prevWasSky) {
        // Current frame missed geometry on silhouette pixel: preserve geometry irradiance, decay coverage
        avgDiff = prevD.rgb;
        avgSpec = prevS.rgb;
        diffHistLen = prevD.a;
        specHistLen = prevS.a;
        diffM1 = prevM.x;
        diffM2 = prevM.y;
        specM1 = prevM.z;
        specM2 = prevM.w;
        outND = prevND;
        outAR = vec4(prevAR.rgb * (1.0 - alphaStatic), prevAR.a);
        outSA = vec4(prevSA.rgb * (1.0 - alphaStatic), prevSA.a);
        outEmit = vec4(mix(prevEm.rgb, frameEmit, alphaStatic), prevEm.a);
    } else {
        outND = prevND;
        outAR = mix(prevAR, frameAlbedoRough, alphaStatic);
        outSA = vec4(0.0);
        outEmit = vec4(mix(prevEm.rgb, frameEmit, alphaStatic), 1e4);
    }
}

// ── Interactive Temporal Reprojection (Surface + Virtual Specular Motion) ────
void reprojectTemporalHistory(
    vec3 primaryHitPos,
    vec3 primaryPrevWorldPos,
    vec3 primaryRayDir,
    ivec2 primaryIds,
    bool primaryMoved,
    bool pixelIsGlass,
    bool isOrtho,
    mat4 vPrevViewProj,
    vec3 vPrevCamPos,
    uint width,
    uint tileX0,
    uint tileY0,
    uint tileW,
    uint tileH,
    int tileXMin,
    int tileYMin,
    int tileXMax,
    int tileYMax,
    vec4 frameNormalDist,
    vec4 frameAlbedoRough,
    float avgSpecHitDist,
    float minSpecHitDist,
    vec3 frameDiff,
    vec3 frameSpec,
    float curDiffLum,
    float curSpecLum,
    inout vec3 avgDiff,
    inout float diffHistLen,
    inout float usedAlphaD,
    inout float diffM1,
    inout float diffM2,
    inout vec3 avgSpec,
    inout float specHistLen,
    inout float specM1,
    inout float specM2) {
    // Split Surface Motion Vector (Diffuse + Specular fallback) + Virtual Motion Vector (Specular reflections)!
    vec4 prevClip = vPrevViewProj * vec4(primaryPrevWorldPos, 1.0);
    bool validW = isOrtho ? (abs(prevClip.w) > 1e-6) : (prevClip.w > 1e-6);
    float cnLen = length(frameNormalDist.xyz);
    vec3 curN = (cnLen > 1e-4) ? (frameNormalDist.xyz / cnLen) : vec3(0.0, 0.0, 1.0);
    float minNormalDot = primaryMoved ? 0.88 : 0.96;

    bool surfSpecValid = false;
    vec3 surfHistSpec = vec3(0.0);
    float surfHistSpecLen = 0.0;
    vec2 surfHistSpecMom = vec2(0.0);

    if (validW) {
        vec2 prevNdc = prevClip.xy / prevClip.w;
        float pu = prevNdc.x * 0.5 + 0.5;
        float pv = 0.5 - prevNdc.y * 0.5;
        if (uCam.counts.z != 0u) {
            pv = 1.0 - pv;
        }
        float px = pu * float(tileW) - 0.5;
        float py = pv * float(tileH) - 0.5;
        if (px >= -0.5 && py >= -0.5 && px <= float(tileW) - 0.5 && py <= float(tileH) - 0.5) {
            int x0 = int(tileX0) + int(floor(px));
            int y0 = int(tileY0) + int(floor(py));
            float fx = clamp(px - floor(px), 0.0, 1.0);
            float fy = clamp(py - floor(py), 0.0, 1.0);

            // Fixed camera-motion depth validation: ALWAYS measure against previous camera position/plane!
            float expectedPrevZ = computeExpectedPrevZ(primaryPrevWorldPos, prevClip, isOrtho, vPrevViewProj, vPrevCamPos);

            vec3 histDiff = vec3(0.0);
            float histDiffLen = 0.0;
            vec2 histDiffMom = vec2(0.0);
            vec3 histSpec = vec3(0.0);
            float histSpecLen = 0.0;
            vec2 histSpecMom = vec2(0.0);
            float wTotal = 0.0;

            for (int dy = 0; dy <= 1; ++dy) {
                int sy = y0 + dy;
                if (sy < tileYMin || sy > tileYMax) continue;
                float wy = (dy == 0) ? (1.0 - fy) : fy;
                for (int dx = 0; dx <= 1; ++dx) {
                    int sx = x0 + dx;
                    if (sx < tileXMin || sx > tileXMax) continue;
                    float wx = (dx == 0) ? (1.0 - fx) : fx;
                    uint sIdx = uint(sy) * width + uint(sx);

                    if (prevIds[sIdx] != primaryIds) continue;
                    vec4 pND = prevGbufNormalDepth[sIdx];
                    if (pND.w > 5e4) continue;
                    if (abs(pND.w - expectedPrevZ) > max(0.03 * expectedPrevZ, 0.02)) continue;
                    float pnLen = length(pND.xyz);
                    vec3 prevN = (pnLen > 1e-4) ? (pND.xyz / pnLen) : curN;
                    if (dot(prevN, curN) < minNormalDot) continue;

                    vec4 pD = prevDiffAccum[sIdx];
                    vec4 pS = prevSpecAccum[sIdx];
                    if (pD.a <= 0.0 || any(isnan(pD.rgb)) || any(isinf(pD.rgb)) ||
                        any(isnan(pS.rgb)) || any(isinf(pS.rgb))) continue;
                    vec4 pM = prevMoments[sIdx];
                    float w = wx * wy;
                    histDiff += pD.rgb * w;
                    histDiffLen += pD.a * w;
                    histDiffMom += pM.xy * w;
                    histSpec += pS.rgb * w;
                    histSpecLen += pS.a * w;
                    histSpecMom += pM.zw * w;
                    wTotal += w;
                }
            }

            if (wTotal > 1e-3) {
                histDiff /= wTotal;
                histDiffLen /= wTotal;
                histDiffMom /= wTotal;
                float histDLum = dot(histDiff, vec3(0.2126, 0.7152, 0.0722));
                float histDStd = sqrt(max(histDiffMom.y - histDiffMom.x * histDiffMom.x, 0.0));
                if (abs(histDLum - curDiffLum) > max(3.5 * histDStd + 0.35 * max(curDiffLum, 0.12), 0.25)) {
                    histDiffLen = min(histDiffLen, 2.0);
                }
                diffHistLen = min(histDiffLen + 1.0, 16.0);
                float alphaD = max(1.0 / diffHistLen, 0.08);
                usedAlphaD = alphaD;
                avgDiff = mix(histDiff, frameDiff, alphaD);
                diffM1 = mix(histDiffMom.x, curDiffLum, alphaD);
                diffM2 = mix(histDiffMom.y, curDiffLum * curDiffLum, alphaD);

                surfHistSpec = histSpec / wTotal;
                surfHistSpecLen = histSpecLen / wTotal;
                surfHistSpecMom = histSpecMom / wTotal;
                surfSpecValid = true;
            }
        }
    }

    // Virtual Motion Vector reprojection for specular reflections on flat/planar static reflectors!
    // Virtual reflected point P_virt = P0 + primaryRayDir * specHitDist tracks exact reflection parallax
    // (works for both near-field geometry reflections and distant sky reflections!).
    bool useVirtSpec = false;
    vec3 virtHistSpec = vec3(0.0);
    float virtHistSpecLen = 0.0;
    vec2 virtHistSpecMom = vec2(0.0);
    float rough0 = frameAlbedoRough.a;
    if (!primaryMoved && !pixelIsGlass && !isOrtho && rough0 < 0.35 && avgSpecHitDist > 0.02) {
        float virtDist = min(avgSpecHitDist, 1000.0);
        vec3 virtualPos = primaryHitPos + primaryRayDir * virtDist;
        vec4 vClip = vPrevViewProj * vec4(virtualPos, 1.0);
        if (vClip.w > 1e-6) {
            vec2 vNdc = vClip.xy / vClip.w;
            float vu = vNdc.x * 0.5 + 0.5;
            float vv = 0.5 - vNdc.y * 0.5;
            if (uCam.counts.z != 0u) vv = 1.0 - vv;
            float vpx = vu * float(tileW) - 0.5;
            float vpy = vv * float(tileH) - 0.5;
            if (vpx >= -0.5 && vpy >= -0.5 && vpx <= float(tileW) - 0.5 && vpy <= float(tileH) - 0.5) {
                int vx0 = int(tileX0) + int(floor(vpx));
                int vy0 = int(tileY0) + int(floor(vpy));
                float vfx = clamp(vpx - floor(vpx), 0.0, 1.0);
                float vfy = clamp(vpy - floor(vpy), 0.0, 1.0);
                float vwTotal = 0.0;
                for (int dy = 0; dy <= 1; ++dy) {
                    int sy = vy0 + dy;
                    if (sy < tileYMin || sy > tileYMax) continue;
                    float wy = (dy == 0) ? (1.0 - vfy) : vfy;
                    for (int dx = 0; dx <= 1; ++dx) {
                        int sx = vx0 + dx;
                        if (sx < tileXMin || sx > tileXMax) continue;
                        float wx = (dx == 0) ? (1.0 - vfx) : vfx;
                        uint sIdx = uint(sy) * width + uint(sx);
                        if (prevIds[sIdx] != primaryIds) continue;
                        vec4 pND = prevGbufNormalDepth[sIdx];
                        if (pND.w > 5e4) continue;
                        float pnLen = length(pND.xyz);
                        vec3 prevN = (pnLen > 1e-4) ? (pND.xyz / pnLen) : curN;
                        // Strict coplanar check: accepts flat floors & brushed panels, falls back on curved spheres!
                        if (dot(prevN, curN) < 0.985) continue;
                        vec4 pS = prevSpecAccum[sIdx];
                        if (pS.a <= 0.0 || any(isnan(pS.rgb)) || any(isinf(pS.rgb))) continue;
                        float w = wx * wy;
                        virtHistSpec += pS.rgb * w;
                        virtHistSpecLen += pS.a * w;
                        virtHistSpecMom += prevMoments[sIdx].zw * w;
                        vwTotal += w;
                    }
                }
                if (vwTotal > 0.25) {
                    virtHistSpec /= vwTotal;
                    virtHistSpecLen /= vwTotal;
                    virtHistSpecMom /= vwTotal;
                    useVirtSpec = true;
                }
            }
        }
    }

    if (useVirtSpec || surfSpecValid) {
        vec3 hSpec = useVirtSpec ? virtHistSpec : surfHistSpec;
        float hLen = useVirtSpec ? virtHistSpecLen : surfHistSpecLen;
        vec2 hMom = useVirtSpec ? virtHistSpecMom : surfHistSpecMom;
        bool isVerySmooth = pixelIsGlass || (rough0 < 0.08);
        // Parallax-aware moving-mirror / moving-glass disocclusion:
        // On a moving curved mirror or refractive glass sphere, distant sky reflections (minSpecHitDist >= 500m)
        // stay coherent on the sphere's skin, while near-field floor/object reflections & refractions shift by
        // moveDist / hitDist radians every frame -> cap temporal history by parallax so tile lines NEVER smear!
        float specParallax = 0.0;
        if (primaryMoved && !useVirtSpec && isVerySmooth && minSpecHitDist < 50.0) {
            float moveDist = length(primaryHitPos - primaryPrevWorldPos);
            specParallax = moveDist / max(minSpecHitDist, 0.12);
        }
        if (specParallax > 0.018) {
            // Near-field moving reflection/refraction shifted significantly -> fresh crisp sample, zero smear!
            specHistLen = 1.0;
            avgSpec = frameSpec;
            specM1 = curSpecLum;
            specM2 = curSpecLum * curSpecLum;
        } else {
            float hSLum = dot(hSpec, vec3(0.2126, 0.7152, 0.0722));
            float hSStd = sqrt(max(hMom.y - hMom.x * hMom.x, 0.0));
            float maxSAllow = isVerySmooth
                ? max(3.6 * hSStd + 0.35 * max(curSpecLum, 0.18), 0.28)
                : max(3.2 * hSStd + 0.30 * max(curSpecLum, 0.12), 0.24);
            if (abs(hSLum - curSpecLum) > maxSAllow) {
                hLen = min(hLen, 2.0);
            }
            float smoothMaxHist = primaryMoved
                ? mix(7.0, 1.5, smoothstep(0.004, 0.018, specParallax))
                : 10.0;
            float maxSHist = isVerySmooth ? smoothMaxHist : (rough0 < 0.30 ? (primaryMoved ? 8.0 : 12.0) : 14.0);
            float minSAlpha = isVerySmooth ? max(1.0 / maxSHist, primaryMoved ? 0.14 : 0.10) : (rough0 < 0.30 ? (primaryMoved ? 0.14 : 0.10) : 0.08);
            specHistLen = min(hLen + 1.0, maxSHist);
            float alphaS = max(1.0 / specHistLen, minSAlpha);
            avgSpec = mix(hSpec, frameSpec, alphaS);
            specM1 = mix(hMom.x, curSpecLum, alphaS);
            specM2 = mix(hMom.y, curSpecLum * curSpecLum, alphaS);
        }
    }
}

#endif // ISAAC_RADEON_INCLUDE_PT_RESTIR_GLSL
