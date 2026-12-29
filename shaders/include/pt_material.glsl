// Copyright 2026 isaac-radeon-bridge contributors
// SPDX-License-Identifier: Apache-2.0
//
// Canonical bindless material, UV / uv2 / <UDIM> / box-projection sampling,
// per-triangle material resolution, alpha-cutout testing, HDRI/sky evaluation,
// and surface PBR/emissive evaluation shared between `radeon-pathtracer.comp`
// and `radeon-pathtracer-gbuf-primary.comp` (single source of truth).
//
// REQUIREMENT: Include this header AFTER declaring the shader's descriptor
// bindings with canonical names: uCam, vertices, normals, indices, instances,
// materials, triMaterialIds, displayColors, texMeta, uTextures, uvs1,
// udimTiles, lights. No `layout(binding=..)` numbers are hardcoded here.

#ifndef ISAAC_RADEON_INCLUDE_PT_MATERIAL_GLSL
#define ISAAC_RADEON_INCLUDE_PT_MATERIAL_GLSL

// ── Hardware Trilinear Bindless VkImage Texture Sampling (HioImage + UDIM + Multi-UV) ──
int resolveTexId(int texId, inout vec2 uv) {
    if (texId >= 0) return texId;
    if (texId <= -2) {
        uint udimIdx = uint(-(texId + 2));
        int uTile = int(floor(uv.x));
        int vTile = int(floor(uv.y));
        if (uTile < 0 || uTile >= 10 || vTile < 0 || vTile >= 10) return -1;
        uint lutIdx = udimIdx * 100u + uint(vTile * 10 + uTile);
        int resolved = (lutIdx < uint(udimTiles.length())) ? udimTiles[lutIdx] : -1;
        uv = fract(uv);
        return resolved;
    }
    return -1;
}

vec4 sampleTex2DMip(int texId, vec2 uv, bool clampV, float lod) {
    vec2 sUv = uv;
    int tid = resolveTexId(texId, sUv);
    if (tid < 0 || tid >= uCam.hdriParams.y || tid >= 1024) return vec4(1.0);
    if (clampV) sUv.y = clamp(sUv.y, 0.0, 1.0);
    return textureLod(uTextures[nonuniformEXT(tid)], sUv, max(lod, 0.0));
}

vec4 sampleTex2D(int texId, vec2 uv, bool clampV) {
    return sampleTex2DMip(texId, uv, clampV, 0.0);
}

vec2 applyUvXform(uint matId, int slot, vec2 uv) {
    int i = slot * 2;
    vec3 p = vec3(uv, 1.0);
    return vec2(dot(materials[matId].uvXform[i].xyz, p), dot(materials[matId].uvXform[i + 1].xyz, p));
}

float uvXformScale(uint matId, int slot) {
    int i = slot * 2;
    vec2 a = materials[matId].uvXform[i].xy;
    vec2 b = materials[matId].uvXform[i + 1].xy;
    return sqrt(max(abs(a.x * b.y - a.y * b.x), 1e-6));
}

vec4 sampleSlotTexMip(
    int rawTexId,
    uint matId,
    int xformSlot,
    vec2 uvPrimary,
    vec2 uvSecondary,
    uint uvSetMaskBit,
    float uvFootprint,
    float bounceLodBias,
    out float outLod) {
    vec2 baseUv = ((materials[matId].opacityFlags & uvSetMaskBit) != 0u) ? uvSecondary : uvPrimary;
    vec2 sUv = applyUvXform(matId, xformSlot, baseUv);
    int tid = resolveTexId(rawTexId, sUv);
    if (tid < 0 || tid >= uCam.hdriParams.y || tid >= 1024) {
        outLod = 0.0;
        return vec4(1.0);
    }
    uvec4 tm = texMeta[tid];
    float xScale = uvXformScale(matId, xformSlot);
    outLod = log2(max(uvFootprint * xScale * float(max(tm.y, tm.z)), 1.0)) + bounceLodBias;
    return textureLod(uTextures[nonuniformEXT(tid)], sUv, max(outLod, 0.0));
}

// Single source of truth: instanceInfoFlags() sets bit 8u when triMaterialIds is valid.
uint resolveTriMaterialId(uint instIdx, uint indexOffset, uint primIdx) {
    if ((instances[instIdx].flags & 8u) == 0u) {
        return instances[instIdx].materialId;
    }
    return triMaterialIds[(indexOffset / 3u) + primIdx];
}

bool checkCandidateAlpha(uint instIdx, uint primIdx, vec2 bary) {
    uint idxOff = instances[instIdx].indexOffset;
    uint matId = resolveTriMaterialId(instIdx, idxOff, primIdx);
    uint opFlags = materials[matId].opacityFlags;
    if ((opFlags & 1u) == 0u) return true;

    uint vOff = instances[instIdx].vertexOffset;
    float w0 = 1.0 - bary.x - bary.y;
    uint i0 = indices[idxOff + primIdx * 3u + 0u] + vOff;
    uint i1 = indices[idxOff + primIdx * 3u + 1u] + vOff;
    uint i2 = indices[idxOff + primIdx * 3u + 2u] + vOff;
    vec2 uv0 = vec2(vertices[i0].w, normals[i0].w);
    vec2 uv1 = vec2(vertices[i1].w, normals[i1].w);
    vec2 uv2 = vec2(vertices[i2].w, normals[i2].w);
    vec2 uv = uv0 * w0 + uv1 * bary.x + uv2 * bary.y;

    float alphaVal = materials[matId].opacityConst;
    int opTexId = materials[matId].opacityTexId;
    if (opTexId != -1) {
        vec2 opBaseUv = uv;
        if ((opFlags & 16384u) != 0u) {
            vec3 p0 = vertices[i0].xyz;
            vec3 p1 = vertices[i1].xyz;
            vec3 p2 = vertices[i2].xyz;
            vec3 pLoc = p0 * w0 + p1 * bary.x + p2 * bary.y;
            vec3 ngL = cross(p1 - p0, p2 - p0);
            if ((opFlags & 32768u) != 0u) {
                InstanceData ci = instances[instIdx];
                vec3 pW = vec3(
                    dot(ci.modelRow0.xyz, pLoc) + ci.modelRow0.w,
                    dot(ci.modelRow1.xyz, pLoc) + ci.modelRow1.w,
                    dot(ci.modelRow2.xyz, pLoc) + ci.modelRow2.w);
                mat3 nMat = transpose(mat3(ci.normalRow0.xyz, ci.normalRow1.xyz, ci.normalRow2.xyz));
                opBaseUv = boxProjectUv(pW, nMat * ngL);
            } else {
                opBaseUv = boxProjectUv(pLoc, ngL);
            }
        } else if ((opFlags & 2048u) != 0u && (instances[instIdx].flags & 4u) != 0u) {
            opBaseUv = uvs1[i0] * w0 + uvs1[i1] * bary.x + uvs1[i2] * bary.y;
        }
        vec2 opUv = applyUvXform(matId, 4, opBaseUv);
        alphaVal = opacityMono(sampleTex2D(opTexId, opUv, false), (opFlags >> 1u) & 3u);
    }
    return alphaVal >= materials[matId].opacityThreshold;
}

mat3 envToWorldMat() {
    return mat3(uCam.domeEnvX.xyz, uCam.domeEnvY.xyz, uCam.domeEnvZ.xyz);
}

// ── Sky / HDRI DomeLight Environment Evaluation ──────────────────────────────
vec3 evalEnvironment(vec3 dir, bool isPrimary, bool allowDistantSun) {
    bool stageZUp = (uCam.counts.w & 1u) != 0u;
    bool domeLocalZUp = (uCam.counts.w & 4u) != 0u;
    vec3 env = vec3(0.0);

    if (uCam.hdriParams.x >= 0) {
        vec3 dEnv = normalize(transpose(envToWorldMat()) * dir);
        float phi = domeLocalZUp ? atan(dEnv.y, dEnv.x) : atan(dEnv.z, dEnv.x);
        float up = clamp(domeLocalZUp ? dEnv.z : dEnv.y, -1.0, 1.0);
        float u = fract(phi * (0.5 * INV_PI) + 0.5);
        float v = acos(up) * INV_PI;
        vec3 hdri = sampleTex2D(uCam.hdriParams.x, vec2(u, v), true).rgb;
        env = hdri * uCam.envParams.rgb;
    } else {
        float up = stageZUp ? dir.z : dir.y;
        vec3 groundCol = vec3(0.08, 0.085, 0.095);
        vec3 horizonCol = vec3(0.62, 0.72, 0.86);
        vec3 zenithCol = vec3(0.14, 0.30, 0.62);
        vec3 skyUpper = mix(horizonCol, zenithCol, pow(clamp(up, 0.0, 1.0), 0.55));
        vec3 skyLower = mix(horizonCol * 0.52, groundCol, pow(clamp(-up, 0.0, 1.0), 0.45));
        vec3 sky = mix(skyLower, skyUpper, smoothstep(-0.07, 0.07, up));
        env = sky * uCam.envParams.rgb;
    }

    if (allowDistantSun) {
        uint numLights = min(uCam.counts.x, 512u);
        for (uint i = 0u; i < numLights; ++i) {
            LightData L = lights[i];
            if (L.sizeParams.w < 0.5) continue;
            int ltype = int(L.posDirType.w + 0.5);
            if (ltype == 0) {
                vec3 sunDir = normalize(L.posDirType.xyz);
                float cosAng = dot(dir, sunDir);
                float sinHalf = max(L.sizeParams.x, 0.008);
                float cosDisc = sqrt(max(0.0, 1.0 - sinHalf * sinHalf));
                if (cosAng > cosDisc) {
                    env += L.colorIntensity.rgb * L.colorIntensity.a * (isPrimary ? 2.5 : 1.0);
                } else if (cosAng > 0.9) {
                    float halo = pow(clamp((cosAng - 0.9) / 0.1, 0.0, 1.0), 12.0);
                    env += L.colorIntensity.rgb * L.colorIntensity.a * halo * 0.18;
                }
            }
        }
    }
    return env;
}

// ── Canonical Surface Material & Normal-Map Evaluation ───────────────────────
struct PtSurfaceEval {
    uint matId;
    uint mOpFlags;
    ivec4 mTexIds;
    ivec4 mExtraTex;
    vec4 mAniso;
    vec4 mSss;
    vec3 albedo;
    float metallic;
    float roughness;
    float ior;
    float transmission;
    float clearcoat;
    float surfAo;
    float bumpFactor;
    float anisotropy;
    float sssWeight;
    float sssRadius;
    float sheenWeight;
    vec3 Nmacro;
    vec3 Nface;
    vec3 surfT;
    vec3 surfB;
    vec2 uv;
    vec2 uvSec;
    float uvFootprint;
    vec3 emissive;
    vec3 primaryDiffAlbedo;
    vec3 primarySpecAlbedo;
    vec3 gbufN;
    bool isGlass;
};

PtSurfaceEval evalSurfaceMaterial(
    uint instIdx,
    InstanceData inst,
    uint primIdx,
    uint i0, uint i1, uint i2,
    vec4 v0, vec4 v1, vec4 v2,
    vec4 n0, vec4 n1, vec4 n2,
    vec2 bary,
    float w0,
    vec3 e1, vec3 e2,
    vec3 ngLocal,
    mat3 modelMat,
    vec3 Ng,
    vec3 NgFace,
    vec3 NfaceIn,
    vec3 rayDir,
    float coneDiam,
    float bounceLodBias) {
    PtSurfaceEval s;
    vec2 uv0 = vec2(v0.w, n0.w);
    vec2 uv1 = vec2(v1.w, n1.w);
    vec2 uv2 = vec2(v2.w, n2.w);
    vec2 uv = uv0 * w0 + uv1 * bary.x + uv2 * bary.y;
    bool hasUv1 = ((inst.flags & 4u) != 0u);
    vec2 uvSec0 = hasUv1 ? uvs1[i0] : uv0;
    vec2 uvSec1 = hasUv1 ? uvs1[i1] : uv1;
    vec2 uvSec2 = hasUv1 ? uvs1[i2] : uv2;
    vec2 uvSec = hasUv1 ? (uvSec0 * w0 + uvSec1 * bary.x + uvSec2 * bary.y) : uv;

    uint matId = resolveTriMaterialId(instIdx, inst.indexOffset, primIdx);
    vec4 mAlbMet = materials[matId].albedoMetallic;
    vec4 mRghIor = materials[matId].roughnessIorTrans;
    ivec4 mTexIds = materials[matId].texIds;
    uint mOpFlags = materials[matId].opacityFlags;
    vec3 albedo = mAlbMet.rgb;
    float metallic = clamp(mAlbMet.a, 0.0, 1.0);
    float roughness = clamp(mRghIor.x, 0.02, 1.0);
    float ior = max(mRghIor.y, 1.01);
    float transmission = clamp(mRghIor.z, 0.0, 1.0);
    float clearcoat = clamp(mRghIor.w, 0.0, 1.0);

    if ((mOpFlags & 16384u) != 0u) {
        if ((mOpFlags & 32768u) != 0u) {
            vec3 mTrans = vec3(inst.modelRow0.w, inst.modelRow1.w, inst.modelRow2.w);
            vec3 wp0 = modelMat * v0.xyz + mTrans;
            vec3 wp1 = modelMat * v1.xyz + mTrans;
            vec3 wp2 = modelMat * v2.xyz + mTrans;
            uv0 = boxProjectUv(wp0, Ng);
            uv1 = boxProjectUv(wp1, Ng);
            uv2 = boxProjectUv(wp2, Ng);
        } else {
            uv0 = boxProjectUv(v0.xyz, ngLocal);
            uv1 = boxProjectUv(v1.xyz, ngLocal);
            uv2 = boxProjectUv(v2.xyz, ngLocal);
        }
        uv = uv0 * w0 + uv1 * bary.x + uv2 * bary.y;
        uvSec0 = uv0; uvSec1 = uv1; uvSec2 = uv2; uvSec = uv;
    }

    float triWorldArea = max(length(cross(modelMat * e1, modelMat * e2)), 1e-8);
    vec2 duv1Base = uv1 - uv0;
    vec2 duv2Base = uv2 - uv0;
    float triUvArea = abs(duv1Base.x * duv2Base.y - duv1Base.y * duv2Base.x);
    float uvFootprint = coneDiam * sqrt(max(triUvArea, 1e-10) / triWorldArea);

    if (mTexIds.x != -1) {
        float lod0 = 0.0;
        vec3 texRgb = sampleSlotTexMip(mTexIds.x, matId, 0, uv, uvSec, 128u, uvFootprint, bounceLodBias, lod0).rgb;
        float albBright = materials[matId].uvXform[0].w;
        float albAdd = materials[matId].uvXform[1].w;
        float albDesat = materials[matId].uvXform[2].w;
        texRgb = max(texRgb * albBright + vec3(albAdd), vec3(0.0));
        if (albDesat > 1e-4) {
            float lum = dot(texRgb, vec3(0.2126, 0.7152, 0.0722));
            texRgb = mix(texRgb, vec3(lum), clamp(albDesat, 0.0, 1.0));
        }
        albedo *= texRgb;
    }
    if (mTexIds.z != -1) {
        float lod2 = 0.0;
        vec4 rt = sampleSlotTexMip(mTexIds.z, matId, 2, uv, uvSec, 512u, uvFootprint, bounceLodBias, lod2);
        int rCh = int(materials[matId].uvXform[5].w + 0.5);
        float rSample = (rCh == 0) ? rt.r : ((rCh == 1) ? rt.g : ((rCh == 2) ? rt.b : rt.a));
        float rInfl = clamp(materials[matId].uvXform[4].w, 0.0, 1.0);
        roughness = clamp(mix(roughness, rSample, rInfl), 0.02, 1.0);
    }
    if (mTexIds.w != -1) {
        float lod3 = 0.0;
        vec4 mt = sampleSlotTexMip(mTexIds.w, matId, 3, uv, uvSec, 1024u, uvFootprint, bounceLodBias, lod3);
        int mCh = int(materials[matId].uvXform[7].w + 0.5);
        float mSample = (mCh == 0) ? mt.r : ((mCh == 1) ? mt.g : ((mCh == 2) ? mt.b : mt.a));
        float mInfl = clamp(materials[matId].uvXform[6].w, 0.0, 1.0);
        metallic = clamp(mix(metallic, mSample, mInfl), 0.0, 1.0);
    }

    ivec4 mExtraTex = materials[matId].extraTexIds;
    vec4 mExtraParams = materials[matId].extraParams;
    float surfAo = 1.0;
    if (mExtraTex.y != -1) {
        float lodAo = 0.0;
        vec4 aoSample = sampleSlotTexMip(mExtraTex.y, matId, 0, uv, uvSec, 8192u, uvFootprint, bounceLodBias, lodAo);
        int aoCh = int(mExtraParams.z + 0.5);
        float aoVal = (aoCh == 0) ? aoSample.r : ((aoCh == 1) ? aoSample.g : ((aoCh == 2) ? aoSample.b : aoSample.a));
        surfAo = mix(1.0, clamp(aoVal, 0.0, 1.0), clamp(mExtraParams.x, 0.0, 1.0));
    }

    if ((inst.flags & 1u) != 0u && (mOpFlags & 8u) == 0u) {
        vec3 dc = displayColors[i0].rgb * w0 + displayColors[i1].rgb * bary.x + displayColors[i2].rgb * bary.y;
        if ((inst.flags & 2u) != 0u && matId == inst.materialId) {
            albedo = dc;
        } else {
            albedo *= dc;
        }
    }

    float bumpFactor = materials[matId].glassTintPad.w;
    vec4 mAniso = materials[matId].anisoParams;
    float anisotropy = clamp(mAniso.x, -0.98, 0.98);
    vec3 Nface = NfaceIn;
    vec3 Nmacro = Nface;
    bool needTangentFrame = (mTexIds.y != -1 && bumpFactor > 1e-4) || (abs(anisotropy) > 1e-3);
    vec3 surfT, surfB;
    if (needTangentFrame) {
        int uvSlot = (mTexIds.y != -1) ? 1 : 0;
        bool tanUseSec = (mTexIds.y != -1) ? ((mOpFlags & 256u) != 0u) : ((mOpFlags & 128u) != 0u);
        vec2 tuv0 = applyUvXform(matId, uvSlot, tanUseSec ? uvSec0 : uv0);
        vec2 tuv1 = applyUvXform(matId, uvSlot, tanUseSec ? uvSec1 : uv1);
        vec2 tuv2 = applyUvXform(matId, uvSlot, tanUseSec ? uvSec2 : uv2);
        vec2 duv1 = tuv1 - tuv0;
        vec2 duv2 = tuv2 - tuv0;
        float det = duv1.x * duv2.y - duv1.y * duv2.x;
        if (abs(det) > 1e-7) {
            float invDet = 1.0 / det;
            vec3 tLocal = (e1 * duv2.y - e2 * duv1.y) * invDet;
            surfT = modelMat * tLocal;
            surfT = surfT - Nface * dot(surfT, Nface);
            float tLen = length(surfT);
            if (tLen > 1e-6) {
                surfT /= tLen;
                surfB = cross(Nface, surfT);
            } else {
                buildBasis(Nface, surfT, surfB);
            }
        } else {
            buildBasis(Nface, surfT, surfB);
        }
        // Bits 16u / 32u are tangent / bitangent flip signs (NOT albedo UV flips!)
        if ((mOpFlags & 16u) != 0u) surfT = -surfT;
        if ((mOpFlags & 32u) != 0u) surfB = -surfB;
        if (mTexIds.y != -1 && bumpFactor > 1e-4) {
            float lod1 = 0.0;
            vec3 mapN = sampleSlotTexMip(mTexIds.y, matId, 1, uv, uvSec, 256u, uvFootprint, bounceLodBias, lod1).xyz * 2.0 - 1.0;
            float mapNLen = clamp(length(mapN), 0.15, 1.0);
            float tokVar = clamp((1.0 - mapNLen) / mapNLen, 0.0, 0.18);
            float effBump = bumpFactor * clamp(1.0 - max(lod1 - 0.5, 0.0) * 0.12, 0.25, 1.0);
            mapN.xy *= effBump;
            roughness = clamp(sqrt(roughness * roughness + tokVar * 0.45 + min(max(lod1 - 0.5, 0.0) * 0.008, 0.04)), 0.02, 1.0);
            vec3 perturbed = normalize(surfT * mapN.x + surfB * mapN.y + Nface * max(mapN.z, 0.15));
            if (dot(perturbed, NgFace) > 0.05) {
                if (dot(perturbed, -rayDir) < 0.02) {
                    perturbed = normalize(perturbed + (-rayDir) * (0.02 - dot(perturbed, -rayDir)));
                }
                Nface = ensureValidReflection(NgFace, -rayDir, perturbed);
                vec3 orthoT = surfT - Nface * dot(surfT, Nface);
                float otLen = length(orthoT);
                if (otLen > 1e-6) {
                    surfT = orthoT / otLen;
                    surfB = normalize(cross(Nface, surfT));
                } else {
                    buildBasis(Nface, surfT, surfB);
                }
            }
        }
    } else {
        buildBasis(Nface, surfT, surfB);
    }

    vec4 mSss = materials[matId].sssColorWeight;
    float sssWeight = clamp(mSss.w, 0.0, 1.0);
    float sssRadius = max(materials[matId].uvXform[8].w, 0.004);
    float sheenWeight = clamp(mAniso.w, 0.0, 1.0);

    vec4 mEmissive = materials[matId].emissiveStrength;
    vec3 emissive = vec3(0.0);
    if (mEmissive.a > 0.0) {
        vec3 emRgb = mEmissive.rgb;
        if (mExtraTex.x != -1) {
            float lodEm = 0.0;
            vec3 emTex = sampleSlotTexMip(mExtraTex.x, matId, 0, uv, uvSec, 4096u, uvFootprint, bounceLodBias, lodEm).rgb;
            emRgb *= emTex;
        }
        emissive = emRgb * mEmissive.a;
    }

    bool isGlass = (transmission > 0.05);
    bool pureMetalNoDiff = (metallic >= 0.99 && sheenWeight <= 1e-4 && sssWeight <= 0.01);
    vec3 primaryDiffAlbedo = isGlass
        ? vec3(0.0)
        : (pureMetalNoDiff
            ? vec3(0.0)
            : ((sheenWeight > 1e-4 || sssWeight > 0.01) ? max(albedo, vec3(0.05)) : albedo));
    vec3 primarySpecAlbedo = isGlass ? vec3(1.0) : mix(vec3(1.0), max(albedo, vec3(0.28)), metallic);
    vec3 gbufN = (mTexIds.y != -1 && bumpFactor > 1e-4)
        ? normalize(mix(Nmacro, Nface, 0.28))
        : Nface;

    s.matId = matId;
    s.mOpFlags = mOpFlags;
    s.mTexIds = mTexIds;
    s.mExtraTex = mExtraTex;
    s.mAniso = mAniso;
    s.mSss = mSss;
    s.albedo = albedo;
    s.metallic = metallic;
    s.roughness = roughness;
    s.ior = ior;
    s.transmission = transmission;
    s.clearcoat = clearcoat;
    s.surfAo = surfAo;
    s.bumpFactor = bumpFactor;
    s.anisotropy = anisotropy;
    s.sssWeight = sssWeight;
    s.sssRadius = sssRadius;
    s.sheenWeight = sheenWeight;
    s.Nmacro = Nmacro;
    s.Nface = Nface;
    s.surfT = surfT;
    s.surfB = surfB;
    s.uv = uv;
    s.uvSec = uvSec;
    s.uvFootprint = uvFootprint;
    s.emissive = emissive;
    s.primaryDiffAlbedo = primaryDiffAlbedo;
    s.primarySpecAlbedo = primarySpecAlbedo;
    s.gbufN = gbufN;
    s.isGlass = isGlass;
    return s;
}

#endif // ISAAC_RADEON_INCLUDE_PT_MATERIAL_GLSL
