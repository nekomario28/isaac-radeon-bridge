// Copyright 2026 isaac-radeon-bridge contributors
// SPDX-License-Identifier: Apache-2.0
// Shared GPU/CPU POD types, push constants, and scene input structs for PathTracerEngine.
#pragma once

//  - Per-instance non-opaque alpha cutout ray-query testing (zero BLAS rebuild)
//  - Rotatable HDRI DomeLight IBL (3x3 world rotation + 2D CDF MIS) + Y-up / Z-up support + SpotLight cone
//  - Edge-preserving A-Trous spatial denoiser + Intel OIDN 2.x AI denoiser

#pragma once

#include "neural_denoise_weights.hpp"
#include "oidn_denoiser.hpp"
#include "radeon_env.hpp"
#include "rr_denoise_weights.hpp"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <string>
#include <vector>

namespace radeon_pt {

struct alignas(16) GpuInstanceData {
    uint32_t indexOffset = 0;
    uint32_t vertexOffset = 0;
    uint32_t materialId = 0;
    uint32_t flags = 0;
    float normalRow0[4] = {1, 0, 0, 0};
    float normalRow1[4] = {0, 1, 0, 0};
    float normalRow2[4] = {0, 0, 1, 0};
    float modelRow0[4] = {1, 0, 0, 0};
    float modelRow1[4] = {0, 1, 0, 0};
    float modelRow2[4] = {0, 0, 1, 0};
    float prevModelRow0[4] = {1, 0, 0, 0};
    float prevModelRow1[4] = {0, 1, 0, 0};
    float prevModelRow2[4] = {0, 0, 1, 0};
};
static_assert(sizeof(GpuInstanceData) == 160);

struct alignas(16) GpuMaterialData {
    float albedoMetallic[4] = {0.72f, 0.72f, 0.72f, 0.0f};      // 0
    float roughnessIorTrans[4] = {0.45f, 1.5f, 0.0f, 0.0f};     // 16
    float emissiveStrength[4] = {0.0f, 0.0f, 0.0f, 0.0f};       // 32
    float glassTintPad[4] = {0.95f, 0.99f, 0.98f, 1.0f};        // 48: rgb=glassTint, w=bumpFactor
    int32_t texIds[4] = {-1, -1, -1, -1};                       // 64: albedo, normal, roughness, metallic
    int32_t opacityTexId = -1;                                  // 80
    float opacityConst = 1.0f;                                  // 84
    float opacityThreshold = 0.5f;                              // 88
    uint32_t opacityFlags = 0u;                                 // 92: bit0=cutout, bits1..2=monoMode, bit3=hasAuthoredDiffuse, bit4=flipU, bit5=flipV, bit6=thinWalled
    // 5 texture slots (0=albedo, 1=normal, 2=roughness, 3=metallic, 4=opacity) x 2 vec4 rows:
    // row0 = (a, b, tx, aux0) -> u' = a*u + b*v + tx
    // row1 = (c, d, ty, aux1) -> v' = c*u + d*v + ty
    // aux scalars packed in .w padding:
    //   slot0: aux0=albedoBrightness (1.0), aux1=albedoAdd (0.0)
    //   slot1: aux0=albedoDesaturation (0.0)
    //   slot2: aux0=roughnessTexInfluence (1.0), aux1=roughnessChannel (1.0=.g)
    //   slot3: aux0=metallicTexInfluence (1.0),  aux1=metallicChannel (2.0=.b)
    //   slot4: aux0=sssRadius (0.05),            aux1=sssAnisotropy (0.0)
    float uvXform[40] = {
        1.0f, 0.0f, 0.0f, 1.0f,  0.0f, 1.0f, 0.0f, 0.0f,
        1.0f, 0.0f, 0.0f, 0.0f,  0.0f, 1.0f, 0.0f, 0.0f,
        1.0f, 0.0f, 0.0f, 1.0f,  0.0f, 1.0f, 0.0f, 1.0f,
        1.0f, 0.0f, 0.0f, 1.0f,  0.0f, 1.0f, 0.0f, 2.0f,
        1.0f, 0.0f, 0.0f, 0.05f, 0.0f, 1.0f, 0.0f, 0.0f,
    };
    // Advanced MDL / OmniSurface / MaterialX BSDF lobes (64 bytes, 16-byte aligned)
    float coatParams[4] = {1.0f, 1.0f, 1.0f, 0.04f};       // 256: rgb=coatColor, w=coatRoughness
    float anisoParams[4] = {0.0f, 0.0f, 1.5f, 0.0f};       // 272: x=anisotropy [-0.98..0.98], y=anisoRotRad, z=coatIor, w=sheenWeight
    float sssColorWeight[4] = {1.0f, 1.0f, 1.0f, 0.0f};    // 288: rgb=sssColor, w=sssWeight [0..1]
    float sheenColorRough[4] = {1.0f, 1.0f, 1.0f, 0.5f};   // 304: rgb=sheenColor, w=sheenRoughness [0.05..1]
    int32_t extraTexIds[4] = {-1, -1, -1, -1};             // 320: x=emissiveTex, y=aoTex, z/w=reserved
    float extraParams[4] = {1.0f, 1.0f, 0.0f, 0.0f};       // 336: x=aoStrength [0..1], y=emissiveTexWeight [0..1], z=aoChannel (0=.r), w=reserved
};
static_assert(sizeof(GpuMaterialData) == 352);

struct alignas(16) GpuLightData {
    float posDirType[4] = {0.4f, 0.6f, 0.7f, 0.0f}; // w: 0=Distant,1=Sphere,2=Rect,3=Disk,4=Dome,5=Cylinder,6=Portal,7=EmissiveTri
    float colorIntensity[4] = {1.0f, 0.98f, 0.95f, 2.5f};
    float sizeParams[4] = {0.02f, 1.0f, 0.0f, 1.0f}; // z = coneHalfAngleRad (0 or >=PI = off), w = enabled
    float rightVec[4] = {1.0f, 0.0f, 0.0f, 0.0f};    // w = coneSoftness [0..1]
    float upVec[4] = {0.0f, 1.0f, 0.0f, 0.0f};
};
static_assert(sizeof(GpuLightData) == 80);

struct alignas(16) GpuCameraParams {
    float invView[16]{};
    float invProj[16]{};
    float viewProj[16]{};
    uint32_t dims[4]{};          // w, h, frameIndex, sppPerFrame
    uint32_t counts[4]{};        // numLights, maxBounces, flipY, flags (bit0=stageZUp, bit1=hasCutout, bit2=domeLocalZUp, bit3=isOrtho, bit4=temporalActive, bit5=useLightCdf)
    float envParams[4]{};        // domeRgb, exposure
    int32_t hdriParams[4]{};     // envTexId (-1=procedural), numTextures, denoiseMode, envHasCdf
    float domeEnvX[4] = {1.0f, 0.0f, 0.0f, 0.0f}; // env-local +X axis in world space
    float domeEnvY[4] = {0.0f, 1.0f, 0.0f, 0.0f}; // env-local +Y axis in world space
    float domeEnvZ[4] = {0.0f, 0.0f, 1.0f, 0.0f}; // env-local +Z axis in world space
    float prevViewProj[16]{};    // previous frame viewProj for SVGF-lite temporal reprojection
    float dofParams[4] = {0.0f, 1.0f, 0.0f, 4.0f}; // x=apertureRadius, y=focusDistance, z=orthoPixelWidth, w=lightCdfSamples
    uint32_t tileParams[4]{};    // x=tileW, y=tileH, z=tileCols, w=numViews (<=1=>single view)
    float lensIntrinsics[4] = {0.0f, 0.0f, 0.0f, 0.0f}; // fx, fy, cx, cy
    float lensDist0[4] = {0.0f, 0.0f, 0.0f, 0.0f};      // k1, k2, k3, k4
    float lensDist1[4] = {0.0f, 0.0f, 0.0f, 0.0f};      // k5, k6, p1, p2
    float lensMeta[4] = {0.0f, 0.0f, 0.0f, 1.56f};      // model (0=ideal,1=pinhole,2=fisheye), srcW, srcH, maxFovRad
    float clipRange[4] = {0.001f, 1e5f, 0.0f, 0.0f};    // nearClip, farClip
};
static_assert(sizeof(GpuCameraParams) == 480);

struct CameraDistortion {
    int32_t model = 0; // 0=ideal, 1=opencvPinhole, 2=opencvFisheye
    float fx = 0.0f;
    float fy = 0.0f;
    float cx = 0.0f;
    float cy = 0.0f;
    float k1 = 0.0f;
    float k2 = 0.0f;
    float k3 = 0.0f;
    float k4 = 0.0f;
    float k5 = 0.0f;
    float k6 = 0.0f;
    float p1 = 0.0f;
    float p2 = 0.0f;
    float srcWidth = 0.0f;
    float srcHeight = 0.0f;
    float maxFovRad = 1.56f;

    bool operator==(const CameraDistortion& o) const {
        return model == o.model &&
            std::abs(fx - o.fx) < 1e-5f && std::abs(fy - o.fy) < 1e-5f &&
            std::abs(cx - o.cx) < 1e-5f && std::abs(cy - o.cy) < 1e-5f &&
            std::abs(k1 - o.k1) < 1e-6f && std::abs(k2 - o.k2) < 1e-6f &&
            std::abs(k3 - o.k3) < 1e-6f && std::abs(k4 - o.k4) < 1e-6f &&
            std::abs(k5 - o.k5) < 1e-6f && std::abs(k6 - o.k6) < 1e-6f &&
            std::abs(p1 - o.p1) < 1e-6f && std::abs(p2 - o.p2) < 1e-6f &&
            std::abs(srcWidth - o.srcWidth) < 1e-3f && std::abs(srcHeight - o.srcHeight) < 1e-3f &&
            std::abs(maxFovRad - o.maxFovRad) < 1e-4f;
    }
    bool operator!=(const CameraDistortion& o) const { return !(*this == o); }
};

struct GpuViewCamera {
    float invView[16]{};
    float invProj[16]{};
    float viewProj[16]{};
    float prevViewProj[16]{};
    float prevCamPos[4]{};
};
static_assert(sizeof(GpuViewCamera) == 272);

struct DenoisePushConstants {
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t stepSize = 1;
    uint32_t writeRgba = 0;
    float exposure = 1.0f;
    float blendFactor = 1.0f;
    uint32_t tileW = 0;
    uint32_t tileH = 0;
};
static_assert(sizeof(DenoisePushConstants) == 32);

struct FxaaPushConstants {
    uint32_t width = 0;
    uint32_t height = 0;
    float exposure = 1.0f;
    uint32_t enableAa = 1;
    uint32_t tileW = 0;
    uint32_t tileH = 0;
    uint32_t dstWidth = 0;
    uint32_t dstHeight = 0;
};
static_assert(sizeof(FxaaPushConstants) == 32);

struct RestirGiPushConstants {
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t frameIdx = 0;
    uint32_t totalFrameCounter = 0;
    float exposure = 1.0f;
    uint32_t flags = 0;
    uint32_t tileW = 0;
    uint32_t tileH = 0;
};
static_assert(sizeof(RestirGiPushConstants) == 32);

struct RcResolvePushConstants {
    uint32_t numEntries = 0;
    uint32_t resetAll = 0;
    float emaAlpha = 0.25f;
    uint32_t maxIdleFrames = 24;
};
static_assert(sizeof(RcResolvePushConstants) == 16);

struct PostPushConstants {
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t halfW = 0;
    uint32_t halfH = 0;
    uint32_t mode = 0;
    uint32_t flags = 0;
    float bloomStrength = 0.03f;
    float bloomThreshold = 2.5f;
    float motionBlurScale = 0.0f;
    float baseExposure = 1.0f;
    uint32_t tileW = 0;
    uint32_t tileH = 0;
};
static_assert(sizeof(PostPushConstants) == 48);

struct TaauPushConstants {
    uint32_t srcWidth = 0;
    uint32_t srcHeight = 0;
    uint32_t dstWidth = 0;
    uint32_t dstHeight = 0;
    float exposure = 1.0f;
    float jitterX = 0.0f;
    float jitterY = 0.0f;
    uint32_t flags = 0;
    uint32_t tileW = 0;
    uint32_t tileH = 0;
};
static_assert(sizeof(TaauPushConstants) == 40);

constexpr uint32_t kRadianceCacheEntries = 262144u; // 2^18 world-space hash-grid cells

struct RestirSpecPushConstants {
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t frameIdx = 0;
    uint32_t totalFrameCounter = 0;
    uint32_t flags = 0;
    uint32_t tileW = 0;
    uint32_t tileH = 0;
    uint32_t pad = 0;
};
static_assert(sizeof(RestirSpecPushConstants) == 32);

struct NeuralDenoisePushConstants {
    uint32_t width = 0;
    uint32_t height = 0;
    float exposure = 1.0f;
    uint32_t flags = 0;
    uint32_t tileW = 0;
    uint32_t tileH = 0;
};
static_assert(sizeof(NeuralDenoisePushConstants) == 24);

struct RrGbufPushConstants {
    uint32_t outWidth = 0;
    uint32_t outHeight = 0;
    float jitterX = 0.0f;
    float jitterY = 0.0f;
};
static_assert(sizeof(RrGbufPushConstants) == 16);

struct RrDenoisePushConstants {
    uint32_t outWidth = 0;
    uint32_t outHeight = 0;
    uint32_t traceWidth = 0;
    uint32_t traceHeight = 0;
    float exposure = 1.0f;
    uint32_t flags = 0;
    float subOffsetX = 0.0f;
    float subOffsetY = 0.0f;
};
static_assert(sizeof(RrDenoisePushConstants) == 32);

struct WfPushConstants {
    uint32_t a = 0;
    uint32_t b = 0;
    uint32_t c = 0;
    uint32_t d = 0;
};
static_assert(sizeof(WfPushConstants) == 16);

struct alignas(16) GpuGaussianData {
    float posOpacity[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float quatXyzw[4] = {0.0f, 0.0f, 0.0f, 1.0f};
    float scaleSh[4] = {0.01f, 0.01f, 0.01f, 0.0f};
    float colorPad[4] = {0.5f, 0.5f, 0.5f, 0.0f};
};
static_assert(sizeof(GpuGaussianData) == 64);

struct alignas(16) GpuGaussianGroupXform {
    float posScale[4] = {0.0f, 0.0f, 0.0f, 1.0f}; // xyz = world pos, w = uniform scale
    float quatXyzw[4] = {0.0f, 0.0f, 0.0f, 1.0f}; // unit quaternion (x, y, z, w)
};
static_assert(sizeof(GpuGaussianGroupXform) == 32);

struct GsProjectPushConstants {
    uint32_t numGaussians = 0;
    uint32_t outWidth = 0;
    uint32_t outHeight = 0;
    uint32_t tilesX = 0;
    uint32_t tilesY = 0;
    float maxRadiusPx = 256.0f;
    uint32_t hasSh1 = 0;
    uint32_t viewIdx = 0xFFFFFFFFu;
    uint32_t numGroups = 0;
};
static_assert(sizeof(GsProjectPushConstants) == 36);

struct GsPrefixPushConstants {
    uint32_t numTiles = 0;
    uint32_t mode = 0;
    uint32_t maxEntries = 0;
    uint32_t pad0 = 0;
};
static_assert(sizeof(GsPrefixPushConstants) == 16);

struct GsBinPushConstants {
    uint32_t numGaussians = 0;
    uint32_t tilesX = 0;
    uint32_t tilesY = 0;
    uint32_t maxEntries = 0;
};
static_assert(sizeof(GsBinPushConstants) == 16);

struct GsRasterPushConstants {
    uint32_t outWidth = 0;
    uint32_t outHeight = 0;
    uint32_t depthWidth = 0;
    uint32_t depthHeight = 0;
    uint32_t tilesX = 0;
    float exposure = 1.0f;
    uint32_t maxEntries = 0;
    uint32_t flags = 0;
    uint32_t atlasWidth = 0;
    uint32_t atlasHeight = 0;
    uint32_t vpOffX = 0;
    uint32_t vpOffY = 0;
    uint32_t viewIdx = 0xFFFFFFFFu;
    float shadowStrength = 0.0f;
    float aoStrength = 0.0f;
    float aoRadius = 0.22f;
    float sunDirX = 0.45f;
    float sunDirY = -0.35f;
    float sunDirZ = 0.82f;
    float shadowBias = 0.025f;
};
static_assert(sizeof(GsRasterPushConstants) == 80);

struct TextureInput {
    uint32_t width = 1;
    uint32_t height = 1;
    bool isSrgb = true;
    std::vector<float> rgba32f; // 4 * width * height
};

struct MeshInput {
    uint64_t geometryKey = 0;
    std::vector<float> positions; // xyz packed (3 * numVerts)
    std::vector<float> normals;   // xyz packed (optional; crease-aware auto-computed if empty)
    std::vector<float> uvs;       // uv packed (2 * numVerts, optional)
    std::vector<float> uvs1;      // secondary uv set (st1/uv1/map2, 2 * numVerts, optional)
    std::vector<uint32_t> indices;
    uint32_t materialId = 0;
    std::shared_ptr<const std::vector<uint32_t>> triMaterialIds; // optional per-triangle GPU material indices
    std::shared_ptr<const std::vector<float>> displayColors;     // optional rgb per input vertex (3 * numVerts)
    bool materialBound = true;
    bool deformable = false;
    int32_t primId = 0;
    int32_t instanceId = 0;
    float transform[12] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0}; // row-major 3x4
};

struct RenderStats {
    double lastRenderMs = 0.0;
    double mraysPerSec = 0.0;
    uint32_t accumulatedSamples = 0;
    uint32_t meshCount = 0;
    uint32_t triangleCount = 0;
    uint64_t blasBuilds = 0;
    uint64_t tlasOnlyUpdates = 0;
    uint64_t blasRefits = 0;
    uint64_t blasUncompactedBytes = 0;
    uint64_t blasCompactedBytes = 0;
    float renderScale = 1.0f;
    bool isIntegratedGpu = false;
    uint32_t textureCount = 0;
    bool hasHdriEnv = false;
    std::string denoiserBackend = "None";
    std::string deviceName;
    bool radianceCacheActive = false;
    bool taauActive = false;
    bool postFxActive = false;
    bool wavefrontActive = false;
    bool restirSpecActive = false;
    bool neuralWmmaSupported = false;
    bool neuralDenoiseActive = false;
    uint32_t gaussianCount = 0;
};

} // namespace radeon_pt
