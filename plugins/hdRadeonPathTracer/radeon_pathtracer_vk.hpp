// Copyright 2026 isaac-radeon-bridge contributors
// SPDX-License-Identifier: Apache-2.0
//
// Vulkan VK_KHR_ray_query progressive Monte Carlo Path Tracer v3 engine
// for AMD Radeon GPUs (RDNA2 / RDNA3 / RDNA3.5 / RDNA4):
//  - BLAS geometry cache + fast incremental TLAS transform updates (zero BLAS rebuild on motion)
//  - Multi-material HdGeomSubset per-triangle material SSBO + per-vertex displayColor SSBO
//  - UV 2D texture maps (Albedo, Normal, Roughness, Metallic, Opacity) + UsdTransform2d / OmniPBR UV transforms
//  - Per-instance non-opaque alpha cutout ray-query testing (zero BLAS rebuild)
//  - Rotatable HDRI DomeLight IBL (3x3 world rotation + 2D CDF MIS) + Y-up / Z-up support + SpotLight cone
//  - Edge-preserving A-Trous spatial denoiser + Intel OIDN 2.x AI denoiser

#pragma once

#include "neural_denoise_weights.hpp"
#include "oidn_denoiser.hpp"
#include "radeon_env.hpp"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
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

struct WfPushConstants {
    uint32_t a = 0;
    uint32_t b = 0;
    uint32_t c = 0;
    uint32_t d = 0;
};
static_assert(sizeof(WfPushConstants) == 16);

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
};

class PathTracerEngine {
public:
    explicit PathTracerEngine(
        const std::string& spirvPath,
        const std::string& denoiseSpvPath = "",
        const std::string& aaSpvPath = "",
        const std::string& restirGiSpvPath = "") {
        init(spirvPath, denoiseSpvPath, aaSpvPath, restirGiSpvPath);
    }
    ~PathTracerEngine() { cleanup(); }

    PathTracerEngine(const PathTracerEngine&) = delete;
    PathTracerEngine& operator=(const PathTracerEngine&) = delete;

    const std::string& deviceName() const { return deviceName_; }
    const std::string& devicePciBusId() const { return devicePciBusId_; }
    const RenderStats& stats() const { return stats_; }
    bool extMemFdSupported() const { return extMemFdSupported_; }
    uint64_t renderTargetGeneration() const { return renderTargetGen_; }
    bool willRunOidn(uint32_t sppPerFrame, bool enableDenoise, uint32_t targetMaxSamples) const {
        if (!enableDenoise || !oidn_.available() || denoiserMode_ == "atrous" || denoiserMode_ == "off") {
            return false;
        }
        const uint32_t nextAccumSamples = stats_.accumulatedSamples + std::max<uint32_t>(sppPerFrame, 1u);
        // In auto mode, run CPU OIDN only on converged frames with >= 64 accumulated samples
        // (or every 64 SPP when targetMaxSamples == 0). Keeping realtime (maxSamples=32, 0.67x)
        // on GPU Split-NRD SVGF avoids 100+ ms CPU stalls and low-SPP raw-input OIDN blotches,
        // while balanced/high/ultra run OIDN cleanly at final convergence without mid-run popping.
        const bool isConvergedFrame = (targetMaxSamples > 0u && nextAccumSamples >= targetMaxSamples);
        const bool isOidnCheckpoint = (isConvergedFrame && nextAccumSamples >= 64u) ||
            (targetMaxSamples == 0u && nextAccumSamples >= 64u && (nextAccumSamples % 64u) == 0u);
        return (denoiserMode_ == "oidn" || denoiserMode_ == "oidn-always" || isOidnCheckpoint);
    }

    bool hasMatchingLayout(const std::vector<uint64_t>& geomKeys) const {
        if (!sceneReady_ || geomKeys.empty() || geomKeys.size() != cachedInstLayout_.size()) {
            return false;
        }
        for (size_t i = 0; i < geomKeys.size(); ++i) {
            if (geomKeys[i] == 0 || geomKeys[i] != cachedInstLayout_[i].geometryKey) {
                return false;
            }
        }
        return true;
    }

    bool exportColorBufferFd(int& outFd, uint64_t& outAllocSize, uint64_t& outDataSize) {
        return exportBufferFd(outColorBuf_, outColorAllocSize_, outFd, outAllocSize, outDataSize);
    }

    bool exportDepthBufferFd(int& outFd, uint64_t& outAllocSize, uint64_t& outDataSize) {
        return exportBufferFd(outDepthBuf_, outDepthAllocSize_, outFd, outAllocSize, outDataSize);
    }

    bool exportNormalDepthBufferFd(int& outFd, uint64_t& outAllocSize, uint64_t& outDataSize) {
        return exportBufferFd(gbufNormalDepthBuf_, outNormalDepthAllocSize_, outFd, outAllocSize, outDataSize);
    }

    bool exportAlbedoBufferFd(int& outFd, uint64_t& outAllocSize, uint64_t& outDataSize) {
        return exportBufferFd(gbufAlbedoBuf_, outAlbedoAllocSize_, outFd, outAllocSize, outDataSize);
    }

    bool exportIdsBufferFd(int& outFd, uint64_t& outAllocSize, uint64_t& outDataSize) {
        return exportBufferFd(outIdsBuf_, outIdsAllocSize_, outFd, outAllocSize, outDataSize);
    }

    bool exportAovBufferFd(const std::string& aovName, int& outFd, uint64_t& outAllocSize, uint64_t& outDataSize) {
        if (aovName == "color" || aovName == "rgba") return exportColorBufferFd(outFd, outAllocSize, outDataSize);
        if (aovName == "depth") return exportDepthBufferFd(outFd, outAllocSize, outDataSize);
        if (aovName == "normal" || aovName == "normals" || aovName == "normalDepth") return exportNormalDepthBufferFd(outFd, outAllocSize, outDataSize);
        if (aovName == "albedo" || aovName == "diffuseAlbedo") return exportAlbedoBufferFd(outFd, outAllocSize, outDataSize);
        if (aovName == "ids" || aovName == "primId" || aovName == "instanceId") return exportIdsBufferFd(outFd, outAllocSize, outDataSize);
        return false;
    }

    uint32_t currentWidth() const { return outWidth_ ? outWidth_ : width_; }
    uint32_t currentHeight() const { return outHeight_ ? outHeight_ : height_; }
    uint32_t traceWidth() const { return width_; }
    uint32_t traceHeight() const { return height_; }
    uint32_t aovWidth(const std::string& aovName) const {
        return (aovName == "color" || aovName == "rgba") ? currentWidth() : traceWidth();
    }
    uint32_t aovHeight(const std::string& aovName) const {
        return (aovName == "color" || aovName == "rgba") ? currentHeight() : traceHeight();
    }

    void setRenderScale(float scale) {
        if (!std::isfinite(scale)) return;
        renderScale_ = std::clamp(scale, 0.5f, 1.0f);
        stats_.renderScale = renderScale_;
    }

    void setCameraDistortion(const CameraDistortion& dist) {
        if (cameraDistortion_ != dist) {
            cameraDistortion_ = dist;
            resetAccumulation(/*invalidateHistory=*/true);
        }
    }

    void setCameraClipRange(float nearClip, float farClip) {
        const float nc = (std::isfinite(nearClip) && nearClip > 1e-5f) ? nearClip : 0.001f;
        const float fc = (std::isfinite(farClip) && farClip > nc + 1e-3f) ? std::min(farClip, 1e5f) : 1e5f;
        if (std::abs(nc - cameraNearClip_) > 1e-5f || std::abs(fc - cameraFarClip_) > 1e-2f) {
            cameraNearClip_ = nc;
            cameraFarClip_ = fc;
            resetAccumulation(/*invalidateHistory=*/false);
        }
    }

    void setRestirGiEnabled(bool enabled) {
        if (restirGiEnabled_ != enabled) {
            restirGiEnabled_ = enabled;
            resetAccumulation(/*invalidateHistory=*/true);
        }
    }

    void setDenoiserMode(const std::string& mode) {
        if (mode == "auto" || mode == "oidn" || mode == "oidn-always" || mode == "atrous" || mode == "off") {
            if (denoiserMode_ != mode) {
                denoiserMode_ = mode;
                resetAccumulation(/*invalidateHistory=*/false);
            }
        }
    }

    void setOidnQuality(const std::string& quality) {
        oidn_.setQuality(quality);
    }

    void setFxaaEnabled(bool enabled) {
        fxaaEnabled_ = enabled;
    }

    void setRadianceCacheMode(const std::string& mode) {
        if (mode == "auto" || mode == "on" || mode == "off") {
            radianceCacheMode_ = mode;
            if (mode == "off") rcNeedsReset_ = true;
        }
    }
    void setUpscalerMode(const std::string& mode) {
        if (mode == "taau" || mode == "spatial") {
            upscalerMode_ = mode;
            taauHasPrev_ = false;
        }
    }
    void setBloomStrength(float s) { bloomStrength_ = std::clamp(s, 0.0f, 1.0f); }
    void setAutoExposureEnabled(bool enabled) {
        autoExposureEnabled_ = enabled;
        if (enabled) exposureNeedsReset_ = true;
    }
    void setMotionBlurScale(float s) { motionBlurScale_ = std::clamp(s, 0.0f, 1.0f); }
    void setWavefrontMode(const std::string& mode) {
        if (mode == "0" || mode == "1" || mode == "off" || mode == "on" || mode == "auto") {
            wavefrontMode_ = mode;
        }
    }
    void setRestirSpecEnabled(bool enabled) { restirSpecEnabled_ = enabled; }
    bool neuralWmmaSupported() const { return coopMatrixSupported_; }

    float renderScale() const { return renderScale_; }
    bool sceneReady() const { return sceneReady_; }

    // Fast Domain Randomization: update GPU materials SSBO in-place without touching geometry/BLAS/TLAS.
    bool updateMaterials(const std::vector<GpuMaterialData>& materials) {
        if (!sceneReady_ || materials.empty()) return false;
        const VkDeviceSize matBytes = materials.size() * sizeof(GpuMaterialData);
        if (matBytes <= materialsBuf_.size && materialsBuf_.mapped) {
            std::memcpy(materialsBuf_.mapped, materials.data(), matBytes);
            flush(materialsBuf_);
        } else {
            vkDeviceWaitIdle(device_);
            freeBuffer(materialsBuf_);
            materialsBuf_ = makeUploadSsbo(materials.data(), matBytes);
            updateDescriptors();
        }
        lastMaterials_ = materials;
        resetAccumulation(/*invalidateHistory=*/true);
        return true;
    }

    // Fast Domain Randomization: update lights, dome tint, and HDRI yaw rotation in-place.
    bool updateLights(
        const std::vector<GpuLightData>& lights,
        const std::array<float, 3>& domeTint,
        float hdriYawRad = 0.0f) {
        if (!sceneReady_) return false;
        std::vector<GpuLightData> lts = lights;
        if (lts.empty()) {
            GpuLightData defLight{};
            defLight.posDirType[0] = 0.45f;
            defLight.posDirType[1] = 0.78f;
            defLight.posDirType[2] = 0.43f;
            defLight.posDirType[3] = 0.0f;
            defLight.colorIntensity[0] = 1.0f;
            defLight.colorIntensity[1] = 0.96f;
            defLight.colorIntensity[2] = 0.88f;
            defLight.colorIntensity[3] = 3.2f;
            defLight.sizeParams[0] = 0.025f;
            defLight.sizeParams[3] = 1.0f;
            lts.push_back(defLight);
        }
        lightCount_ = static_cast<uint32_t>(lts.size());
        const VkDeviceSize lightBytes = lts.size() * sizeof(GpuLightData);
        bool needDesc = false;
        if (lightBytes <= lightsBuf_.size && lightsBuf_.mapped) {
            std::memcpy(lightsBuf_.mapped, lts.data(), lightBytes);
            flush(lightsBuf_);
        } else {
            vkDeviceWaitIdle(device_);
            freeBuffer(lightsBuf_);
            lightsBuf_ = makeUploadSsbo(lts.data(), lightBytes);
            needDesc = true;
        }
        domeTint_ = domeTint;
        const float c = std::cos(hdriYawRad);
        const float s = std::sin(hdriYawRad);
        domeEnvToWorld_ = {
             c, -s, 0.0f, 0.0f,
             s,  c, 0.0f, 0.0f,
             0.0f, 0.0f, 1.0f, 0.0f,
        };
        std::vector<float> lightCdf = buildLightCdfTable(lts, lightCdfReady_);
        const VkDeviceSize cdfBytes = lightCdf.size() * sizeof(float);
        if (cdfBytes <= lightCdfBuf_.size && lightCdfBuf_.mapped) {
            std::memcpy(lightCdfBuf_.mapped, lightCdf.data(), cdfBytes);
            flush(lightCdfBuf_);
        } else {
            vkDeviceWaitIdle(device_);
            freeBuffer(lightCdfBuf_);
            lightCdfBuf_ = makeUploadSsbo(lightCdf.data(), cdfBytes);
            needDesc = true;
        }
        if (needDesc) updateDescriptors();
        lastLights_ = lts;
        lastDomeTint_ = domeTint_;
        lastDomeEnvToWorld_ = domeEnvToWorld_;
        resetAccumulation(/*invalidateHistory=*/true);
        return true;
    }

    // In-place deformable mesh vertex + normal update with hardware BLAS refit
    // (VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR when allowUpdate=true).
    bool updateMeshVertices(
        uint32_t instanceIdx,
        const float* positions3,
        const float* normals3,
        uint32_t vertCount) {
        if (!sceneReady_ || !positions3 || vertCount == 0u || instanceIdx >= cachedInstLayout_.size()) return false;
        const auto& lay = cachedInstLayout_[instanceIdx];
        if (vertCount != lay.vertCount || lay.blasIndex >= blases_.size()) return false;
        auto& entry = blases_[lay.blasIndex];
        if (!entry.verts.mapped || entry.vertCount != vertCount || entry.indexCount < 3u) return false;

        // 1. Update BLAS vertex input buffer in-place
        std::memcpy(entry.verts.mapped, positions3, VkDeviceSize(vertCount) * 3u * sizeof(float));
        flush(entry.verts);

        // 2. Update shading verticesBuf_ (xyz + preserved u) & normalsBuf_ (nxnynz + preserved v) in-place
        if (verticesBuf_.mapped && normalsBuf_.mapped) {
            auto* vDst = static_cast<float*>(verticesBuf_.mapped) + size_t(lay.vertexOffset) * 4u;
            auto* nDst = static_cast<float*>(normalsBuf_.mapped) + size_t(lay.vertexOffset) * 4u;
            if (normals3) {
                for (uint32_t v = 0; v < vertCount; ++v) {
                    vDst[v * 4 + 0] = positions3[v * 3 + 0];
                    vDst[v * 4 + 1] = positions3[v * 3 + 1];
                    vDst[v * 4 + 2] = positions3[v * 3 + 2];
                    nDst[v * 4 + 0] = normals3[v * 3 + 0];
                    nDst[v * 4 + 1] = normals3[v * 3 + 1];
                    nDst[v * 4 + 2] = normals3[v * 3 + 2];
                }
            } else {
                // Recompute smooth vertex normals from updated positions + BLAS index buffer
                std::vector<float> accumN(size_t(vertCount) * 3u, 0.0f);
                const auto* idxPtr = static_cast<const uint32_t*>(entry.inds.mapped);
                const uint32_t triCount = idxPtr ? (entry.indexCount / 3u) : 0u;
                for (uint32_t t = 0; t < triCount; ++t) {
                    const uint32_t i0 = idxPtr[t * 3 + 0];
                    const uint32_t i1 = idxPtr[t * 3 + 1];
                    const uint32_t i2 = idxPtr[t * 3 + 2];
                    if (i0 >= vertCount || i1 >= vertCount || i2 >= vertCount) continue;
                    const float ax = positions3[i1 * 3 + 0] - positions3[i0 * 3 + 0];
                    const float ay = positions3[i1 * 3 + 1] - positions3[i0 * 3 + 1];
                    const float az = positions3[i1 * 3 + 2] - positions3[i0 * 3 + 2];
                    const float bx = positions3[i2 * 3 + 0] - positions3[i0 * 3 + 0];
                    const float by = positions3[i2 * 3 + 1] - positions3[i0 * 3 + 1];
                    const float bz = positions3[i2 * 3 + 2] - positions3[i0 * 3 + 2];
                    const float nx = ay * bz - az * by;
                    const float ny = az * bx - ax * bz;
                    const float nz = ax * by - ay * bx;
                    for (uint32_t vi : {i0, i1, i2}) {
                        accumN[vi * 3 + 0] += nx;
                        accumN[vi * 3 + 1] += ny;
                        accumN[vi * 3 + 2] += nz;
                    }
                }
                for (uint32_t v = 0; v < vertCount; ++v) {
                    vDst[v * 4 + 0] = positions3[v * 3 + 0];
                    vDst[v * 4 + 1] = positions3[v * 3 + 1];
                    vDst[v * 4 + 2] = positions3[v * 3 + 2];
                    float nx = accumN[v * 3 + 0], ny = accumN[v * 3 + 1], nz = accumN[v * 3 + 2];
                    const float len = std::sqrt(nx * nx + ny * ny + nz * nz);
                    if (len > 1e-8f) {
                        nx /= len; ny /= len; nz /= len;
                    } else {
                        nx = 0.0f; ny = 0.0f; nz = 1.0f;
                    }
                    nDst[v * 4 + 0] = nx;
                    nDst[v * 4 + 1] = ny;
                    nDst[v * 4 + 2] = nz;
                }
            }
            flush(verticesBuf_);
            flush(normalsBuf_);
        }

        // 3. Hardware BLAS refit (MODE_UPDATE_KHR when allowUpdate, else fast in-place rebuild)
        refitOrRebuildBlas(entry);

        // 4. Refresh TLAS in-place so bounding boxes reflect deformed geometry
        std::vector<VkAccelerationStructureInstanceKHR> vkInstances;
        vkInstances.reserve(cachedInstLayout_.size());
        for (uint32_t i = 0; i < cachedInstLayout_.size(); ++i) {
            auto& li = cachedInstLayout_[i];
            if (li.blasIndex == lay.blasIndex) {
                li.blasAddress = entry.as.address;
            }
            VkAccelerationStructureInstanceKHR vkInst{};
            std::memcpy(vkInst.transform.matrix, li.prevTransform.data(), sizeof(float) * 12);
            vkInst.instanceCustomIndex = i & 0x00FFFFFFu;
            vkInst.mask = 0xFF;
            vkInst.instanceShaderBindingTableRecordOffset = 0;
            vkInst.flags = li.vkFlags;
            vkInst.accelerationStructureReference = li.blasAddress;
            vkInstances.push_back(vkInst);
        }
        rebuildTlasInPlace(vkInstances);
        stats_.blasRefits += 1;
        resetAccumulation(/*invalidateHistory=*/false);
        return true;
    }

    static constexpr uint32_t kMaxTextures = 1024u;

    void uploadTextures(const std::vector<TextureInput>& textures, int32_t hdriEnvTexId = -1) {
        vkDeviceWaitIdle(device_);
        freeBuffer(texMetaBuf_);
        clearTextures();

        std::vector<uint32_t> meta;
        const size_t clampedCount = std::min<size_t>(textures.size(), kMaxTextures);

        if (clampedCount == 0) {
            meta = {0u, 1u, 1u, (1u << 8u)};
            textureCount_ = 0;
            envTexId_ = -1;
        } else {
            meta.reserve(clampedCount * 4);
            textures_.reserve(clampedCount);
            for (size_t ti = 0; ti < clampedCount; ++ti) {
                const auto& t = textures[ti];
                const uint32_t w = std::max(t.width, 1u);
                const uint32_t h = std::max(t.height, 1u);
                const bool isHdri = (static_cast<int32_t>(ti) == hdriEnvTexId);
                uint32_t mipCount = 1u;
                textures_.push_back(createGpuTexture(t, isHdri, mipCount));
                meta.push_back(isHdri ? 1u : 0u);
                meta.push_back(w);
                meta.push_back(h);
                meta.push_back((mipCount & 0xFFu) << 8u);
            }
            textureCount_ = static_cast<int32_t>(clampedCount);
            envTexId_ = (hdriEnvTexId >= 0 && hdriEnvTexId < textureCount_) ? hdriEnvTexId : -1;
        }

        texMetaBuf_ = makeUploadSsbo(meta.data(), meta.size() * sizeof(uint32_t));

        // Build 2D sin(theta)-weighted luminance CDF for HDRI importance sampling (binding 15)
        freeBuffer(envCdfBuf_);
        envHasCdf_ = false;
        std::vector<float> cdfData = {0.0f, 1.0f, 1.0f, 0.0f, 1.0f, 1.0f};
        if (envTexId_ >= 0 && static_cast<size_t>(envTexId_) < textures.size()) {
            const auto& envT = textures[static_cast<size_t>(envTexId_)];
            const uint32_t ew = std::max(envT.width, 1u);
            const uint32_t eh = std::max(envT.height, 1u);
            if (ew >= 2u && eh >= 2u && envT.rgba32f.size() == size_t(ew) * size_t(eh) * 4u) {
                std::vector<float> marginal(eh, 0.0f);
                std::vector<float> cond(size_t(ew) * size_t(eh), 0.0f);
                double totalW = 0.0;
                constexpr double kPi = 3.14159265358979323846;
                for (uint32_t y = 0; y < eh; ++y) {
                    const double sinT = std::sin(kPi * (double(y) + 0.5) / double(eh));
                    double rowSum = 0.0;
                    for (uint32_t x = 0; x < ew; ++x) {
                        const size_t pi = (size_t(y) * ew + x) * 4u;
                        float r = envT.rgba32f[pi + 0];
                        float g = envT.rgba32f[pi + 1];
                        float b = envT.rgba32f[pi + 2];
                        r = std::isfinite(r) ? std::clamp(r, 0.0f, 65504.0f) : 0.0f;
                        g = std::isfinite(g) ? std::clamp(g, 0.0f, 65504.0f) : 0.0f;
                        b = std::isfinite(b) ? std::clamp(b, 0.0f, 65504.0f) : 0.0f;
                        if (envT.isSrgb) {
                            auto s2l = [](float c) {
                                c = std::clamp(c, 0.0f, 1.0f);
                                return (c <= 0.04045f) ? (c / 12.92f) : std::pow((c + 0.055f) / 1.055f, 2.4f);
                            };
                            r = s2l(r); g = s2l(g); b = s2l(b);
                        }
                        const double lum = std::max(0.2126 * double(r) + 0.7152 * double(g) + 0.0722 * double(b), 1e-5);
                        rowSum += lum * sinT;
                        cond[size_t(y) * ew + x] = static_cast<float>(rowSum);
                    }
                    if (rowSum > 1e-12) {
                        for (uint32_t x = 0; x < ew; ++x) {
                            cond[size_t(y) * ew + x] = static_cast<float>(double(cond[size_t(y) * ew + x]) / rowSum);
                        }
                        cond[size_t(y) * ew + (ew - 1)] = 1.0f;
                    } else {
                        for (uint32_t x = 0; x < ew; ++x) {
                            cond[size_t(y) * ew + x] = float(x + 1u) / float(ew);
                        }
                    }
                    totalW += rowSum;
                    marginal[y] = static_cast<float>(totalW);
                }
                if (totalW > 1e-8) {
                    for (uint32_t y = 0; y < eh; ++y) {
                        marginal[y] = static_cast<float>(double(marginal[y]) / totalW);
                    }
                    marginal[eh - 1] = 1.0f;
                    cdfData.clear();
                    cdfData.reserve(4u + eh + size_t(ew) * size_t(eh));
                    cdfData.push_back(static_cast<float>(totalW));
                    cdfData.push_back(static_cast<float>(ew));
                    cdfData.push_back(static_cast<float>(eh));
                    cdfData.push_back(0.0f);
                    cdfData.insert(cdfData.end(), marginal.begin(), marginal.end());
                    cdfData.insert(cdfData.end(), cond.begin(), cond.end());
                    envHasCdf_ = true;
                }
            }
        }
        envCdfBuf_ = makeUploadSsbo(cdfData.data(), cdfData.size() * sizeof(float));

        stats_.textureCount = static_cast<uint32_t>(textureCount_);
        stats_.hasHdriEnv = (envTexId_ >= 0);

        if (sceneReady_ && width_ > 0 && height_ > 0) {
            updateDescriptors();
        }
        resetAccumulation(/*invalidateHistory=*/true);
    }

    // Upload flattened UDIM tile lookup table (100 int32 entries per UDIM set: vTile * 10 + uTile -> bindless texId)
    void uploadUdimTable(const std::vector<int32_t>& udimTiles) {
        vkDeviceWaitIdle(device_);
        freeBuffer(udimTableBuf_);
        if (udimTiles.empty()) {
            const int32_t dummy = -1;
            udimTableBuf_ = makeUploadSsbo(&dummy, sizeof(dummy));
        } else {
            udimTableBuf_ = makeUploadSsbo(udimTiles.data(), udimTiles.size() * sizeof(int32_t));
        }
        if (sceneReady_ && width_ > 0 && height_ > 0) {
            updateDescriptors();
        }
    }

    // Ultra-fast TLAS-only transform update for dynamic robotics/RL scenes (zero BLAS rebuild, zero material/light churn)
    bool updateInstanceTransforms(const float* transforms12, uint32_t count) {
        if (!sceneReady_ || !transforms12 || count != cachedInstLayout_.size() || count != curInstInfos_.size()) {
            return false;
        }
        std::vector<VkAccelerationStructureInstanceKHR> vkInstances;
        vkInstances.reserve(count);
        for (uint32_t i = 0; i < count; ++i) {
            const float* xf = transforms12 + size_t(i) * 12u;
            auto& lay = cachedInstLayout_[i];
            auto& info = curInstInfos_[i];
            const float savedPrimId = info.normalRow0[3];
            const float savedInstId = info.normalRow1[3];
            const float savedNormalPad = info.normalRow2[3];
            computeNormalMatrix3x3(xf, info.normalRow0, info.normalRow1, info.normalRow2);
            info.normalRow0[3] = savedPrimId;
            info.normalRow1[3] = savedInstId;
            info.normalRow2[3] = savedNormalPad;
            std::memcpy(info.prevModelRow0, lay.prevTransform.data() + 0, sizeof(float) * 4);
            std::memcpy(info.prevModelRow1, lay.prevTransform.data() + 4, sizeof(float) * 4);
            std::memcpy(info.prevModelRow2, lay.prevTransform.data() + 8, sizeof(float) * 4);
            std::memcpy(info.modelRow0, xf + 0, sizeof(float) * 4);
            std::memcpy(info.modelRow1, xf + 4, sizeof(float) * 4);
            std::memcpy(info.modelRow2, xf + 8, sizeof(float) * 4);
            std::memcpy(lay.prevTransform.data(), xf, sizeof(float) * 12);

            VkAccelerationStructureInstanceKHR vkInst{};
            std::memcpy(vkInst.transform.matrix, xf, sizeof(float) * 12);
            vkInst.instanceCustomIndex = i & 0x00FFFFFFu;
            vkInst.mask = 0xFF;
            vkInst.instanceShaderBindingTableRecordOffset = 0;
            vkInst.flags = lay.vkFlags;
            vkInst.accelerationStructureReference = lay.blasAddress;
            vkInstances.push_back(vkInst);
        }
        const VkDeviceSize instBytes = curInstInfos_.size() * sizeof(GpuInstanceData);
        if (instancesBuf_.mapped && instBytes <= instancesBuf_.size) {
            std::memcpy(instancesBuf_.mapped, curInstInfos_.data(), instBytes);
            flush(instancesBuf_);
        }
        rebuildTlasInPlace(vkInstances);
        hasMotionPrevTransforms_ = true;
        stats_.tlasOnlyUpdates += 1;
        resetAccumulation(/*invalidateHistory=*/false);
        return true;
    }

    void uploadScene(
        const std::vector<MeshInput>& meshes,
        const std::vector<GpuMaterialData>& materials,
        const std::vector<GpuLightData>& lights,
        const std::array<float, 3>& domeTint = {0.85f, 0.90f, 1.0f},
        const std::array<float, 12>& domeEnvToWorld = {
            1.0f, 0.0f, 0.0f, 0.0f,
            0.0f, 1.0f, 0.0f, 0.0f,
            0.0f, 0.0f, 1.0f, 0.0f,
        },
        bool domeHasExplicitOffset = false) {
        domeTint_ = domeTint;
        domeEnvToWorld_ = domeEnvToWorld;
        domeHasExplicitOffset_ = domeHasExplicitOffset;

        std::vector<GpuMaterialData> mats = materials;
        if (mats.empty()) mats.push_back(GpuMaterialData{});
        std::vector<GpuLightData> lts = lights;
        bool hasEmissiveMesh = false;
        for (const auto& mat : mats) {
            if (mat.emissiveStrength[3] > 1e-4f &&
                (mat.emissiveStrength[0] + mat.emissiveStrength[1] + mat.emissiveStrength[2]) > 1e-4f) {
                hasEmissiveMesh = true;
                break;
            }
        }
        if (lts.empty() && !hasEmissiveMesh) {
            GpuLightData defSun{};
            defSun.posDirType[0] = 0.45f;
            defSun.posDirType[1] = 0.55f;
            defSun.posDirType[2] = 0.70f;
            defSun.posDirType[3] = 0.0f;
            defSun.colorIntensity[0] = 1.0f;
            defSun.colorIntensity[1] = 0.96f;
            defSun.colorIntensity[2] = 0.90f;
            defSun.colorIntensity[3] = 3.0f;
            defSun.sizeParams[0] = 0.03f;
            defSun.sizeParams[3] = 1.0f;
            lts.push_back(defSun);
        }
        if (lts.size() > 512) lts.resize(512);
        lightCount_ = static_cast<uint32_t>(lts.size());

        sceneHasCutout_ = false;
        for (const auto& mat : mats) {
            if ((mat.opacityFlags & 1u) != 0u) {
                sceneHasCutout_ = true;
                break;
            }
        }

        // Check whether we can take the ZERO-BLAS-REBUILD fast path (same geometry layout, only transforms/materials/lights changed!)
        if (sceneReady_ && !meshes.empty() && meshes.size() == cachedInstLayout_.size()) {
            bool geomMatches = true;
            for (size_t i = 0; i < meshes.size(); ++i) {
                if (meshes[i].geometryKey == 0 || meshes[i].geometryKey != cachedInstLayout_[i].geometryKey) {
                    geomMatches = false;
                    break;
                }
            }
            if (geomMatches) {
                updateTransformsMaterialsLightsFast(meshes, mats, lts);
                return;
            }
        }

        // Full geometry + BLAS build path
        vkDeviceWaitIdle(device_);
        clearScene();
        stats_.blasUncompactedBytes = 0;
        stats_.blasCompactedBytes = 0;

        std::vector<float> allVerts4;
        std::vector<float> allNorms4;
        std::vector<float> allUvs1;
        std::vector<uint32_t> allIndices;
        std::vector<uint32_t> allTriMats;
        std::vector<float> allDisplayColors4;
        std::vector<GpuInstanceData> instInfos;
        std::vector<VkAccelerationStructureInstanceKHR> vkInstances;
        cachedInstLayout_.clear();

        // Deduplicate BLASes within the scene when multiple instances share the same non-zero geometryKey!
        struct BuiltGeom {
            uint32_t vertexOffset = 0;
            uint32_t indexOffset = 0;
            uint32_t vertCount = 0;
            uint32_t triCount = 0;
            uint32_t blasIndex = 0;
            VkDeviceAddress blasAddress = 0;
            std::shared_ptr<const std::vector<uint32_t>> displayColorSrc;
        };
        std::unordered_map<uint64_t, BuiltGeom> dedupGeom;

        uint32_t totalTris = 0;
        for (const auto& m : meshes) {
            BuiltGeom bg{};
            auto dit = (m.geometryKey != 0) ? dedupGeom.find(m.geometryKey) : dedupGeom.end();
            if (dit != dedupGeom.end()) {
                bg = dit->second;
            } else {
                const uint32_t origVCount = static_cast<uint32_t>(m.positions.size() / 3);
                const uint32_t origICount = static_cast<uint32_t>(m.indices.size());
                if (origVCount < 3 || origICount < 3 || (origICount % 3) != 0) continue;
                std::vector<float> finalPos;
                std::vector<float> finalNorms;
                std::vector<float> finalUvs;
                std::vector<float> finalUvs1;
                std::vector<uint32_t> finalIdx;
                std::vector<uint32_t> finalDcSrc;

                const bool hasUvs = (m.uvs.size() == size_t(origVCount) * 2);
                const bool hasUvs1 = (m.uvs1.size() == size_t(origVCount) * 2);
                const bool hasNorms = (m.normals.size() == m.positions.size());
                const bool hasDc = (m.displayColors && m.displayColors->size() == size_t(origVCount) * 3);

                if (hasNorms) {
                    finalPos = m.positions;
                    finalNorms = m.normals;
                    finalIdx = m.indices;
                    if (hasDc) {
                        finalDcSrc.resize(origVCount);
                        for (uint32_t v = 0; v < origVCount; ++v) finalDcSrc[v] = v;
                    }
                    if (hasUvs) {
                        finalUvs = m.uvs;
                    } else {
                        finalUvs.resize(size_t(origVCount) * 2, 0.0f);
                        for (uint32_t v = 0; v < origVCount; ++v) {
                            computeAutoUv(
                                finalPos[v * 3 + 0], finalPos[v * 3 + 1], finalPos[v * 3 + 2],
                                finalNorms[v * 3 + 0], finalNorms[v * 3 + 1], finalNorms[v * 3 + 2],
                                finalUvs[v * 2 + 0], finalUvs[v * 2 + 1]);
                        }
                    }
                    finalUvs1 = hasUvs1 ? m.uvs1 : finalUvs;
                } else {
                    std::vector<float> avgN(origVCount * 3, 0.0f);
                    const uint32_t triCount = origICount / 3;
                    std::vector<std::array<float, 3>> faceN(triCount, {0.0f, 0.0f, 1.0f});
                    for (uint32_t ti = 0; ti < triCount; ++ti) {
                        const uint32_t a = m.indices[ti * 3 + 0];
                        const uint32_t b = m.indices[ti * 3 + 1];
                        const uint32_t c = m.indices[ti * 3 + 2];
                        if (a >= origVCount || b >= origVCount || c >= origVCount) continue;
                        const float ax = m.positions[a * 3 + 0], ay = m.positions[a * 3 + 1], az = m.positions[a * 3 + 2];
                        const float bx = m.positions[b * 3 + 0], by = m.positions[b * 3 + 1], bz = m.positions[b * 3 + 2];
                        const float cx = m.positions[c * 3 + 0], cy = m.positions[c * 3 + 1], cz = m.positions[c * 3 + 2];
                        const float e1x = bx - ax, e1y = by - ay, e1z = bz - az;
                        const float e2x = cx - ax, e2y = cy - ay, e2z = cz - az;
                        const float nx = e1y * e2z - e1z * e2y;
                        const float ny = e1z * e2x - e1x * e2z;
                        const float nz = e1x * e2y - e1y * e2x;
                        const float len = std::sqrt(nx * nx + ny * ny + nz * nz);
                        if (len > 1e-9f) faceN[ti] = {nx / len, ny / len, nz / len};
                        for (uint32_t vi : {a, b, c}) {
                            avgN[vi * 3 + 0] += nx;
                            avgN[vi * 3 + 1] += ny;
                            avgN[vi * 3 + 2] += nz;
                        }
                    }
                    for (uint32_t v = 0; v < origVCount; ++v) {
                        float& nx = avgN[v * 3 + 0];
                        float& ny = avgN[v * 3 + 1];
                        float& nz = avgN[v * 3 + 2];
                        const float len = std::sqrt(nx * nx + ny * ny + nz * nz);
                        if (len > 1e-8f) { nx /= len; ny /= len; nz /= len; }
                        else { nx = 0.0f; ny = 0.0f; nz = 1.0f; }
                    }

                    bool hasSharpCrease = false;
                    for (uint32_t ti = 0; ti < triCount && !hasSharpCrease; ++ti) {
                        const auto& fn = faceN[ti];
                        for (uint32_t k = 0; k < 3; ++k) {
                            const uint32_t vi = m.indices[ti * 3 + k];
                            if (vi >= origVCount) continue;
                            const float d = fn[0] * avgN[vi * 3 + 0] + fn[1] * avgN[vi * 3 + 1] + fn[2] * avgN[vi * 3 + 2];
                            if (d < 0.75f) { hasSharpCrease = true; break; }
                        }
                    }

                    if (!hasSharpCrease) {
                        finalPos = m.positions;
                        finalNorms = std::move(avgN);
                        finalIdx = m.indices;
                        if (hasDc) {
                            finalDcSrc.resize(origVCount);
                            for (uint32_t v = 0; v < origVCount; ++v) finalDcSrc[v] = v;
                        }
                        if (hasUvs) {
                            finalUvs = m.uvs;
                        } else {
                            finalUvs.resize(size_t(origVCount) * 2, 0.0f);
                            for (uint32_t v = 0; v < origVCount; ++v) {
                                computeAutoUv(
                                    finalPos[v * 3 + 0], finalPos[v * 3 + 1], finalPos[v * 3 + 2],
                                    finalNorms[v * 3 + 0], finalNorms[v * 3 + 1], finalNorms[v * 3 + 2],
                                    finalUvs[v * 2 + 0], finalUvs[v * 2 + 1]);
                            }
                        }
                        finalUvs1 = hasUvs1 ? m.uvs1 : finalUvs;
                    } else {
                        finalPos.reserve(triCount * 9);
                        finalNorms.reserve(triCount * 9);
                        finalUvs.reserve(triCount * 6);
                        finalUvs1.reserve(triCount * 6);
                        finalIdx.reserve(triCount * 3);
                        if (hasDc) finalDcSrc.reserve(triCount * 3);
                        for (uint32_t ti = 0; ti < triCount; ++ti) {
                            const auto& fn = faceN[ti];
                            for (uint32_t k = 0; k < 3; ++k) {
                                const uint32_t vi = m.indices[ti * 3 + k];
                                if (vi >= origVCount) continue;
                                const float px = m.positions[vi * 3 + 0];
                                const float py = m.positions[vi * 3 + 1];
                                const float pz = m.positions[vi * 3 + 2];
                                finalPos.push_back(px);
                                finalPos.push_back(py);
                                finalPos.push_back(pz);

                                const float ax = avgN[vi * 3 + 0], ay = avgN[vi * 3 + 1], az = avgN[vi * 3 + 2];
                                const float d = fn[0] * ax + fn[1] * ay + fn[2] * az;
                                const float nx = (d >= 0.75f) ? ax : fn[0];
                                const float ny = (d >= 0.75f) ? ay : fn[1];
                                const float nz = (d >= 0.75f) ? az : fn[2];
                                finalNorms.push_back(nx);
                                finalNorms.push_back(ny);
                                finalNorms.push_back(nz);

                                float u0Val = 0.0f, v0Val = 0.0f;
                                if (hasUvs) {
                                    u0Val = m.uvs[vi * 2 + 0];
                                    v0Val = m.uvs[vi * 2 + 1];
                                } else {
                                    computeAutoUv(px, py, pz, nx, ny, nz, u0Val, v0Val);
                                }
                                finalUvs.push_back(u0Val);
                                finalUvs.push_back(v0Val);
                                if (hasUvs1) {
                                    finalUvs1.push_back(m.uvs1[vi * 2 + 0]);
                                    finalUvs1.push_back(m.uvs1[vi * 2 + 1]);
                                } else {
                                    finalUvs1.push_back(u0Val);
                                    finalUvs1.push_back(v0Val);
                                }
                                if (hasDc) finalDcSrc.push_back(vi);
                                finalIdx.push_back(static_cast<uint32_t>(finalIdx.size()));
                            }
                        }
                    }
                }

                const uint32_t vCount = static_cast<uint32_t>(finalPos.size() / 3);
                const uint32_t iCount = static_cast<uint32_t>(finalIdx.size());
                if (vCount < 3 || iCount < 3 || (iCount % 3) != 0) continue;

                bg.vertexOffset = static_cast<uint32_t>(allVerts4.size() / 4);
                bg.indexOffset = static_cast<uint32_t>(allIndices.size());
                bg.vertCount = vCount;
                bg.triCount = iCount / 3;

                allVerts4.reserve(allVerts4.size() + vCount * 4);
                allNorms4.reserve(allNorms4.size() + vCount * 4);
                allUvs1.reserve(allUvs1.size() + vCount * 2);
                allDisplayColors4.reserve(allDisplayColors4.size() + vCount * 4);
                for (uint32_t v = 0; v < vCount; ++v) {
                    allVerts4.push_back(finalPos[v * 3 + 0]);
                    allVerts4.push_back(finalPos[v * 3 + 1]);
                    allVerts4.push_back(finalPos[v * 3 + 2]);
                    allVerts4.push_back(finalUvs[v * 2 + 0]);

                    allNorms4.push_back(finalNorms[v * 3 + 0]);
                    allNorms4.push_back(finalNorms[v * 3 + 1]);
                    allNorms4.push_back(finalNorms[v * 3 + 2]);
                    allNorms4.push_back(finalUvs[v * 2 + 1]);

                    allUvs1.push_back(finalUvs1[v * 2 + 0]);
                    allUvs1.push_back(finalUvs1[v * 2 + 1]);

                    if (hasDc && v < finalDcSrc.size()) {
                        const uint32_t sv = finalDcSrc[v];
                        const auto& dcs = *m.displayColors;
                        allDisplayColors4.push_back(dcs[sv * 3 + 0]);
                        allDisplayColors4.push_back(dcs[sv * 3 + 1]);
                        allDisplayColors4.push_back(dcs[sv * 3 + 2]);
                        allDisplayColors4.push_back(1.0f);
                    } else {
                        allDisplayColors4.push_back(1.0f);
                        allDisplayColors4.push_back(1.0f);
                        allDisplayColors4.push_back(1.0f);
                        allDisplayColors4.push_back(1.0f);
                    }
                }
                if (hasDc && finalDcSrc.size() == vCount) {
                    bg.displayColorSrc = std::make_shared<std::vector<uint32_t>>(std::move(finalDcSrc));
                }
                allIndices.insert(allIndices.end(), finalIdx.begin(), finalIdx.end());

                const uint32_t clampedMatId = std::min<uint32_t>(m.materialId, static_cast<uint32_t>(mats.size() - 1));
                if (m.triMaterialIds && m.triMaterialIds->size() == bg.triCount) {
                    allTriMats.reserve(allTriMats.size() + bg.triCount);
                    for (uint32_t tm : *m.triMaterialIds) {
                        allTriMats.push_back(std::min<uint32_t>(tm, static_cast<uint32_t>(mats.size() - 1)));
                    }
                } else {
                    allTriMats.insert(allTriMats.end(), bg.triCount, clampedMatId);
                }

                BlasEntry blasEntry = buildBlas(finalPos.data(), vCount, finalIdx.data(), iCount, m.deformable);
                bg.blasIndex = static_cast<uint32_t>(blases_.size());
                bg.blasAddress = blasEntry.as.address;
                blases_.push_back(std::move(blasEntry));
                stats_.blasBuilds += 1;

                if (m.geometryKey != 0) {
                    dedupGeom[m.geometryKey] = bg;
                }
            }

            const uint32_t instId = static_cast<uint32_t>(instInfos.size());
            const uint32_t instFlags = instanceInfoFlags(m);
            GpuInstanceData info = makeInstanceInfo(
                bg.indexOffset, bg.vertexOffset, m.materialId, mats.size(), instFlags, m.transform, m.transform, m.primId, m.instanceId);
            instInfos.push_back(info);

            VkAccelerationStructureInstanceKHR vkInst{};
            std::memcpy(vkInst.transform.matrix, m.transform, sizeof(float) * 12);
            vkInst.instanceCustomIndex = instId & 0x00FFFFFFu;
            vkInst.mask = 0xFF;
            vkInst.instanceShaderBindingTableRecordOffset = 0;
            vkInst.flags = instanceFlagsForMesh(m, mats);
            vkInst.accelerationStructureReference = bg.blasAddress;
            vkInstances.push_back(vkInst);

            CachedInstLayout layout{};
            layout.geometryKey = m.geometryKey;
            layout.vertexOffset = bg.vertexOffset;
            layout.indexOffset = bg.indexOffset;
            layout.vertCount = bg.vertCount;
            layout.triCount = bg.triCount;
            layout.blasIndex = bg.blasIndex;
            layout.blasAddress = bg.blasAddress;
            layout.vkFlags = vkInst.flags;
            layout.lastMaterialId = m.materialId;
            layout.hasTriMaterials = (m.triMaterialIds && !m.triMaterialIds->empty());
            layout.lastTriMatPtr = m.triMaterialIds;
            layout.lastDisplayColorsPtr = m.displayColors;
            layout.displayColorSrc = bg.displayColorSrc;
            std::memcpy(layout.prevTransform.data(), m.transform, sizeof(float) * 12);
            cachedInstLayout_.push_back(std::move(layout));
            totalTris += bg.triCount;
        }

        if (vkInstances.empty()) {
            const float dummyV[9] = {0, 0, -1e6f, 0.001f, 0, -1e6f, 0, 0.001f, -1e6f};
            const uint32_t dummyI[3] = {0, 1, 2};
            for (int v = 0; v < 3; ++v) {
                allVerts4.insert(allVerts4.end(), {dummyV[v * 3], dummyV[v * 3 + 1], dummyV[v * 3 + 2], 0.0f});
                allNorms4.insert(allNorms4.end(), {0.0f, 0.0f, 1.0f, 0.0f});
                allUvs1.insert(allUvs1.end(), {0.0f, 0.0f});
                allDisplayColors4.insert(allDisplayColors4.end(), {1.0f, 1.0f, 1.0f, 1.0f});
            }
            allIndices.insert(allIndices.end(), {0, 1, 2});
            allTriMats.push_back(0u);
            BlasEntry b = buildBlas(dummyV, 3, dummyI, 3);
            GpuInstanceData info{};
            instInfos.push_back(info);
            VkAccelerationStructureInstanceKHR vkInst{};
            vkInst.transform.matrix[0][0] = 1.0f;
            vkInst.transform.matrix[1][1] = 1.0f;
            vkInst.transform.matrix[2][2] = 1.0f;
            vkInst.instanceCustomIndex = 0;
            vkInst.mask = 0x01;
            vkInst.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
            vkInst.accelerationStructureReference = b.as.address;
            vkInstances.push_back(vkInst);
            blases_.push_back(std::move(b));
        }

        buildTlas(vkInstances);

        const uint32_t emissiveMeshLightCount = appendEmissiveMeshLights(meshes, mats, lts);
        sceneHasMeshLights_ = (emissiveMeshLightCount > 0u);
        lightCount_ = static_cast<uint32_t>(lts.size());
        if (lts.empty()) {
            GpuLightData dummy{};
            dummy.sizeParams[3] = 0.0f;
            lts.push_back(dummy);
        }

        std::vector<float> lightCdf = buildLightCdfTable(lts, lightCdfReady_);
        verticesBuf_ = makeUploadSsbo(allVerts4.data(), allVerts4.size() * sizeof(float));
        normalsBuf_ = makeUploadSsbo(allNorms4.data(), allNorms4.size() * sizeof(float));
        uv1Buf_ = makeUploadSsbo(allUvs1.data(), allUvs1.size() * sizeof(float));
        indicesBuf_ = makeUploadSsbo(allIndices.data(), allIndices.size() * sizeof(uint32_t));
        triMaterialsBuf_ = makeUploadSsbo(allTriMats.data(), allTriMats.size() * sizeof(uint32_t));
        displayColorsBuf_ = makeUploadSsbo(allDisplayColors4.data(), allDisplayColors4.size() * sizeof(float));
        instancesBuf_ = makeUploadSsbo(instInfos.data(), instInfos.size() * sizeof(GpuInstanceData));
        curInstInfos_ = std::move(instInfos);
        hasMotionPrevTransforms_ = false;
        materialsBuf_ = makeUploadSsbo(mats.data(), mats.size() * sizeof(GpuMaterialData));
        lightsBuf_ = makeUploadSsbo(lts.data(), lts.size() * sizeof(GpuLightData));
        lightCdfBuf_ = makeUploadSsbo(lightCdf.data(), lightCdf.size() * sizeof(float));
        lastMaterials_ = mats;
        lastLights_ = lts;
        lastDomeTint_ = domeTint_;
        lastDomeEnvToWorld_ = domeEnvToWorld_;
        lastDomeHasExplicitOffset_ = domeHasExplicitOffset_;
        hasPrevFrame_ = false;
        hasPrevReservoirs_ = false;
        hasPrevGiReservoirs_ = false;
        prevFrameWasTemporal_ = false;
        rcNeedsReset_ = true;
        taauHasPrev_ = false;
        exposureNeedsReset_ = true;

        sceneReady_ = true;
        frameIndex_ = 0;
        stats_.meshCount = static_cast<uint32_t>(meshes.size());
        stats_.triangleCount = totalTris;
        stats_.accumulatedSamples = 0;

        if (width_ > 0 && height_ > 0) {
            updateDescriptors();
        }
    }

    void resetAccumulation(bool invalidateHistory = false) {
        frameIndex_ = 0;
        stats_.accumulatedSamples = 0;
        if (invalidateHistory) {
            hasPrevFrame_ = false;
            hasPrevReservoirs_ = false;
            hasPrevGiReservoirs_ = false;
            prevFrameWasTemporal_ = false;
            rcNeedsReset_ = true;
            taauHasPrev_ = false;
            exposureNeedsReset_ = true;
            prevMultiViewProjs_.clear();
            prevMultiCamPos_.clear();
        }
    }

    // Single-dispatch multi-view atlas render for parallel Isaac Lab RL environments:
    // tiles `numViews` independent cameras of size `(tileW, tileH)` into a `(cols*tileW, rows*tileH)`
    // render target so all environments trace, denoise, and export AOVs in ONE Vulkan submission
    // with tile-clamped SVGF / ReSTIR / FXAA (zero cross-env bleeding).
    bool renderMultiViewPass(
        uint32_t tileW,
        uint32_t tileH,
        uint32_t numViews,
        const float* invViews16,
        const float* invProjs16,
        const float* viewProjs16,
        uint32_t sppPerFrame,
        uint32_t maxBounces,
        bool flipY,
        bool zUp,
        float exposure,
        bool enableDenoise,
        uint32_t* outCols = nullptr,
        uint32_t* outRows = nullptr) {
        if (!sceneReady_ || tileW == 0u || tileH == 0u || numViews == 0u ||
            !invViews16 || !invProjs16 || !viewProjs16) {
            return false;
        }
        if (numViews == 1u) {
            if (outCols) *outCols = 1u;
            if (outRows) *outRows = 1u;
            if (lastMultiNumViews_ != 1u || lastMultiTileW_ != tileW || lastMultiTileH_ != tileH) {
                resetAccumulation(/*invalidateHistory=*/true);
                lastMultiNumViews_ = 1u;
                lastMultiTileW_ = tileW;
                lastMultiTileH_ = tileH;
            } else if (hasPrevFrame_) {
                float diff = 0.0f;
                for (int i = 0; i < 16; ++i) diff = std::max(diff, std::abs(viewProjs16[i] - prevViewProj_[i]));
                if (diff > 1e-5f) resetAccumulation(/*invalidateHistory=*/false);
            }
            activeTileW_ = 0u;
            activeTileH_ = 0u;
            activeTileCols_ = 1u;
            activeNumViews_ = 1u;
            renderPass(
                tileW, tileH, invViews16, invProjs16, viewProjs16,
                sppPerFrame, maxBounces, flipY, zUp, exposure,
                nullptr, nullptr, enableDenoise, nullptr, 0u,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                false, 0.0f, 1.0f, 0.0f, true, true, nullptr);
            return true;
        }

        const uint32_t cols = std::max<uint32_t>(
            1u, static_cast<uint32_t>(std::ceil(std::sqrt(static_cast<double>(numViews)))));
        const uint32_t rows = (numViews + cols - 1u) / cols;
        const uint64_t atlasW64 = uint64_t(cols) * uint64_t(tileW);
        const uint64_t atlasH64 = uint64_t(rows) * uint64_t(tileH);
        if (atlasW64 == 0u || atlasH64 == 0u || atlasW64 > 16384u || atlasH64 > 16384u) {
            return false;
        }
        const uint32_t atlasW = static_cast<uint32_t>(atlasW64);
        const uint32_t atlasH = static_cast<uint32_t>(atlasH64);
        if (outCols) *outCols = cols;
        if (outRows) *outRows = rows;

        const bool layoutChanged = (lastMultiNumViews_ != numViews) ||
            (lastMultiTileW_ != tileW) || (lastMultiTileH_ != tileH);
        if (layoutChanged) {
            resetAccumulation(/*invalidateHistory=*/true);
            lastMultiNumViews_ = numViews;
            lastMultiTileW_ = tileW;
            lastMultiTileH_ = tileH;
        }

        bool anyCamMoved = false;
        const bool havePrevViews = hasPrevFrame_ && (prevMultiViewProjs_.size() == numViews) &&
            (prevMultiCamPos_.size() == numViews);
        std::vector<GpuViewCamera> cams(numViews);
        for (uint32_t i = 0u; i < numViews; ++i) {
            const float* iv = invViews16 + size_t(i) * 16u;
            const float* ip = invProjs16 + size_t(i) * 16u;
            const float* vp = viewProjs16 + size_t(i) * 16u;
            std::memcpy(cams[i].invView, iv, sizeof(float) * 16u);
            std::memcpy(cams[i].invProj, ip, sizeof(float) * 16u);
            std::memcpy(cams[i].viewProj, vp, sizeof(float) * 16u);
            if (havePrevViews) {
                std::memcpy(cams[i].prevViewProj, prevMultiViewProjs_[i].data(), sizeof(float) * 16u);
                cams[i].prevCamPos[0] = prevMultiCamPos_[i][0];
                cams[i].prevCamPos[1] = prevMultiCamPos_[i][1];
                cams[i].prevCamPos[2] = prevMultiCamPos_[i][2];
                cams[i].prevCamPos[3] = 0.0f;
                if (!anyCamMoved) {
                    for (int k = 0; k < 16; ++k) {
                        if (std::abs(vp[k] - prevMultiViewProjs_[i][k]) > 1e-5f) {
                            anyCamMoved = true;
                            break;
                        }
                    }
                }
            } else {
                std::memcpy(cams[i].prevViewProj, vp, sizeof(float) * 16u);
                cams[i].prevCamPos[0] = iv[12];
                cams[i].prevCamPos[1] = iv[13];
                cams[i].prevCamPos[2] = iv[14];
                cams[i].prevCamPos[3] = 0.0f;
            }
        }
        if (anyCamMoved) {
            resetAccumulation(/*invalidateHistory=*/false);
        }

        const VkDeviceSize neededBytes = VkDeviceSize(numViews) * sizeof(GpuViewCamera);
        bool rebindViewBuf = false;
        if (viewCamerasBuf_.buffer == VK_NULL_HANDLE || viewCamerasBuf_.size < neededBytes) {
            vkDeviceWaitIdle(device_);
            freeBuffer(viewCamerasBuf_);
            viewCamerasBuf_ = makeBuffer(
                neededBytes,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                true,
                false);
            rebindViewBuf = true;
        }
        std::memcpy(viewCamerasBuf_.mapped, cams.data(), static_cast<size_t>(neededBytes));
        flush(viewCamerasBuf_);
        ensureRenderTargets(atlasW, atlasH);
        if (rebindViewBuf) {
            updateDescriptors();
        }

        activeTileW_ = tileW;
        activeTileH_ = tileH;
        activeTileCols_ = cols;
        activeNumViews_ = numViews;
        renderPass(
            atlasW, atlasH, invViews16, invProjs16, viewProjs16,
            sppPerFrame, maxBounces, flipY, zUp, exposure,
            nullptr, nullptr, enableDenoise, nullptr, 0u,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            false, 0.0f, 1.0f, 0.0f, true, true, nullptr);
        activeTileW_ = 0u;
        activeTileH_ = 0u;
        activeTileCols_ = 1u;
        activeNumViews_ = 1u;

        prevMultiViewProjs_.resize(numViews);
        prevMultiCamPos_.resize(numViews);
        for (uint32_t i = 0u; i < numViews; ++i) {
            const float* iv = invViews16 + size_t(i) * 16u;
            const float* vp = viewProjs16 + size_t(i) * 16u;
            std::memcpy(prevMultiViewProjs_[i].data(), vp, sizeof(float) * 16u);
            prevMultiCamPos_[i] = {iv[12], iv[13], iv[14]};
        }
        return true;
    }

    void renderPass(
        uint32_t width,
        uint32_t height,
        const float invView16[16],
        const float invProj16[16],
        const float viewProj16[16],
        uint32_t sppPerFrame,
        uint32_t maxBounces,
        bool flipY,
        bool zUp,
        float exposure,
        uint8_t* outRgba8,
        float* outDepth = nullptr,
        bool enableDenoise = true,
        float* outLinearRgba4 = nullptr,
        uint32_t targetMaxSamples = 128u,
        uint16_t* outHalfRgba4 = nullptr,
        float* outNormal4 = nullptr,
        float* outAlbedo4 = nullptr,
        int32_t* outPrimId = nullptr,
        int32_t* outInstanceId = nullptr,
        float* outLinearDepth = nullptr,
        bool isOrtho = false,
        float apertureRadius = 0.0f,
        float focusDistance = 1.0f,
        float orthoPixelWidth = 0.0f,
        bool skipCpuColorReadback = false,
        bool skipCpuDepthReadback = false,
        bool* outOidnRan = nullptr) {
        if (!sceneReady_ || width == 0 || height == 0) return;

        // Direct renderPass callers (C ABI / standalone) may move the camera without calling resetAccumulation():
        // detect float viewProj drift > 1e-5f and switch to temporal reprojection instead of ghosting static accum.
        if (frameIndex_ > 0u && hasPrevFrame_ && activeNumViews_ <= 1u) {
            float vpDiff = 0.0f;
            for (int i = 0; i < 16; ++i) {
                vpDiff = std::max(vpDiff, std::abs(viewProj16[i] - prevViewProj_[i]));
            }
            if (vpDiff > 1e-5f) {
                resetAccumulation(/*invalidateHistory=*/false);
            }
        }

        const uint32_t nextAccumSamples = stats_.accumulatedSamples + std::max<uint32_t>(sppPerFrame, 1u);
        const bool wantNeural = enableDenoise &&
            (denoiserMode_ == "neural" || denoiserMode_ == "neural-wmma" || denoiserMode_ == "neural-alu") &&
            (neuralWmmaPipeline_ != VK_NULL_HANDLE || neuralAluPipeline_ != VK_NULL_HANDLE);
        const bool useNeuralWmma = wantNeural && (denoiserMode_ != "neural-alu") &&
            coopMatrixSupported_ && (neuralWmmaPipeline_ != VK_NULL_HANDLE);
        const bool useNeural = wantNeural && (useNeuralWmma || neuralAluPipeline_ != VK_NULL_HANDLE);
        const bool allowOidn = enableDenoise && !useNeural && oidn_.available() && denoiserMode_ != "atrous" && denoiserMode_ != "off";
        // Run Intel OIDN AI Denoiser on converged final frames with >= 64 accumulated samples
        // (avoiding both 32-SPP realtime CPU stalls/blotches and mid-convergence 64-SPP popping).
        const bool isConvergedFrame = (targetMaxSamples > 0u && nextAccumSamples >= targetMaxSamples);
        const bool isOidnCheckpoint = (isConvergedFrame && nextAccumSamples >= 64u) ||
            (targetMaxSamples == 0u && nextAccumSamples >= 64u && (nextAccumSamples % 64u) == 0u);
        const bool hasCpuColorDst = (outHalfRgba4 != nullptr) || (outRgba8 != nullptr) || (outLinearRgba4 != nullptr);
        const bool useOidn = allowOidn && hasCpuColorDst &&
            (denoiserMode_ == "oidn" || denoiserMode_ == "oidn-always" || isOidnCheckpoint);
        const bool useAtrous = enableDenoise && !useOidn && !useNeural && denoiserMode_ != "off" && denoisePipeline_ != VK_NULL_HANDLE;

        // Catmull-Rom + RCAS upscaler outputs full-res FP16 color into halfOutBuf_.
        // Keep trace resolution stable across OIDN checkpoints (run OIDN at traceW x traceH
        // and smoothly upsample into CPU color outputs) so hitting 64 SPP never wipes accumulated
        // samples or thrashes renderTargetGen_!
        const bool scalingActive = (renderScale_ < 0.999f) && (activeNumViews_ <= 1u) &&
            (aaPipeline_ != VK_NULL_HANDLE) && (outLinearRgba4 == nullptr);
        const uint32_t traceW = scalingActive
            ? std::max<uint32_t>(16u, static_cast<uint32_t>(std::lround(float(width) * renderScale_)) & ~1u)
            : width;
        const uint32_t traceH = scalingActive
            ? std::max<uint32_t>(16u, static_cast<uint32_t>(std::lround(float(height) * renderScale_)) & ~1u)
            : height;

        ensureRenderTargets(traceW, traceH, width, height);

        const bool useTaau = scalingActive && !useOidn && (upscalerMode_ == "taau") &&
            (taauPipeline_ != VK_NULL_HANDLE) && (activeNumViews_ <= 1u);
        const bool useFxaa = (!useOidn && !useTaau && scalingActive) ||
            (fxaaEnabled_ && !useOidn && !useTaau && aaPipeline_ != VK_NULL_HANDLE && (nextAccumSamples < 64u));
        const bool temporalActive = (frameIndex_ == 0u) && hasPrevFrame_ && temporalEnabled_ &&
            (apertureRadius <= 1e-6f) && (cameraDistortion_.model == 0);
        const bool useLightCdf = (lightCount_ > 8u) && lightCdfReady_;
        const bool restirActive = restirEnabled_ && (lightCount_ > 1u) && lightCdfReady_;
        const bool restirHasPrev = restirActive && hasPrevReservoirs_ && hasPrevFrame_;
        const bool restirGiActive = restirGiEnabled_ && (maxBounces >= 2u);
        const bool restirGiHasPrev = restirGiActive && hasPrevGiReservoirs_ && hasPrevFrame_;
        const bool radianceCacheActive = (rcResolvePipeline_ != VK_NULL_HANDLE) && (activeNumViews_ <= 1u) &&
            (maxBounces >= 2u) &&
            ((radianceCacheMode_ == "on") || (radianceCacheMode_ == "auto" && enableDenoise));
        const float effBloom = (enableDenoise || bloomExplicit_) ? bloomStrength_ : 0.0f;
        const bool wantBloom = (effBloom > 1e-4f);
        const bool wantAutoExp = autoExposureEnabled_;
        const bool wantMotionBlur = (motionBlurScale_ > 1e-4f) && (hasPrevFrame_ || temporalActive);
        const bool useWavefront = wavefrontReady_ && (activeNumViews_ <= 1u) && !sceneHasCutout_ &&
            ((wavefrontMode_ == "1" || wavefrontMode_ == "on") ||
             (wavefrontMode_ == "auto" && (traceW * traceH >= 921600u) && (sppPerFrame <= 4u)));
        const bool restirSpecActive = restirSpecEnabled_ && !useWavefront && (activeNumViews_ <= 1u) &&
            (maxBounces >= 2u) && (specResPipeline_ != VK_NULL_HANDLE);
        const bool usePostFx = (postPipeline_ != VK_NULL_HANDLE) && !useOidn &&
            (wantBloom || wantAutoExp || wantMotionBlur);

        GpuCameraParams cam{};
        std::memcpy(cam.invView, invView16, sizeof(cam.invView));
        std::memcpy(cam.invProj, invProj16, sizeof(cam.invProj));
        std::memcpy(cam.viewProj, viewProj16, sizeof(cam.viewProj));
        std::memcpy(cam.prevViewProj, hasPrevFrame_ ? prevViewProj_ : viewProj16, sizeof(cam.prevViewProj));
        cam.dims[0] = traceW;
        cam.dims[1] = traceH;
        cam.dims[2] = (frameIndex_ & 0xFFFFu) | ((totalFrameCounter_ & 0xFFFFu) << 16u);
        cam.dims[3] = std::max<uint32_t>(sppPerFrame, 1u);
        const bool domeLocalZUp = domeHasExplicitOffset_ ? false : zUp;
        cam.counts[0] = lightCount_;
        cam.counts[1] = std::clamp<uint32_t>(maxBounces, 1u, 10u);
        cam.counts[2] = flipY ? 1u : 0u;
        cam.counts[3] = (zUp ? 1u : 0u)
            | (sceneHasCutout_ ? 2u : 0u)
            | (domeLocalZUp ? 4u : 0u)
            | (isOrtho ? 8u : 0u)
            | (temporalActive ? 16u : 0u)
            | (useLightCdf ? 32u : 0u)
            | (restirActive ? 64u : 0u)
            | (prevFrameWasTemporal_ ? 128u : 0u)
            | (restirHasPrev ? 256u : 0u)
            | (restirGiActive ? 512u : 0u)
            | (restirGiHasPrev ? 1024u : 0u)
            | (sceneHasMeshLights_ ? 2048u : 0u)
            | (radianceCacheActive ? 4096u : 0u);
        cam.envParams[0] = domeTint_[0];
        cam.envParams[1] = domeTint_[1];
        cam.envParams[2] = domeTint_[2];
        cam.envParams[3] = exposure;
        cam.hdriParams[0] = envTexId_;
        cam.hdriParams[1] = textureCount_;
        cam.hdriParams[2] = (useAtrous || useNeural) ? 1 : (useOidn ? 2 : ((useFxaa || useTaau || usePostFx) ? 3 : 0));
        cam.hdriParams[3] = envHasCdf_ ? 1 : 0;
        std::memcpy(cam.domeEnvX, domeEnvToWorld_.data() + 0, sizeof(float) * 4);
        std::memcpy(cam.domeEnvY, domeEnvToWorld_.data() + 4, sizeof(float) * 4);
        std::memcpy(cam.domeEnvZ, domeEnvToWorld_.data() + 8, sizeof(float) * 4);
        // Pack previous camera world position into domeEnv{X,Y,Z}.w padding for exact motion-vector depth validation
        cam.domeEnvX[3] = hasPrevFrame_ ? prevCamPos_[0] : invView16[12];
        cam.domeEnvY[3] = hasPrevFrame_ ? prevCamPos_[1] : invView16[13];
        cam.domeEnvZ[3] = hasPrevFrame_ ? prevCamPos_[2] : invView16[14];
        cam.dofParams[0] = std::max(apertureRadius, 0.0f);
        cam.dofParams[1] = std::max(focusDistance, 1e-3f);
        cam.dofParams[2] = std::max(orthoPixelWidth, 0.0f);
        cam.dofParams[3] = 4.0f;
        cam.tileParams[0] = activeTileW_;
        cam.tileParams[1] = activeTileH_;
        cam.tileParams[2] = activeTileCols_;
        cam.tileParams[3] = activeNumViews_;
        cam.lensIntrinsics[0] = cameraDistortion_.fx;
        cam.lensIntrinsics[1] = cameraDistortion_.fy;
        cam.lensIntrinsics[2] = cameraDistortion_.cx;
        cam.lensIntrinsics[3] = cameraDistortion_.cy;
        cam.lensDist0[0] = cameraDistortion_.k1;
        cam.lensDist0[1] = cameraDistortion_.k2;
        cam.lensDist0[2] = cameraDistortion_.k3;
        cam.lensDist0[3] = cameraDistortion_.k4;
        cam.lensDist1[0] = cameraDistortion_.k5;
        cam.lensDist1[1] = cameraDistortion_.k6;
        cam.lensDist1[2] = cameraDistortion_.p1;
        cam.lensDist1[3] = cameraDistortion_.p2;
        cam.lensMeta[0] = float(cameraDistortion_.model);
        cam.lensMeta[1] = cameraDistortion_.srcWidth;
        cam.lensMeta[2] = cameraDistortion_.srcHeight;
        cam.lensMeta[3] = cameraDistortion_.maxFovRad;
        cam.clipRange[0] = cameraNearClip_;
        cam.clipRange[1] = cameraFarClip_;
        cam.clipRange[2] = 0.0f;
        cam.clipRange[3] = 0.0f;

        std::memcpy(camUbo_.mapped, &cam, sizeof(cam));
        flush(camUbo_);

        const auto t0 = std::chrono::steady_clock::now();

        beginCmd();
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(
            cmd_,
            VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0, 1, &mb, 0, nullptr, 0, nullptr);

        const uint32_t gx = (traceW + 7u) / 8u;
        const uint32_t gy = (traceH + 7u) / 8u;
        const uint32_t outGx = (width + 7u) / 8u;
        const uint32_t outGy = (height + 7u) / 8u;

        // Clear world-space radiance hash-grid cache before Pass 1 when scene/history invalidated
        if (rcNeedsReset_ && rcResolvePipeline_ != VK_NULL_HANDLE) {
            RcResolvePushConstants rcpc{};
            rcpc.numEntries = kRadianceCacheEntries;
            rcpc.resetAll = 1u;
            rcpc.emaAlpha = 0.25f;
            rcpc.maxIdleFrames = 24u;
            vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, rcResolvePipeline_);
            vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, rcResolvePipelineLayout_, 0, 1, &rcResolveSet_, 0, nullptr);
            vkCmdPushConstants(cmd_, rcResolvePipelineLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(rcpc), &rcpc);
            vkCmdDispatch(cmd_, (kRadianceCacheEntries + 255u) / 256u, 1u, 1u);

            VkMemoryBarrier rmb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            rmb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            rmb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            vkCmdPipelineBarrier(
                cmd_,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0, 1, &rmb, 0, nullptr, 0, nullptr);
            rcNeedsReset_ = false;
        }

        // Pass 1: Hardware Vulkan VK_KHR_ray_query Monte Carlo Path Tracing
        // Either Wavefront Path Tracing (Raygen -> Intersect -> 16-bucket Sort -> Shade -> Shadow -> Resolve)
        // OR classic single-pass Megakernel!
        const uint32_t parity = temporalParity_ & 1u;
        if (useWavefront) {
            auto wfBarrier = [&](bool forIndirect) {
                VkMemoryBarrier wmb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                wmb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                wmb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                    (forIndirect ? VkAccessFlags(VK_ACCESS_INDIRECT_COMMAND_READ_BIT) : VkAccessFlags(0));
                vkCmdPipelineBarrier(
                    cmd_,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                        (forIndirect ? VkPipelineStageFlags(VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT) : VkPipelineStageFlags(0)),
                    0, 1, &wmb, 0, nullptr, 0, nullptr);
            };
            const uint32_t maxRays = traceW * traceH;
            const uint32_t maxShadows = maxRays * 2u;
            const uint32_t wfSpp = std::max<uint32_t>(sppPerFrame, 1u);
            const uint32_t wfBounces = std::clamp<uint32_t>(maxBounces, 1u, 10u);
            // Offsets inside WfCountersBuf: 4 uints + 3*16 uints = 52 uints = 208 bytes
            constexpr VkDeviceSize kOffIndirectIntersect = 52u * sizeof(uint32_t);
            constexpr VkDeviceSize kOffIndirectShade = 56u * sizeof(uint32_t);
            constexpr VkDeviceSize kOffIndirectShadow = 60u * sizeof(uint32_t);

            for (uint32_t s = 0u; s < wfSpp; ++s) {
                if (s > 0u) wfBarrier(false);
                // Stage 1: Raygen (produces RayQueue[0], initializes counters & indirectIntersect)
                WfPushConstants wpc{s, 0u, 0u, maxRays};
                vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, wfRaygenPipeline_);
                vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, wfRaygenPipelineLayout_, 0, 1, &wfRaygenSet_, 0, nullptr);
                vkCmdPushConstants(cmd_, wfRaygenPipelineLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(wpc), &wpc);
                vkCmdDispatch(cmd_, gx, gy, 1u);

                for (uint32_t b = 0u; b < wfBounces; ++b) {
                    const uint32_t curQ = b & 1u;
                    const uint32_t nextQ = curQ ^ 1u;
                    wfBarrier(true);

                    // Stage 2: Pure BVH Intersect + 16-Bucket Material/Direction Classification
                    WfPushConstants ipc{s, b, curQ, maxRays};
                    vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, wfIntersectPipeline_);
                    vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, wfIntersectPipelineLayout_, 0, 1, &wfIntersectSets_[curQ], 0, nullptr);
                    vkCmdPushConstants(cmd_, wfIntersectPipelineLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ipc), &ipc);
                    vkCmdDispatchIndirect(cmd_, wfCountersBuf_.buffer, kOffIndirectIntersect);

                    wfBarrier(false);
                    // Stage 3a: 16-Bucket Prefix Sum + indirectShade setup
                    WfPushConstants spc0{s, b, 0u, nextQ};
                    vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, wfSortPipeline_);
                    vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, wfSortPipelineLayout_, 0, 1, &wfSortSet_, 0, nullptr);
                    vkCmdPushConstants(cmd_, wfSortPipelineLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(spc0), &spc0);
                    vkCmdDispatch(cmd_, 1u, 1u, 1u);

                    if (b > 0u) {
                        wfBarrier(true);
                        // Stage 3b: Parallel Scatter into Material/Direction-coherent sortedHitIdx[] (AMD SER on bounce 1+!)
                        WfPushConstants spc1{s, b, 1u, nextQ};
                        vkCmdPushConstants(cmd_, wfSortPipelineLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(spc1), &spc1);
                        vkCmdDispatchIndirect(cmd_, wfCountersBuf_.buffer, kOffIndirectShade);
                        wfBarrier(false);
                    } else {
                        wfBarrier(true);
                    }

                    // Stage 4: Material/Direction-Sorted Shading (ZERO rayQueryEXT -> Peak RDNA3 Occupancy!)
                    WfPushConstants shpc{s, b, nextQ, maxShadows};
                    vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, wfShadePipeline_);
                    vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, wfShadePipelineLayout_, 0, 1, &wfShadeSets_[curQ], 0, nullptr);
                    vkCmdPushConstants(cmd_, wfShadePipelineLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(shpc), &shpc);
                    vkCmdDispatchIndirect(cmd_, wfCountersBuf_.buffer, kOffIndirectShade);

                    wfBarrier(false);
                    // Stage 3c: Setup indirectShadow & next-bounce indirectIntersect
                    WfPushConstants spc2{s, b, 2u, nextQ};
                    vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, wfSortPipeline_);
                    vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, wfSortPipelineLayout_, 0, 1, &wfSortSet_, 0, nullptr);
                    vkCmdPushConstants(cmd_, wfSortPipelineLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(spc2), &spc2);
                    vkCmdDispatch(cmd_, 1u, 1u, 1u);

                    wfBarrier(true);
                    // Stage 5: Pure Hardware Terminate-On-First-Hit Shadow Queue
                    vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, wfShadowPipeline_);
                    vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, wfShadowPipelineLayout_, 0, 1, &wfShadowSet_, 0, nullptr);
                    vkCmdDispatchIndirect(cmd_, wfCountersBuf_.buffer, kOffIndirectShadow);
                }
            }

            wfBarrier(false);
            // Stage 6: Per-Pixel Split-NRD Resolve, Temporal Reprojection & Radiance Cache Deposit
            vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, wfResolvePipeline_);
            vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, wfResolvePipelineLayout_, 0, 1, &wfResolveSets_[parity], 0, nullptr);
            vkCmdDispatch(cmd_, gx, gy, 1u);
        } else {
            vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_);
            vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineLayout_, 0, 1, &descriptorSets_[parity], 0, nullptr);
            vkCmdDispatch(cmd_, gx, gy, 1u);
        }

        // Pass 1.2: Resolve World-Space Spatiotemporal Radiance Hash-Grid Cache (EMA + eviction)
        if (radianceCacheActive) {
            VkMemoryBarrier rmb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            rmb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            rmb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            vkCmdPipelineBarrier(
                cmd_,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0, 1, &rmb, 0, nullptr, 0, nullptr);

            RcResolvePushConstants rcpc{};
            rcpc.numEntries = kRadianceCacheEntries;
            rcpc.resetAll = 0u;
            rcpc.emaAlpha = 0.25f;
            rcpc.maxIdleFrames = 24u;
            vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, rcResolvePipeline_);
            vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, rcResolvePipelineLayout_, 0, 1, &rcResolveSet_, 0, nullptr);
            vkCmdPushConstants(cmd_, rcResolvePipelineLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(rcpc), &rcpc);
            vkCmdDispatch(cmd_, (kRadianceCacheEntries + 255u) / 256u, 1u, 1u);
        }

        // Pass 1.5: Spatiotemporal ReSTIR-GI Spatial Reuse (Jacobian + Visibility-Aware Pairwise MIS)
        const bool runRestirGiSpatial = restirGiActive && !useWavefront && restirGiSpatialEnabled_ && (giSpatialPipeline_ != VK_NULL_HANDLE);
        if (runRestirGiSpatial) {
            VkMemoryBarrier gmb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            gmb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            gmb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            vkCmdPipelineBarrier(
                cmd_,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0, 1, &gmb, 0, nullptr, 0, nullptr);

            RestirGiPushConstants gpc{};
            gpc.width = traceW;
            gpc.height = traceH;
            gpc.frameIdx = frameIndex_;
            gpc.totalFrameCounter = totalFrameCounter_;
            gpc.exposure = exposure;
            gpc.flags = ((cam.hdriParams[2] == 0) ? 1u : 0u)
                | 2u
                | ((frameIndex_ > 0u) ? 4u : 0u);
            gpc.tileW = activeTileW_;
            gpc.tileH = activeTileH_;

            vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, giSpatialPipeline_);
            vkCmdBindDescriptorSets(
                cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, giSpatialPipelineLayout_, 0, 1, &giSpatialSets_[parity], 0, nullptr);
            vkCmdPushConstants(
                cmd_, giSpatialPipelineLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(gpc), &gpc);
            vkCmdDispatch(cmd_, gx, gy, 1u);
        }

        // Pass 1.6: Spatiotemporal Specular ReSTIR (Roughness-Adaptive GGX Glossy Reflection Reuse)
        if (restirSpecActive) {
            VkMemoryBarrier smb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            smb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            smb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            vkCmdPipelineBarrier(
                cmd_,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0, 1, &smb, 0, nullptr, 0, nullptr);

            RestirSpecPushConstants spc{};
            spc.width = traceW;
            spc.height = traceH;
            spc.frameIdx = frameIndex_;
            spc.totalFrameCounter = totalFrameCounter_;
            spc.flags = 1u;
            spc.tileW = activeTileW_;
            spc.tileH = activeTileH_;

            vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, specResPipeline_);
            vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, specResPipelineLayout_, 0, 1, &specResSets_[parity], 0, nullptr);
            vkCmdPushConstants(cmd_, specResPipelineLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(spc), &spc);
            vkCmdDispatch(cmd_, gx, gy, 1u);
        }

        // Pass 2b: Vulkan GPU Real-Time Neural Denoiser (RDNA3/4 VK_KHR_cooperative_matrix WMMA or RDNA2 ALU)
        if (useNeural) {
            VkMemoryBarrier nmb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            nmb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            nmb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            vkCmdPipelineBarrier(
                cmd_,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0, 1, &nmb, 0, nullptr, 0, nullptr);

            NeuralDenoisePushConstants npc{};
            npc.width = traceW;
            npc.height = traceH;
            npc.exposure = exposure;
            npc.flags = (useFxaa || useTaau || usePostFx) ? 0u : 1u; // writeOutHalf if final stage
            npc.tileW = activeTileW_;
            npc.tileH = activeTileH_;

            VkPipeline np = useNeuralWmma ? neuralWmmaPipeline_ : neuralAluPipeline_;
            vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, np);
            vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, neuralPipelineLayout_, 0, 1, &neuralSets_[parity], 0, nullptr);
            vkCmdPushConstants(cmd_, neuralPipelineLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(npc), &npc);
            if (useNeuralWmma) {
                // 4x4 pixel tiles per Wave32 cooperative-matrix workgroup
                vkCmdDispatch(cmd_, (traceW + 3u) / 4u, (traceH + 3u) / 4u, 1u);
            } else {
                vkCmdDispatch(cmd_, gx, gy, 1u);
            }
        }

        int atrousPasses = 0;
        if (useAtrous) {
            atrousPasses = (nextAccumSamples < 64u) ? 5 : ((nextAccumSamples < 128u) ? 4 : 3);
            const float blend = (nextAccumSamples < 64u)
                ? 1.0f
                : ((nextAccumSamples < 192u)
                    ? std::clamp(1.0f - float(nextAccumSamples - 64u) / 640.0f, 0.88f, 1.0f)
                    : 0.85f);
            const uint32_t steps[5] = {1u, 2u, 4u, 8u, 16u};
            for (int p = 0; p < atrousPasses; ++p) {
                VkMemoryBarrier dmb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                dmb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                dmb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
                vkCmdPipelineBarrier(
                    cmd_,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0, 1, &dmb, 0, nullptr, 0, nullptr);

                DenoisePushConstants pc{};
                pc.width = traceW;
                pc.height = traceH;
                pc.stepSize = steps[p];
                // bit0 = last pass (remodulate albedo + ACES tonemap + write outHalfRgba4)
                // bit1 = first pass (demodulate albedo + 3x3 firefly suppression)
                // bit2 = skipOutHalf (downstream PostFX/TAAU/FXAA pass writes outHalfRgba4)
                pc.writeRgba = ((p == atrousPasses - 1) ? (1u | ((useFxaa || useTaau || usePostFx) ? 4u : 0u)) : 0u) | ((p == 0) ? 2u : 0u);
                pc.exposure = exposure;
                pc.blendFactor = blend;
                pc.tileW = activeTileW_;
                pc.tileH = activeTileH_;

                const int setIdx = (p == 0) ? (parity == 0u ? 0 : 3) : (((p & 1) == 1) ? 1 : 2);
                vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, denoisePipeline_);
                vkCmdBindDescriptorSets(
                    cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, denoisePipelineLayout_, 0, 1, &denoiseSets_[setIdx], 0, nullptr);
                vkCmdPushConstants(
                    cmd_, denoisePipelineLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                vkCmdDispatch(cmd_, gx, gy, 1u);
            }
        }

        int hdrSrcIdx = useNeural ? 1 : (!useAtrous ? 0 : (((atrousPasses & 1) == 0) ? 2 : 1));

        // Pass 2.5: Unified GPU Post-Processing Stack (Auto-Exposure Histogram, Physical HDR Bloom, Motion Blur)
        if (usePostFx) {
            auto postBarrier = [&]() {
                VkMemoryBarrier pmb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                pmb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                pmb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
                vkCmdPipelineBarrier(
                    cmd_,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0, 1, &pmb, 0, nullptr, 0, nullptr);
            };
            const uint32_t halfW = (traceW + 1u) / 2u;
            const uint32_t halfH = (traceH + 1u) / 2u;
            const uint32_t hGx = (halfW + 7u) / 8u;
            const uint32_t hGy = (halfH + 7u) / 8u;

            PostPushConstants ppc{};
            ppc.width = traceW;
            ppc.height = traceH;
            ppc.halfW = halfW;
            ppc.halfH = halfH;
            ppc.flags = (wantAutoExp ? 1u : 0u)
                | (wantBloom ? 2u : 0u)
                | (wantMotionBlur ? 4u : 0u)
                | (exposureNeedsReset_ ? 8u : 0u);
            ppc.bloomStrength = effBloom;
            ppc.bloomThreshold = bloomThreshold_;
            ppc.motionBlurScale = motionBlurScale_;
            ppc.baseExposure = exposure;
            ppc.tileW = activeTileW_;
            ppc.tileH = activeTileH_;

            vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, postPipeline_);
            vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, postPipelineLayout_, 0, 1, &postSets_[hdrSrcIdx], 0, nullptr);

            if (wantAutoExp) {
                postBarrier();
                ppc.mode = 0u;
                vkCmdPushConstants(cmd_, postPipelineLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ppc), &ppc);
                vkCmdDispatch(cmd_, gx, gy, 1u);

                postBarrier();
                ppc.mode = 1u;
                vkCmdPushConstants(cmd_, postPipelineLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ppc), &ppc);
                vkCmdDispatch(cmd_, 1u, 1u, 1u);
                exposureNeedsReset_ = false;
            }
            if (wantBloom) {
                postBarrier();
                ppc.mode = 2u;
                vkCmdPushConstants(cmd_, postPipelineLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ppc), &ppc);
                vkCmdDispatch(cmd_, hGx, hGy, 1u);

                postBarrier();
                ppc.mode = 3u;
                vkCmdPushConstants(cmd_, postPipelineLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ppc), &ppc);
                vkCmdDispatch(cmd_, hGx, hGy, 1u);

                postBarrier();
                ppc.mode = 4u;
                vkCmdPushConstants(cmd_, postPipelineLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ppc), &ppc);
                vkCmdDispatch(cmd_, hGx, hGy, 1u);
            }
            postBarrier();
            ppc.mode = 5u;
            vkCmdPushConstants(cmd_, postPipelineLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ppc), &ppc);
            vkCmdDispatch(cmd_, gx, gy, 1u);

            hdrSrcIdx = 3; // downstream TAAU / FXAA / readback consumes postOutBuf_
        }

        // Pass 3: Motion-Vector Temporal Upscaling (TAAU) OR Post-Tonemap FXAA 3.11 / Spatial Upscale
        if (useTaau) {
            VkMemoryBarrier tmb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            tmb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            tmb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            vkCmdPipelineBarrier(
                cmd_,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0, 1, &tmb, 0, nullptr, 0, nullptr);

            const uint32_t taauSetIdx = uint32_t(hdrSrcIdx) * 2u + (taauParity_ & 1u);
            TaauPushConstants tpc{};
            tpc.srcWidth = traceW;
            tpc.srcHeight = traceH;
            tpc.dstWidth = width;
            tpc.dstHeight = height;
            tpc.exposure = exposure;
            tpc.jitterX = 0.0f;
            tpc.jitterY = 0.0f;
            tpc.flags = (taauHasPrev_ ? 1u : 0u)
                | (fxaaEnabled_ ? 2u : 0u)
                | ((frameIndex_ == 0u && hasPrevFrame_) ? 4u : 0u);
            tpc.tileW = activeTileW_;
            tpc.tileH = activeTileH_;

            vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, taauPipeline_);
            vkCmdBindDescriptorSets(
                cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, taauPipelineLayout_, 0, 1, &taauSets_[taauSetIdx], 0, nullptr);
            vkCmdPushConstants(
                cmd_, taauPipelineLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(tpc), &tpc);
            vkCmdDispatch(cmd_, outGx, outGy, 1u);
            taauHasPrev_ = true;
            taauParity_ ^= 1u;
        } else if (useFxaa || usePostFx) {
            VkMemoryBarrier amb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            amb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            amb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            vkCmdPipelineBarrier(
                cmd_,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0, 1, &amb, 0, nullptr, 0, nullptr);

            FxaaPushConstants fpc{};
            fpc.width = traceW;
            fpc.height = traceH;
            fpc.exposure = exposure;
            fpc.enableAa = useFxaa ? 1u : 0u;
            fpc.tileW = activeTileW_;
            fpc.tileH = activeTileH_;
            fpc.dstWidth = width;
            fpc.dstHeight = height;

            vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, aaPipeline_);
            vkCmdBindDescriptorSets(
                cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, aaPipelineLayout_, 0, 1, &aaSets_[hdrSrcIdx], 0, nullptr);
            vkCmdPushConstants(
                cmd_, aaPipelineLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(fpc), &fpc);
            vkCmdDispatch(cmd_, outGx, outGy, 1u);
        }

        // Fast GPU-packed Float16Vec4 readback ONLY when CPU readback is requested
        // (skipped completely on interactive Vulkan<->OpenGL zero-copy frames!).
        const bool needHalfCopy = !useOidn && !skipCpuColorReadback &&
            (outHalfRgba4 != nullptr || (outRgba8 != nullptr && outLinearRgba4 == nullptr));
        const bool needDepthCopy = !skipCpuDepthReadback && (outDepth != nullptr);
        const bool needLinearCopy = useOidn || (outLinearRgba4 != nullptr);
        const bool needNormalCopy = useOidn || (outNormal4 != nullptr) || (outLinearDepth != nullptr);
        const bool needAlbedoCopy = useOidn || (outAlbedo4 != nullptr);
        const bool needIdsCopy = (outPrimId != nullptr) || (outInstanceId != nullptr);
        const VkDeviceSize nPixDev = VkDeviceSize(traceW) * VkDeviceSize(traceH);
        const VkDeviceSize nOutPixDev = VkDeviceSize(width) * VkDeviceSize(height);
        const VkDeviceSize vec4Bytes = nPixDev * 4u * sizeof(float);
        const VkDeviceSize halfBytes = nOutPixDev * 4u * sizeof(uint16_t);
        const VkDeviceSize depthBytes = nPixDev * sizeof(float);
        const VkDeviceSize idsBytes = nPixDev * 2u * sizeof(int32_t);

        // Lazy on-demand staging allocation (saves ~52 MB @ 720p / ~468 MB @ 4K when AOVs/OIDN unused!)
        if (needHalfCopy) ensureStagingBuf(stageHalfBuf_, halfBytes);
        if (needDepthCopy) ensureStagingBuf(stageDepthBuf_, depthBytes);
        if (needLinearCopy) ensureStagingBuf(stageColorBuf_, vec4Bytes);
        if (needAlbedoCopy) ensureStagingBuf(stageAlbedoBuf_, vec4Bytes);
        if (needNormalCopy) ensureStagingBuf(stageNormalBuf_, vec4Bytes);
        if (needIdsCopy) ensureStagingBuf(stageIdsBuf_, idsBytes);

        const bool needGiFallbackCopy = restirGiActive && !runRestirGiSpatial;
        if (needHalfCopy || needDepthCopy || needLinearCopy || needNormalCopy || needAlbedoCopy || needIdsCopy ||
            temporalEnabled_ || needGiFallbackCopy || skipCpuColorReadback || skipCpuDepthReadback) {
            VkMemoryBarrier cmb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            cmb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            cmb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT;
            vkCmdPipelineBarrier(
                cmd_,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                0, 1, &cmb, 0, nullptr, 0, nullptr);

            if (needHalfCopy) {
                VkBufferCopy hReg{0, 0, halfBytes};
                vkCmdCopyBuffer(cmd_, outColorBuf_.buffer, stageHalfBuf_.buffer, 1, &hReg);
            }
            if (needDepthCopy) {
                VkBufferCopy dReg{0, 0, depthBytes};
                vkCmdCopyBuffer(cmd_, outDepthBuf_.buffer, stageDepthBuf_.buffer, 1, &dReg);
            }
            if (needLinearCopy) {
                VkBufferCopy copyReg{0, 0, vec4Bytes};
                VkBuffer srcColor = accumBuf_.buffer;
                if (usePostFx) {
                    srcColor = postOutBuf_.buffer;
                } else if (useNeural) {
                    srcColor = denoisePingBuf_.buffer;
                } else if (useAtrous) {
                    srcColor = ((atrousPasses & 1) == 0) ? denoisePongBuf_.buffer : denoisePingBuf_.buffer;
                }
                vkCmdCopyBuffer(cmd_, srcColor, stageColorBuf_.buffer, 1, &copyReg);
            }
            if (needAlbedoCopy) {
                VkBufferCopy copyReg{0, 0, vec4Bytes};
                vkCmdCopyBuffer(cmd_, gbufAlbedoBuf_.buffer, stageAlbedoBuf_.buffer, 1, &copyReg);
            }
            if (needNormalCopy) {
                VkBufferCopy copyReg{0, 0, vec4Bytes};
                vkCmdCopyBuffer(cmd_, gbufNormalDepthBuf_.buffer, stageNormalBuf_.buffer, 1, &copyReg);
            }
            if (needIdsCopy) {
                VkBufferCopy idReg{0, 0, idsBytes};
                vkCmdCopyBuffer(cmd_, outIdsBuf_.buffer, stageIdsBuf_.buffer, 1, &idReg);
            }
            // Ping-pong descriptor parity eliminates 265.5 MB/frame (531 MB R+W @ 1080p) of copies for
            // diffAccum, specAccum, moments, ReSTIR-DI reservoirs, and ReSTIR-GI spatial reservoirs.
            // Only external-memory-exported gbufNormalDepthBuf_ & outIdsBuf_ stay at fixed addresses.
            if (temporalEnabled_) {
                VkBufferCopy v4Reg{0, 0, vec4Bytes};
                VkBufferCopy idReg{0, 0, idsBytes};
                vkCmdCopyBuffer(cmd_, gbufNormalDepthBuf_.buffer, prevGbufNormalDepthBuf_.buffer, 1, &v4Reg);
                vkCmdCopyBuffer(cmd_, outIdsBuf_.buffer, prevIdsBuf_.buffer, 1, &idReg);
            }
            if (needGiFallbackCopy) {
                VkBufferCopy giReg{0, 0, vec4Bytes * 4u};
                VkBuffer dstGiBuf = (parity == 0u) ? spatialGiReservoirsBuf_.buffer : prevGiReservoirsBuf_.buffer;
                vkCmdCopyBuffer(cmd_, curGiReservoirsBuf_.buffer, dstGiBuf, 1, &giReg);
            }
        }

        VkMemoryBarrier mbOut{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mbOut.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        mbOut.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(
            cmd_,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_HOST_BIT,
            0, 1, &mbOut, 0, nullptr, 0, nullptr);
        submitCmd();

        const size_t nPix = size_t(width) * size_t(height);
        const size_t nTracePix = size_t(traceW) * size_t(traceH);
        const bool traceMatchesOut = (traceW == width) && (traceH == height);
        auto acesTonemapScalar = [](float x) -> float {
            if (!std::isfinite(x) || x <= 0.0f) return 0.0f;
            x = std::min(x, 65504.0f);
            constexpr float a = 2.51f, b = 0.03f, c = 2.43f, d = 0.59f, e = 0.14f;
            return std::clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0f, 1.0f);
        };
        auto linToSrgbByte = [](float c) -> uint8_t {
            c = std::clamp(c, 0.0f, 1.0f);
            const float s = (c <= 0.0031308f) ? (c * 12.92f) : (1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f);
            return static_cast<uint8_t>(std::clamp(s * 255.0f + 0.5f, 0.0f, 255.0f));
        };
        auto floatToHalfBits = [](float f) -> uint16_t {
            return encodeHalfBits(f);
        };
        auto halfBitsToFloat = [](uint16_t h) -> float {
            const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16u;
            const uint32_t exp = (h >> 10u) & 0x1Fu;
            const uint32_t mant = h & 0x03FFu;
            uint32_t u = 0;
            if (exp == 0u) {
                if (mant == 0u) {
                    u = sign;
                } else {
                    float v = std::ldexp(static_cast<float>(mant), -24);
                    return (sign != 0u) ? -v : v;
                }
            } else if (exp == 31u) {
                u = sign | 0x7F800000u | (mant << 13u);
            } else {
                u = sign | ((exp + 112u) << 23u) | (mant << 13u);
            }
            float out = 0.0f;
            std::memcpy(&out, &u, sizeof(out));
            return out;
        };

        bool oidnRan = false;
        const float* linearSrc = nullptr;
        if (useOidn) {
            invalidate(stageColorBuf_);
            invalidate(stageAlbedoBuf_);
            invalidate(stageNormalBuf_);
            oidnOutScratch_.resize(nTracePix * 4u);
            oidnRan = oidn_.denoiseRgba4(
                traceW, traceH,
                static_cast<const float*>(stageColorBuf_.mapped),
                static_cast<const float*>(stageAlbedoBuf_.mapped),
                static_cast<const float*>(stageNormalBuf_.mapped),
                oidnOutScratch_.data(),
                /*highQuality=*/nextAccumSamples >= 16u);
            linearSrc = oidnRan ? oidnOutScratch_.data() : static_cast<const float*>(stageColorBuf_.mapped);
        } else if (needLinearCopy) {
            invalidate(stageColorBuf_);
            linearSrc = static_cast<const float*>(stageColorBuf_.mapped);
        }

        auto sampleLinearBilinear = [&](const float* src, uint32_t x, uint32_t y, float outRgb[3]) {
            if (traceMatchesOut) {
                const size_t idx = (size_t(y) * size_t(width) + size_t(x)) * 4u;
                outRgb[0] = src[idx + 0];
                outRgb[1] = src[idx + 1];
                outRgb[2] = src[idx + 2];
                return;
            }
            const float u = (float(x) + 0.5f) * (float(traceW) / float(width)) - 0.5f;
            const float v = (float(y) + 0.5f) * (float(traceH) / float(height)) - 0.5f;
            const float cu = std::clamp(u, 0.0f, float(traceW - 1u));
            const float cv = std::clamp(v, 0.0f, float(traceH - 1u));
            const int x0 = static_cast<int>(std::floor(cu));
            const int y0 = static_cast<int>(std::floor(cv));
            const float fx = cu - float(x0);
            const float fy = cv - float(y0);
            const float fx2 = fx * fx, fx3 = fx2 * fx;
            const float fy2 = fy * fy, fy3 = fy2 * fy;
            const float wx[4] = {
                -0.5f * fx3 + fx2 - 0.5f * fx,
                 1.5f * fx3 - 2.5f * fx2 + 1.0f,
                -1.5f * fx3 + 2.0f * fx2 + 0.5f * fx,
                 0.5f * fx3 - 0.5f * fx2
            };
            const float wy[4] = {
                -0.5f * fy3 + fy2 - 0.5f * fy,
                 1.5f * fy3 - 2.5f * fy2 + 1.0f,
                -1.5f * fy3 + 2.0f * fy2 + 0.5f * fy,
                 0.5f * fy3 - 0.5f * fy2
            };
            const int maxX = static_cast<int>(traceW) - 1;
            const int maxY = static_cast<int>(traceH) - 1;
            float sum[3] = {0.0f, 0.0f, 0.0f};
            float mn[3] = {1e9f, 1e9f, 1e9f};
            float mx[3] = {-1e9f, -1e9f, -1e9f};
            for (int dy = -1; dy <= 2; ++dy) {
                const int sy = std::clamp(y0 + dy, 0, maxY);
                const float wyv = wy[dy + 1];
                float row[3] = {0.0f, 0.0f, 0.0f};
                for (int dx = -1; dx <= 2; ++dx) {
                    const int sx = std::clamp(x0 + dx, 0, maxX);
                    const size_t idx = (size_t(sy) * size_t(traceW) + size_t(sx)) * 4u;
                    const float wxv = wx[dx + 1];
                    for (int c = 0; c < 3; ++c) {
                        const float val = src[idx + c];
                        if (dx >= 0 && dx <= 1 && dy >= 0 && dy <= 1) {
                            mn[c] = std::min(mn[c], val);
                            mx[c] = std::max(mx[c], val);
                        }
                        row[c] += val * wxv;
                    }
                }
                for (int c = 0; c < 3; ++c) sum[c] += row[c] * wyv;
            }
            for (int c = 0; c < 3; ++c) outRgb[c] = std::clamp(sum[c], mn[c], mx[c]);
        };

        const float effExp = std::max(exposure, 0.01f);
        if (outOidnRan) *outOidnRan = oidnRan;
        if (outHalfRgba4 && (!skipCpuColorReadback || useOidn)) {
            if (!useOidn && needHalfCopy) {
                invalidate(stageHalfBuf_);
                std::memcpy(outHalfRgba4, stageHalfBuf_.mapped, nPix * 4u * sizeof(uint16_t));
            } else if (linearSrc) {
                constexpr uint16_t kHalfOne = 0x3C00u;
                for (uint32_t y = 0; y < height; ++y) {
                    for (uint32_t x = 0; x < width; ++x) {
                        float rgb[3];
                        sampleLinearBilinear(linearSrc, x, y, rgb);
                        const size_t i = size_t(y) * size_t(width) + size_t(x);
                        outHalfRgba4[i * 4 + 0] = floatToHalfBits(acesTonemapScalar(rgb[0] * effExp));
                        outHalfRgba4[i * 4 + 1] = floatToHalfBits(acesTonemapScalar(rgb[1] * effExp));
                        outHalfRgba4[i * 4 + 2] = floatToHalfBits(acesTonemapScalar(rgb[2] * effExp));
                        outHalfRgba4[i * 4 + 3] = kHalfOne;
                    }
                }
            }
        }
        if (outLinearRgba4 && linearSrc) {
            for (uint32_t y = 0; y < height; ++y) {
                for (uint32_t x = 0; x < width; ++x) {
                    float rgb[3];
                    sampleLinearBilinear(linearSrc, x, y, rgb);
                    const size_t i = size_t(y) * size_t(width) + size_t(x);
                    outLinearRgba4[i * 4 + 0] = acesTonemapScalar(rgb[0] * effExp);
                    outLinearRgba4[i * 4 + 1] = acesTonemapScalar(rgb[1] * effExp);
                    outLinearRgba4[i * 4 + 2] = acesTonemapScalar(rgb[2] * effExp);
                    outLinearRgba4[i * 4 + 3] = 1.0f;
                }
            }
        }
        if (outRgba8) {
            if (linearSrc) {
                for (uint32_t y = 0; y < height; ++y) {
                    for (uint32_t x = 0; x < width; ++x) {
                        float rgb[3];
                        sampleLinearBilinear(linearSrc, x, y, rgb);
                        const size_t i = size_t(y) * size_t(width) + size_t(x);
                        outRgba8[i * 4 + 0] = linToSrgbByte(acesTonemapScalar(rgb[0] * effExp));
                        outRgba8[i * 4 + 1] = linToSrgbByte(acesTonemapScalar(rgb[1] * effExp));
                        outRgba8[i * 4 + 2] = linToSrgbByte(acesTonemapScalar(rgb[2] * effExp));
                        outRgba8[i * 4 + 3] = 255u;
                    }
                }
            } else if (needHalfCopy) {
                invalidate(stageHalfBuf_);
                const auto* hp = static_cast<const uint16_t*>(stageHalfBuf_.mapped);
                for (size_t i = 0; i < nPix; ++i) {
                    outRgba8[i * 4 + 0] = linToSrgbByte(halfBitsToFloat(hp[i * 4 + 0]));
                    outRgba8[i * 4 + 1] = linToSrgbByte(halfBitsToFloat(hp[i * 4 + 1]));
                    outRgba8[i * 4 + 2] = linToSrgbByte(halfBitsToFloat(hp[i * 4 + 2]));
                    outRgba8[i * 4 + 3] = 255u;
                }
            }
        }
        auto srcIdxForOut = [&](uint32_t x, uint32_t y) -> size_t {
            const uint32_t sx = (x * traceW) / width;
            const uint32_t sy = (y * traceH) / height;
            return size_t(sy) * size_t(traceW) + size_t(sx);
        };
        if (outDepth && !skipCpuDepthReadback) {
            invalidate(stageDepthBuf_);
            const auto* srcDepth = static_cast<const float*>(stageDepthBuf_.mapped);
            if (traceMatchesOut) {
                std::memcpy(outDepth, srcDepth, nPix * sizeof(float));
            } else {
                for (uint32_t y = 0; y < height; ++y) {
                    const size_t syOff = size_t((y * traceH) / height) * size_t(traceW);
                    for (uint32_t x = 0; x < width; ++x) {
                        outDepth[size_t(y) * size_t(width) + size_t(x)] = srcDepth[syOff + size_t((x * traceW) / width)];
                    }
                }
            }
        }
        if (needNormalCopy) {
            if (!useOidn) invalidate(stageNormalBuf_);
            const auto* nd = static_cast<const float*>(stageNormalBuf_.mapped);
            if (outNormal4) {
                for (uint32_t y = 0; y < height; ++y) {
                    for (uint32_t x = 0; x < width; ++x) {
                        const size_t dst = size_t(y) * size_t(width) + size_t(x);
                        const size_t src = traceMatchesOut ? dst : srcIdxForOut(x, y);
                        const float nx = nd[src * 4 + 0];
                        const float ny = nd[src * 4 + 1];
                        const float nz = nd[src * 4 + 2];
                        const float len = std::sqrt(nx * nx + ny * ny + nz * nz);
                        const float inv = (len > 1e-5f) ? (1.0f / len) : 0.0f;
                        outNormal4[dst * 4 + 0] = nx * inv;
                        outNormal4[dst * 4 + 1] = ny * inv;
                        outNormal4[dst * 4 + 2] = nz * inv;
                        outNormal4[dst * 4 + 3] = (nd[src * 4 + 3] > 5e4f) ? 0.0f : 1.0f;
                    }
                }
            }
            if (outLinearDepth) {
                for (uint32_t y = 0; y < height; ++y) {
                    for (uint32_t x = 0; x < width; ++x) {
                        const size_t dst = size_t(y) * size_t(width) + size_t(x);
                        const size_t src = traceMatchesOut ? dst : srcIdxForOut(x, y);
                        const float d = nd[src * 4 + 3];
                        outLinearDepth[dst] = (d > 5e4f) ? 0.0f : d;
                    }
                }
            }
        }
        if (outAlbedo4 && needAlbedoCopy) {
            if (!useOidn) invalidate(stageAlbedoBuf_);
            const auto* alb = static_cast<const float*>(stageAlbedoBuf_.mapped);
            if (traceMatchesOut) {
                std::memcpy(outAlbedo4, alb, nPix * 4u * sizeof(float));
            } else {
                for (uint32_t y = 0; y < height; ++y) {
                    for (uint32_t x = 0; x < width; ++x) {
                        const size_t dst = size_t(y) * size_t(width) + size_t(x);
                        const size_t src = srcIdxForOut(x, y);
                        std::memcpy(&outAlbedo4[dst * 4], &alb[src * 4], 4u * sizeof(float));
                    }
                }
            }
        }
        if (needIdsCopy) {
            invalidate(stageIdsBuf_);
            const auto* ids = static_cast<const int32_t*>(stageIdsBuf_.mapped);
            if (outPrimId) {
                for (uint32_t y = 0; y < height; ++y) {
                    for (uint32_t x = 0; x < width; ++x) {
                        const size_t dst = size_t(y) * size_t(width) + size_t(x);
                        const size_t src = traceMatchesOut ? dst : srcIdxForOut(x, y);
                        outPrimId[dst] = ids[src * 2 + 0];
                    }
                }
            }
            if (outInstanceId) {
                for (uint32_t y = 0; y < height; ++y) {
                    for (uint32_t x = 0; x < width; ++x) {
                        const size_t dst = size_t(y) * size_t(width) + size_t(x);
                        const size_t src = traceMatchesOut ? dst : srcIdxForOut(x, y);
                        outInstanceId[dst] = ids[src * 2 + 1];
                    }
                }
            }
        }

        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        std::memcpy(prevViewProj_, viewProj16, sizeof(prevViewProj_));
        prevCamPos_[0] = invView16[12];
        prevCamPos_[1] = invView16[13];
        prevCamPos_[2] = invView16[14];
        hasPrevFrame_ = true;
        prevFrameWasTemporal_ = temporalActive;
        if (restirActive) {
            hasPrevReservoirs_ = true;
        }
        if (restirGiActive) {
            hasPrevGiReservoirs_ = true;
        }
        // Once a motion frame has rendered, sync prevModelRow = modelRow so subsequent static-object /
        // camera-only frames never re-apply stale object motion vectors.
        if (hasMotionPrevTransforms_ && instancesBuf_.mapped && !curInstInfos_.empty()) {
            for (auto& info : curInstInfos_) {
                std::memcpy(info.prevModelRow0, info.modelRow0, sizeof(float) * 4);
                std::memcpy(info.prevModelRow1, info.modelRow1, sizeof(float) * 4);
                std::memcpy(info.prevModelRow2, info.modelRow2, sizeof(float) * 4);
            }
            const VkDeviceSize instBytes = curInstInfos_.size() * sizeof(GpuInstanceData);
            if (instBytes <= instancesBuf_.size) {
                std::memcpy(instancesBuf_.mapped, curInstInfos_.data(), instBytes);
                flush(instancesBuf_);
            }
            hasMotionPrevTransforms_ = false;
        }
        frameIndex_ += 1u;
        totalFrameCounter_ += 1u;
        temporalParity_ ^= 1u;
        stats_.accumulatedSamples = nextAccumSamples;
        stats_.lastRenderMs = ms;
        stats_.denoiserBackend = oidnRan
            ? ("OIDN " + oidn_.backendName())
            : (useNeural
                ? (useNeuralWmma ? "Vulkan WMMA Cooperative-Matrix Neural" : "Vulkan ALU Neural")
                : (useAtrous ? (temporalEnabled_ ? "Vulkan Split-NRD SVGF" : "Vulkan Split-NRD A-Trous") : "None"));
        stats_.radianceCacheActive = radianceCacheActive;
        stats_.taauActive = useTaau;
        stats_.postFxActive = usePostFx;
        stats_.wavefrontActive = useWavefront;
        stats_.restirSpecActive = restirSpecActive;
        stats_.neuralWmmaSupported = coopMatrixSupported_;
        stats_.neuralDenoiseActive = useNeural;
        const double estRays = double(width) * double(height) * double(std::max<uint32_t>(sppPerFrame, 1u)) * 3.5;
        stats_.mraysPerSec = (ms > 1e-4) ? (estRays / (ms * 1000.0)) : 0.0;
    }

private:
    struct Buffer {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        VkDeviceSize size = 0;
        void* mapped = nullptr;
        VkMemoryPropertyFlags properties = 0;
    };

    struct AS {
        VkAccelerationStructureKHR handle = VK_NULL_HANDLE;
        Buffer storage;
        VkDeviceAddress address = 0;
    };

    struct BlasEntry {
        Buffer verts;
        Buffer inds;
        AS as;
        uint32_t vertCount = 0;
        uint32_t indexCount = 0;
        bool allowUpdate = false;
        VkDeviceSize updateScratchSize = 0;
    };

    struct CachedInstLayout {
        uint64_t geometryKey = 0;
        uint32_t vertexOffset = 0;
        uint32_t indexOffset = 0;
        uint32_t vertCount = 0;
        uint32_t triCount = 0;
        uint32_t blasIndex = 0;
        VkDeviceAddress blasAddress = 0;
        VkGeometryInstanceFlagsKHR vkFlags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
        uint32_t lastMaterialId = 0;
        bool hasTriMaterials = false;
        std::shared_ptr<const std::vector<uint32_t>> lastTriMatPtr;
        std::shared_ptr<const std::vector<float>> lastDisplayColorsPtr;
        std::shared_ptr<const std::vector<uint32_t>> displayColorSrc;
        std::array<float, 12> prevTransform = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
    };

    VkInstance instance_ = VK_NULL_HANDLE;
    VkPhysicalDevice physical_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    uint32_t queueFamily_ = UINT32_MAX;
    VkPhysicalDeviceMemoryProperties memProps_{};
    std::string deviceName_;
    std::string devicePciBusId_;

    PFN_vkCreateAccelerationStructureKHR createAS_ = nullptr;
    PFN_vkDestroyAccelerationStructureKHR destroyAS_ = nullptr;
    PFN_vkGetAccelerationStructureBuildSizesKHR getASSizes_ = nullptr;
    PFN_vkCmdBuildAccelerationStructuresKHR cmdBuildAS_ = nullptr;
    PFN_vkGetAccelerationStructureDeviceAddressKHR getASAddress_ = nullptr;
    PFN_vkCmdWriteAccelerationStructuresPropertiesKHR cmdWriteASProps_ = nullptr;
    PFN_vkCmdCopyAccelerationStructureKHR cmdCopyAS_ = nullptr;
    PFN_vkGetMemoryFdKHR getMemoryFd_ = nullptr;
    bool extMemFdSupported_ = false;
    uint64_t renderTargetGen_ = 0;
    uint64_t outColorAllocSize_ = 0;
    uint64_t outDepthAllocSize_ = 0;
    uint64_t outNormalDepthAllocSize_ = 0;
    uint64_t outAlbedoAllocSize_ = 0;
    uint64_t outIdsAllocSize_ = 0;

    VkCommandPool commandPool_ = VK_NULL_HANDLE;
    VkCommandBuffer cmd_ = VK_NULL_HANDLE;
    VkFence fence_ = VK_NULL_HANDLE;

    VkDescriptorSetLayout descriptorLayout_ = VK_NULL_HANDLE;
    VkDescriptorPool descriptorPool_ = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, 2> descriptorSets_{};
    VkPipelineLayout pipelineLayout_ = VK_NULL_HANDLE;
    VkShaderModule shader_ = VK_NULL_HANDLE;
    VkPipeline pipeline_ = VK_NULL_HANDLE;

    // Optional A-Trous Denoiser pipeline (0=pass0 parity 0, 1=odd ping->pong, 2=even pong->ping, 3=pass0 parity 1)
    VkDescriptorSetLayout denoiseLayout_ = VK_NULL_HANDLE;
    VkDescriptorPool denoisePool_ = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, 4> denoiseSets_{};
    VkPipelineLayout denoisePipelineLayout_ = VK_NULL_HANDLE;
    VkShaderModule denoiseShader_ = VK_NULL_HANDLE;
    VkPipeline denoisePipeline_ = VK_NULL_HANDLE;

    // Optional Post-Tonemap FXAA 3.11 Edge Anti-Aliasing pipeline (0=accum, 1=ping, 2=pong, 3=postOut)
    VkDescriptorSetLayout aaLayout_ = VK_NULL_HANDLE;
    VkDescriptorPool aaPool_ = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, 4> aaSets_{};
    VkPipelineLayout aaPipelineLayout_ = VK_NULL_HANDLE;
    VkShaderModule aaShader_ = VK_NULL_HANDLE;
    VkPipeline aaPipeline_ = VK_NULL_HANDLE;

    // Optional Spatiotemporal ReSTIR-GI Spatial Reuse pipeline (Pass 1.5, double-buffered parity)
    VkDescriptorSetLayout giSpatialLayout_ = VK_NULL_HANDLE;
    VkDescriptorPool giSpatialPool_ = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, 2> giSpatialSets_{};
    VkPipelineLayout giSpatialPipelineLayout_ = VK_NULL_HANDLE;
    VkShaderModule giSpatialShader_ = VK_NULL_HANDLE;
    VkPipeline giSpatialPipeline_ = VK_NULL_HANDLE;

    // World-Space Spatiotemporal Radiance Hash-Grid Cache Resolve pipeline (Pass 1.2)
    VkDescriptorSetLayout rcResolveLayout_ = VK_NULL_HANDLE;
    VkDescriptorPool rcResolvePool_ = VK_NULL_HANDLE;
    VkDescriptorSet rcResolveSet_ = VK_NULL_HANDLE;
    VkPipelineLayout rcResolvePipelineLayout_ = VK_NULL_HANDLE;
    VkShaderModule rcResolveShader_ = VK_NULL_HANDLE;
    VkPipeline rcResolvePipeline_ = VK_NULL_HANDLE;

    // Unified Post-Processing Stack pipeline (Pass 2.5: Histogram Auto-Exposure, HDR Bloom, Motion Blur)
    VkDescriptorSetLayout postLayout_ = VK_NULL_HANDLE;
    VkDescriptorPool postPool_ = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, 3> postSets_{};
    VkPipelineLayout postPipelineLayout_ = VK_NULL_HANDLE;
    VkShaderModule postShader_ = VK_NULL_HANDLE;
    VkPipeline postPipeline_ = VK_NULL_HANDLE;

    // Motion-Vector Temporal Upscaling (TAAU / FSR2-style) pipeline (Pass 3: 4 src x 2 parity)
    VkDescriptorSetLayout taauLayout_ = VK_NULL_HANDLE;
    VkDescriptorPool taauPool_ = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, 8> taauSets_{};
    VkPipelineLayout taauPipelineLayout_ = VK_NULL_HANDLE;
    VkShaderModule taauShader_ = VK_NULL_HANDLE;
    VkPipeline taauPipeline_ = VK_NULL_HANDLE;

    // Pass 1.6: Specular ReSTIR Glossy Reflection Reuse pipeline (double-buffered parity)
    VkDescriptorSetLayout specResLayout_ = VK_NULL_HANDLE;
    VkDescriptorPool specResPool_ = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, 2> specResSets_{};
    VkPipelineLayout specResPipelineLayout_ = VK_NULL_HANDLE;
    VkShaderModule specResShader_ = VK_NULL_HANDLE;
    VkPipeline specResPipeline_ = VK_NULL_HANDLE;

    // Pass 2b: Vulkan GPU Real-Time Neural Denoiser (RDNA3/4 WMMA Cooperative Matrix + RDNA2 ALU)
    bool coopMatrixSupported_ = false;
    VkDescriptorSetLayout neuralLayout_ = VK_NULL_HANDLE;
    VkDescriptorPool neuralPool_ = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, 2> neuralSets_{};
    VkPipelineLayout neuralPipelineLayout_ = VK_NULL_HANDLE;
    VkShaderModule neuralWmmaShader_ = VK_NULL_HANDLE;
    VkPipeline neuralWmmaPipeline_ = VK_NULL_HANDLE;
    VkShaderModule neuralAluShader_ = VK_NULL_HANDLE;
    VkPipeline neuralAluPipeline_ = VK_NULL_HANDLE;
    Buffer neuralWeightsBuf_;

    // Wavefront Path Tracing (6 lean compute stages with 16-bucket Material/Direction sorting = AMD SER!)
    bool wavefrontReady_ = false;
    VkDescriptorSetLayout wfRaygenLayout_ = VK_NULL_HANDLE;
    VkDescriptorPool wfRaygenPool_ = VK_NULL_HANDLE;
    VkDescriptorSet wfRaygenSet_ = VK_NULL_HANDLE;
    VkPipelineLayout wfRaygenPipelineLayout_ = VK_NULL_HANDLE;
    VkShaderModule wfRaygenShader_ = VK_NULL_HANDLE;
    VkPipeline wfRaygenPipeline_ = VK_NULL_HANDLE;

    VkDescriptorSetLayout wfIntersectLayout_ = VK_NULL_HANDLE;
    VkDescriptorPool wfIntersectPool_ = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, 2> wfIntersectSets_{};
    VkPipelineLayout wfIntersectPipelineLayout_ = VK_NULL_HANDLE;
    VkShaderModule wfIntersectShader_ = VK_NULL_HANDLE;
    VkPipeline wfIntersectPipeline_ = VK_NULL_HANDLE;

    VkDescriptorSetLayout wfSortLayout_ = VK_NULL_HANDLE;
    VkDescriptorPool wfSortPool_ = VK_NULL_HANDLE;
    VkDescriptorSet wfSortSet_ = VK_NULL_HANDLE;
    VkPipelineLayout wfSortPipelineLayout_ = VK_NULL_HANDLE;
    VkShaderModule wfSortShader_ = VK_NULL_HANDLE;
    VkPipeline wfSortPipeline_ = VK_NULL_HANDLE;

    VkDescriptorSetLayout wfShadeLayout_ = VK_NULL_HANDLE;
    VkDescriptorPool wfShadePool_ = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, 2> wfShadeSets_{};
    VkPipelineLayout wfShadePipelineLayout_ = VK_NULL_HANDLE;
    VkShaderModule wfShadeShader_ = VK_NULL_HANDLE;
    VkPipeline wfShadePipeline_ = VK_NULL_HANDLE;

    VkDescriptorSetLayout wfShadowLayout_ = VK_NULL_HANDLE;
    VkDescriptorPool wfShadowPool_ = VK_NULL_HANDLE;
    VkDescriptorSet wfShadowSet_ = VK_NULL_HANDLE;
    VkPipelineLayout wfShadowPipelineLayout_ = VK_NULL_HANDLE;
    VkShaderModule wfShadowShader_ = VK_NULL_HANDLE;
    VkPipeline wfShadowPipeline_ = VK_NULL_HANDLE;

    VkDescriptorSetLayout wfResolveLayout_ = VK_NULL_HANDLE;
    VkDescriptorPool wfResolvePool_ = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, 2> wfResolveSets_{};
    VkPipelineLayout wfResolvePipelineLayout_ = VK_NULL_HANDLE;
    VkShaderModule wfResolveShader_ = VK_NULL_HANDLE;
    VkPipeline wfResolvePipeline_ = VK_NULL_HANDLE;

    std::vector<BlasEntry> blases_;
    std::vector<CachedInstLayout> cachedInstLayout_;
    Buffer tlasInstancesBuf_;
    Buffer tlasScratchBuf_;
    AS tlas_;

    Buffer verticesBuf_;
    Buffer normalsBuf_;
    Buffer uv1Buf_;
    Buffer indicesBuf_;
    Buffer triMaterialsBuf_;
    Buffer displayColorsBuf_;
    Buffer instancesBuf_;
    Buffer udimTableBuf_;
    Buffer viewCamerasBuf_;
    uint32_t activeTileW_ = 0u;
    uint32_t activeTileH_ = 0u;
    uint32_t activeTileCols_ = 1u;
    uint32_t activeNumViews_ = 1u;
    uint32_t lastMultiNumViews_ = 0u;
    uint32_t lastMultiTileW_ = 0u;
    uint32_t lastMultiTileH_ = 0u;
    std::vector<std::array<float, 16>> prevMultiViewProjs_;
    std::vector<std::array<float, 3>> prevMultiCamPos_;
    struct GpuTexture {
        VkImage image = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        bool isHdri = false;
    };

    Buffer materialsBuf_;
    Buffer lightsBuf_;
    Buffer lightCdfBuf_;
    Buffer camUbo_;
    Buffer texMetaBuf_;
    VkSampler texSamplerRepeat_ = VK_NULL_HANDLE;
    VkSampler texSamplerHdri_ = VK_NULL_HANDLE;
    GpuTexture defaultTexture_;
    std::vector<GpuTexture> textures_;
    Buffer envCdfBuf_;

    Buffer accumBuf_;
    Buffer diffAccumBuf_;
    Buffer prevDiffAccumBuf_;
    Buffer specAccumBuf_;
    Buffer prevSpecAccumBuf_;
    Buffer emitGbufBuf_;
    Buffer gbufSpecAlbedoBuf_;
    Buffer denoisePingBuf_;
    Buffer denoisePongBuf_;
    Buffer denoiseSpecPingBuf_;
    Buffer denoiseSpecPongBuf_;
    Buffer gbufNormalDepthBuf_;
    Buffer prevGbufNormalDepthBuf_;
    Buffer gbufAlbedoBuf_;
    Buffer momentsBuf_;
    Buffer prevMomentsBuf_;
    Buffer curReservoirsBuf_;
    Buffer prevReservoirsBuf_;
    Buffer curGiReservoirsBuf_;
    Buffer spatialGiReservoirsBuf_;
    Buffer prevGiReservoirsBuf_;
    Buffer stageColorBuf_;
    Buffer stageAlbedoBuf_;
    Buffer stageNormalBuf_;
    Buffer stageHalfBuf_;
    Buffer stageDepthBuf_;
    Buffer stageIdsBuf_;
    Buffer outColorBuf_;
    Buffer outDepthBuf_;
    Buffer outIdsBuf_;
    Buffer prevIdsBuf_;
    Buffer motionVecBuf_;
    Buffer postOutBuf_;
    Buffer bloomPingBuf_;
    Buffer bloomPongBuf_;
    Buffer exposureBuf_;
    std::array<Buffer, 2> taauHistBuf_{};
    Buffer rcReadBuf_;
    Buffer rcAccumBuf_;
    Buffer rcTagsBuf_;
    Buffer curSpecResBuf_;
    Buffer spatialSpecResBuf_;
    Buffer wfCountersBuf_;
    std::array<Buffer, 2> wfRayBuf_{};
    Buffer wfHitBuf_;
    Buffer wfSortedHitBuf_;
    Buffer wfShadowBuf_;
    Buffer wfPixQBuf_;
    Buffer wfPixGbufBuf_;
    Buffer wfPixStateBuf_;

    OidnDenoiser oidn_;
    std::string denoiserMode_ = "auto";
    std::vector<float> oidnOutScratch_;
    std::vector<GpuMaterialData> lastMaterials_;
    std::vector<GpuLightData> lastLights_;
    std::vector<GpuInstanceData> curInstInfos_;
    std::array<float, 3> lastDomeTint_ = {0.85f, 0.90f, 1.0f};
    std::array<float, 12> lastDomeEnvToWorld_ = {
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f,
    };
    bool lastDomeHasExplicitOffset_ = false;
    float prevViewProj_[16]{};
    float prevCamPos_[3]{0.0f, 0.0f, 0.0f};

    uint32_t width_ = 0;
    uint32_t height_ = 0;
    uint32_t outWidth_ = 0;
    uint32_t outHeight_ = 0;
    float renderScale_ = 1.0f;
    bool blasCompactionEnabled_ = true;
    bool isIntegratedApu_ = false;
    uint32_t frameIndex_ = 0;
    uint32_t totalFrameCounter_ = 0;
    uint32_t temporalParity_ = 0;
    uint32_t lightCount_ = 0;
    int32_t textureCount_ = 0;
    int32_t envTexId_ = -1;
    bool envHasCdf_ = false;
    bool lightCdfReady_ = false;
    bool hasPrevFrame_ = false;
    bool hasPrevReservoirs_ = false;
    bool hasPrevGiReservoirs_ = false;
    bool prevFrameWasTemporal_ = false;
    bool hasMotionPrevTransforms_ = false;
    bool temporalEnabled_ = true;
    bool restirEnabled_ = true;
    bool restirGiEnabled_ = true;
    bool restirGiSpatialEnabled_ = true;
    bool fxaaEnabled_ = true;
    std::string radianceCacheMode_ = "auto";
    std::string upscalerMode_ = "taau";
    float bloomStrength_ = 0.03f;
    float bloomThreshold_ = 2.5f;
    bool bloomExplicit_ = false;
    bool autoExposureEnabled_ = false;
    float motionBlurScale_ = 0.0f;
    bool rcNeedsReset_ = true;
    bool taauHasPrev_ = false;
    uint32_t taauParity_ = 0u;
    bool exposureNeedsReset_ = true;
    bool restirSpecEnabled_ = true;
    std::string wavefrontMode_ = "0";
    CameraDistortion cameraDistortion_{};
    float cameraNearClip_ = 0.001f;
    float cameraFarClip_ = 1e5f;
    bool sceneReady_ = false;
    bool sceneHasCutout_ = false;
    bool sceneHasMeshLights_ = false;
    bool domeHasExplicitOffset_ = false;
    std::array<float, 3> domeTint_ = {0.85f, 0.90f, 1.0f};
    std::array<float, 12> domeEnvToWorld_ = {
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f,
    };
    RenderStats stats_;

    static void check(VkResult r, const char* what) {
        if (r != VK_SUCCESS) {
            std::ostringstream o;
            o << what << " failed with VkResult " << int(r);
            throw std::runtime_error(o.str());
        }
    }

    static void computeAutoUv(
        float px, float py, float pz, float nx, float ny, float nz, float& u, float& v) {
        // Tri-planar box projection fallback when USD mesh lacks explicit `st`/`uv` primvars
        const float ax = std::abs(nx), ay = std::abs(ny), az = std::abs(nz);
        if (az >= ax && az >= ay) {
            u = px * 0.5f + 0.5f;
            v = py * 0.5f + 0.5f;
        } else if (ax >= ay) {
            u = py * 0.5f + 0.5f;
            v = pz * 0.5f + 0.5f;
        } else {
            u = px * 0.5f + 0.5f;
            v = pz * 0.5f + 0.5f;
        }
    }

    static uint32_t instanceInfoFlags(const MeshInput& m) {
        uint32_t flags = 0u;
        if (m.displayColors && !m.displayColors->empty()) {
            flags |= 1u | (m.materialBound ? 0u : 2u);
        }
        const size_t nVerts = m.positions.size() / 3u;
        if (nVerts > 0 && m.uvs1.size() == nVerts * 2u) {
            flags |= 4u;
        }
        if (m.triMaterialIds && !m.triMaterialIds->empty()) {
            flags |= 8u;
        }
        return flags;
    }

    static VkGeometryInstanceFlagsKHR instanceFlagsForMesh(
        const MeshInput& m,
        const std::vector<GpuMaterialData>& mats) {
        VkGeometryInstanceFlagsKHR flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
        if (mats.empty()) return flags;
        const uint32_t maxMid = static_cast<uint32_t>(mats.size() - 1u);
        const uint32_t primaryMid = std::min<uint32_t>(m.materialId, maxMid);
        bool hasCutout = ((mats[primaryMid].opacityFlags & 1u) != 0u);
        if (!hasCutout && m.triMaterialIds) {
            for (uint32_t tm : *m.triMaterialIds) {
                const uint32_t mid = std::min<uint32_t>(tm, maxMid);
                if ((mats[mid].opacityFlags & 1u) != 0u) {
                    hasCutout = true;
                    break;
                }
            }
        }
        if (hasCutout) {
            flags |= VK_GEOMETRY_INSTANCE_FORCE_NO_OPAQUE_BIT_KHR;
        }
        return flags;
    }

    static GpuInstanceData makeInstanceInfo(
        uint32_t indexOffset,
        uint32_t vertexOffset,
        uint32_t materialId,
        size_t matCount,
        uint32_t flags,
        const float transform[12],
        const float prevTransform[12],
        int32_t primId = 0,
        int32_t instanceId = 0) {
        GpuInstanceData info{};
        info.indexOffset = indexOffset;
        info.vertexOffset = vertexOffset;
        info.materialId = std::min<uint32_t>(materialId, static_cast<uint32_t>(matCount - 1));
        info.flags = flags;
        computeNormalMatrix3x3(transform, info.normalRow0, info.normalRow1, info.normalRow2);
        info.normalRow0[3] = static_cast<float>(primId);
        info.normalRow1[3] = static_cast<float>(instanceId);
        std::memcpy(info.modelRow0, transform + 0, sizeof(float) * 4);
        std::memcpy(info.modelRow1, transform + 4, sizeof(float) * 4);
        std::memcpy(info.modelRow2, transform + 8, sizeof(float) * 4);
        const float* prevXf = prevTransform ? prevTransform : transform;
        std::memcpy(info.prevModelRow0, prevXf + 0, sizeof(float) * 4);
        std::memcpy(info.prevModelRow1, prevXf + 4, sizeof(float) * 4);
        std::memcpy(info.prevModelRow2, prevXf + 8, sizeof(float) * 4);
        return info;
    }

    static void computeNormalMatrix3x3(
        const float t[12], float r0[4], float r1[4], float r2[4]) {
        const double a = t[0], b = t[1], c = t[2];
        const double d = t[4], e = t[5], f = t[6];
        const double g = t[8], h = t[9], i = t[10];
        const double det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
        if (std::abs(det) < 1e-12) {
            r0[0] = 1; r0[1] = 0; r0[2] = 0; r0[3] = 0;
            r1[0] = 0; r1[1] = 1; r1[2] = 0; r1[3] = 0;
            r2[0] = 0; r2[1] = 0; r2[2] = 1; r2[3] = 0;
            return;
        }
        const double invDet = 1.0 / det;
        r0[0] = float((e * i - f * h) * invDet);
        r0[1] = float(-(d * i - f * g) * invDet);
        r0[2] = float((d * h - e * g) * invDet);
        r0[3] = 0.0f;

        r1[0] = float(-(b * i - c * h) * invDet);
        r1[1] = float((a * i - c * g) * invDet);
        r1[2] = float(-(a * h - b * g) * invDet);
        r1[3] = 0.0f;

        r2[0] = float((b * f - c * e) * invDet);
        r2[1] = float(-(a * f - c * d) * invDet);
        r2[2] = float((a * e - b * d) * invDet);
        r2[3] = 0.0f;
    }

    static uint32_t appendEmissiveMeshLights(
        const std::vector<MeshInput>& meshes,
        const std::vector<GpuMaterialData>& mats,
        std::vector<GpuLightData>& lts) {
        if (mats.empty() || lts.size() >= 512u) return 0u;
        const size_t maxAdd = std::min<size_t>(256u, 512u - lts.size());
        struct EmTri {
            GpuLightData light;
            double power = 0.0;
        };
        std::vector<EmTri> cands;
        const uint32_t maxMid = static_cast<uint32_t>(mats.size() - 1u);
        for (const auto& m : meshes) {
            if (m.positions.size() < 9 || m.indices.size() < 3) continue;
            const uint32_t triCount = static_cast<uint32_t>(m.indices.size() / 3u);
            const uint32_t vCount = static_cast<uint32_t>(m.positions.size() / 3u);
            const uint32_t primaryMid = std::min<uint32_t>(m.materialId, maxMid);
            bool hasSub = (m.triMaterialIds && m.triMaterialIds->size() == triCount);
            if (!hasSub && mats[primaryMid].emissiveStrength[3] <= 0.0f) continue;

            const float* x = m.transform;
            auto xformPt = [x](const float* p, float out[3]) {
                out[0] = x[0] * p[0] + x[1] * p[1] + x[2] * p[2] + x[3];
                out[1] = x[4] * p[0] + x[5] * p[1] + x[6] * p[2] + x[7];
                out[2] = x[8] * p[0] + x[9] * p[1] + x[10] * p[2] + x[11];
            };

            for (uint32_t t = 0; t < triCount; ++t) {
                const uint32_t mid = hasSub
                    ? std::min<uint32_t>((*m.triMaterialIds)[t], maxMid)
                    : primaryMid;
                const auto& mat = mats[mid];
                const float str = mat.emissiveStrength[3];
                if (str <= 1e-4f) continue;
                const float er = mat.emissiveStrength[0];
                const float eg = mat.emissiveStrength[1];
                const float eb = mat.emissiveStrength[2];
                const double lum = 0.2126 * double(er) + 0.7152 * double(eg) + 0.0722 * double(eb);
                if (lum <= 1e-4) continue;

                const uint32_t i0 = m.indices[t * 3 + 0];
                const uint32_t i1 = m.indices[t * 3 + 1];
                const uint32_t i2 = m.indices[t * 3 + 2];
                if (i0 >= vCount || i1 >= vCount || i2 >= vCount) continue;

                float p0[3], p1[3], p2[3];
                xformPt(&m.positions[i0 * 3], p0);
                xformPt(&m.positions[i1 * 3], p1);
                xformPt(&m.positions[i2 * 3], p2);

                const float e1[3] = {p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
                const float e2[3] = {p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]};
                const float cx = e1[1] * e2[2] - e1[2] * e2[1];
                const float cy = e1[2] * e2[0] - e1[0] * e2[2];
                const float cz = e1[0] * e2[1] - e1[1] * e2[0];
                const float area = 0.5f * std::sqrt(cx * cx + cy * cy + cz * cz);
                if (area <= 1e-6f) continue;

                GpuLightData gl{};
                gl.posDirType[0] = p0[0]; gl.posDirType[1] = p0[1]; gl.posDirType[2] = p0[2];
                gl.posDirType[3] = 7.0f;
                gl.colorIntensity[0] = er; gl.colorIntensity[1] = eg; gl.colorIntensity[2] = eb;
                gl.colorIntensity[3] = str;
                gl.sizeParams[0] = area;
                gl.sizeParams[1] = 0.0f;
                gl.sizeParams[2] = 0.0f;
                gl.sizeParams[3] = 1.0f;
                gl.rightVec[0] = e1[0]; gl.rightVec[1] = e1[1]; gl.rightVec[2] = e1[2]; gl.rightVec[3] = 0.0f;
                gl.upVec[0] = e2[0]; gl.upVec[1] = e2[1]; gl.upVec[2] = e2[2]; gl.upVec[3] = 0.0f;
                cands.push_back(EmTri{gl, double(area) * lum * double(str)});
                if (cands.size() >= 4096u) break;
            }
            if (cands.size() >= 4096u) break;
        }
        if (cands.empty()) return 0u;
        if (cands.size() > maxAdd) {
            std::partial_sort(
                cands.begin(), cands.begin() + static_cast<ptrdiff_t>(maxAdd), cands.end(),
                [](const EmTri& a, const EmTri& b) { return a.power > b.power; });
            cands.resize(maxAdd);
        }
        for (const auto& c : cands) {
            lts.push_back(c.light);
        }
        return static_cast<uint32_t>(cands.size());
    }

    static std::vector<float> buildLightCdfTable(
        const std::vector<GpuLightData>& lts,
        bool& readyOut) {
        const size_t n = lts.size();
        readyOut = false;
        if (n == 0) return {1.0f, 1.0f};
        std::vector<double> weights(n, 0.0);
        double totalW = 0.0;
        constexpr double kPi = 3.14159265358979323846;
        for (size_t i = 0; i < n; ++i) {
            const auto& L = lts[i];
            if (L.sizeParams[3] < 0.5f) continue;
            const int ltype = static_cast<int>(L.posDirType[3] + 0.5f);
            if (ltype == 4) continue;
            const double lum = std::max(
                0.2126 * double(L.colorIntensity[0]) +
                0.7152 * double(L.colorIntensity[1]) +
                0.0722 * double(L.colorIntensity[2]),
                1e-4);
            const double inten = std::max(double(L.colorIntensity[3]), 0.0);
            double areaFactor = 1.0;
            if (ltype == 0) {
                areaFactor = 4.0;
            } else if (ltype == 1 || ltype == 3) {
                const double r = std::max(double(L.sizeParams[0]), 0.05);
                areaFactor = std::max(kPi * r * r, 0.05);
            } else if (ltype == 2 || ltype == 6) {
                const double w = std::max(double(L.sizeParams[0]), 0.05);
                const double h = std::max(double(L.sizeParams[1]), 0.05);
                areaFactor = std::max(w * h, 0.05);
            } else if (ltype == 5) {
                const double r = std::max(double(L.sizeParams[0]), 0.02);
                const double len = std::max(double(L.sizeParams[1]), 0.05);
                areaFactor = std::max(kPi * r * len, 0.05);
            } else if (ltype == 7) {
                areaFactor = std::max(double(L.sizeParams[0]), 1e-3);
            }
            const double w = lum * inten * areaFactor;
            weights[i] = w;
            totalW += w;
        }
        std::vector<float> table(n * 2u, 0.0f);
        if (totalW <= 1e-12) {
            const float pmf = 1.0f / float(n);
            for (size_t i = 0; i < n; ++i) {
                table[i * 2 + 0] = float(i + 1) / float(n);
                table[i * 2 + 1] = pmf;
            }
            table[(n - 1) * 2 + 0] = 1.0f;
            readyOut = true;
            return table;
        }
        double accum = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double pmf = weights[i] / totalW;
            accum += pmf;
            table[i * 2 + 0] = static_cast<float>(accum);
            table[i * 2 + 1] = static_cast<float>(pmf);
        }
        table[(n - 1) * 2 + 0] = 1.0f;
        readyOut = true;
        return table;
    }

    // Zero-BLAS-rebuild fast path when dynamic objects move or materials/lights update
    void updateTransformsMaterialsLightsFast(
        const std::vector<MeshInput>& meshes,
        const std::vector<GpuMaterialData>& mats,
        const std::vector<GpuLightData>& ltsIn) {
        std::vector<GpuLightData> lts = ltsIn;
        const uint32_t emissiveMeshLightCount = appendEmissiveMeshLights(meshes, mats, lts);
        sceneHasMeshLights_ = (emissiveMeshLightCount > 0u);
        lightCount_ = static_cast<uint32_t>(lts.size());
        if (lts.empty()) {
            GpuLightData dummy{};
            dummy.sizeParams[3] = 0.0f;
            lts.push_back(dummy);
        }
        const uint32_t count = static_cast<uint32_t>(meshes.size());
        std::vector<GpuInstanceData> instInfos;
        std::vector<VkAccelerationStructureInstanceKHR> vkInstances;
        instInfos.reserve(count);
        vkInstances.reserve(count);

        const uint32_t maxMid = static_cast<uint32_t>(mats.size() - 1u);
        auto* triMatDst = static_cast<uint32_t*>(triMaterialsBuf_.mapped);
        const size_t totalTriSlots = triMaterialsBuf_.size / sizeof(uint32_t);
        auto* dcDst = static_cast<float*>(displayColorsBuf_.mapped);
        const size_t totalVertSlots = displayColorsBuf_.size / (4u * sizeof(float));

        size_t lastWrittenTriBase = SIZE_MAX;
        uint32_t lastWrittenVertOffset = UINT32_MAX;
        bool triMatDirty = false;
        bool dcDirty = false;
        bool anyTransformChanged = false;
        bool anyInstMetaChanged = false;
        const bool haveCurInstInfos = (curInstInfos_.size() == size_t(count));
        for (uint32_t i = 0; i < count; ++i) {
            const auto& m = meshes[i];
            auto& lay = cachedInstLayout_[i];
            const uint32_t instFlags = instanceInfoFlags(m);
            const VkGeometryInstanceFlagsKHR newVkFlags = instanceFlagsForMesh(m, mats);
            if (!anyTransformChanged) {
                for (int k = 0; k < 12; ++k) {
                    if (std::abs(m.transform[k] - lay.prevTransform[k]) > 1e-6f) {
                        anyTransformChanged = true;
                        break;
                    }
                }
            }
            if (!anyInstMetaChanged) {
                if (m.materialId != lay.lastMaterialId || newVkFlags != lay.vkFlags) {
                    anyInstMetaChanged = true;
                } else if (haveCurInstInfos) {
                    const auto& ci = curInstInfos_[i];
                    if (ci.flags != instFlags ||
                        ci.normalRow0[3] != float(m.primId) ||
                        ci.normalRow1[3] != float(m.instanceId)) {
                        anyInstMetaChanged = true;
                    }
                } else {
                    anyInstMetaChanged = true;
                }
            }
            instInfos.push_back(makeInstanceInfo(
                lay.indexOffset, lay.vertexOffset, m.materialId, mats.size(), instFlags,
                m.transform, lay.prevTransform.data(), m.primId, m.instanceId));

            // Keep per-triangle material SSBO synchronized ONLY for instances with per-triangle GeomSubsets
            // (instances without GeomSubsets read inst.materialId directly, allowing shared BLASes with distinct materials)
            const bool curHasTriMats = (m.triMaterialIds && m.triMaterialIds->size() == lay.triCount);
            const bool triMatPtrChanged = (m.triMaterialIds != lay.lastTriMatPtr);
            const bool subsetChanged = curHasTriMats && (triMatPtrChanged || !lay.hasTriMaterials);
            const size_t triBase = lay.indexOffset / 3u;
            if (subsetChanged && triMatDst && triBase != lastWrittenTriBase && triBase + lay.triCount <= totalTriSlots) {
                lastWrittenTriBase = triBase;
                triMatDirty = true;
                for (uint32_t t = 0; t < lay.triCount; ++t) {
                    triMatDst[triBase + t] = std::min<uint32_t>((*m.triMaterialIds)[t], maxMid);
                }
            }
            lay.lastMaterialId = m.materialId;
            lay.hasTriMaterials = curHasTriMats;
            lay.lastTriMatPtr = m.triMaterialIds;

            // Keep per-vertex displayColor SSBO synchronized ONLY when displayColors actually changes
            const bool dcPtrChanged = (m.displayColors != lay.lastDisplayColorsPtr);
            if (dcPtrChanged && dcDst && lay.vertexOffset != lastWrittenVertOffset &&
                size_t(lay.vertexOffset) + lay.vertCount <= totalVertSlots) {
                lastWrittenVertOffset = lay.vertexOffset;
                const bool hasDc = (m.displayColors && !m.displayColors->empty() &&
                                    lay.displayColorSrc && lay.displayColorSrc->size() == lay.vertCount);
                if (hasDc) {
                    dcDirty = true;
                    const auto& dcs = *m.displayColors;
                    const size_t inVerts = dcs.size() / 3u;
                    for (uint32_t v = 0; v < lay.vertCount; ++v) {
                        const uint32_t sv = (*lay.displayColorSrc)[v];
                        const size_t outIdx = (size_t(lay.vertexOffset) + v) * 4u;
                        if (sv < inVerts) {
                            dcDst[outIdx + 0] = dcs[sv * 3 + 0];
                            dcDst[outIdx + 1] = dcs[sv * 3 + 1];
                            dcDst[outIdx + 2] = dcs[sv * 3 + 2];
                            dcDst[outIdx + 3] = 1.0f;
                        } else {
                            dcDst[outIdx + 0] = 1.0f;
                            dcDst[outIdx + 1] = 1.0f;
                            dcDst[outIdx + 2] = 1.0f;
                            dcDst[outIdx + 3] = 1.0f;
                        }
                    }
                }
            }
            lay.lastDisplayColorsPtr = m.displayColors;
            lay.vkFlags = newVkFlags;

            VkAccelerationStructureInstanceKHR vkInst{};
            std::memcpy(vkInst.transform.matrix, m.transform, sizeof(float) * 12);
            vkInst.instanceCustomIndex = i & 0x00FFFFFFu;
            vkInst.mask = 0xFF;
            vkInst.instanceShaderBindingTableRecordOffset = 0;
            vkInst.flags = newVkFlags;
            vkInst.accelerationStructureReference = lay.blasAddress;
            vkInstances.push_back(vkInst);
        }

        const bool matsChanged = (mats.size() != lastMaterials_.size()) ||
            (!mats.empty() && std::memcmp(mats.data(), lastMaterials_.data(), mats.size() * sizeof(GpuMaterialData)) != 0);
        const bool lightsChanged = (lts.size() != lastLights_.size()) ||
            (!lts.empty() && std::memcmp(lts.data(), lastLights_.data(), lts.size() * sizeof(GpuLightData)) != 0) ||
            (domeTint_ != lastDomeTint_) ||
            (domeEnvToWorld_ != lastDomeEnvToWorld_) ||
            (domeHasExplicitOffset_ != lastDomeHasExplicitOffset_);

        // No-op Hydra/Fabric resync guard: if transforms, instance metadata, subset/vertex colors,
        // materials, and lights are all identical, preserve progressive accumulation & skip TLAS rebuild!
        if (!anyTransformChanged && !anyInstMetaChanged && !triMatDirty && !dcDirty && !matsChanged && !lightsChanged) {
            return;
        }

        for (uint32_t i = 0; i < count; ++i) {
            std::memcpy(cachedInstLayout_[i].prevTransform.data(), meshes[i].transform, sizeof(float) * 12);
        }

        // Update instance SSBO + changed material/color SSBOs + TLAS in place (no reallocation!)
        if (triMatDirty) flush(triMaterialsBuf_);
        if (dcDirty) flush(displayColorsBuf_);
        std::memcpy(instancesBuf_.mapped, instInfos.data(), size_t(count) * sizeof(GpuInstanceData));
        flush(instancesBuf_);
        curInstInfos_ = std::move(instInfos);
        hasMotionPrevTransforms_ = true;

        bool descriptorsNeedUpdate = false;
        const VkDeviceSize matBytes = mats.size() * sizeof(GpuMaterialData);
        if (matBytes <= materialsBuf_.size) {
            std::memcpy(materialsBuf_.mapped, mats.data(), matBytes);
            flush(materialsBuf_);
        } else {
            vkDeviceWaitIdle(device_);
            freeBuffer(materialsBuf_);
            materialsBuf_ = makeUploadSsbo(mats.data(), matBytes);
            descriptorsNeedUpdate = true;
        }

        if (matsChanged || lightsChanged) {
            hasPrevFrame_ = false;
            hasPrevReservoirs_ = false;
            hasPrevGiReservoirs_ = false;
            prevFrameWasTemporal_ = false;
            lastMaterials_ = mats;
            lastLights_ = lts;
            lastDomeTint_ = domeTint_;
            lastDomeEnvToWorld_ = domeEnvToWorld_;
            lastDomeHasExplicitOffset_ = domeHasExplicitOffset_;
        }

        const VkDeviceSize ltBytes = lts.size() * sizeof(GpuLightData);
        if (ltBytes <= lightsBuf_.size) {
            std::memcpy(lightsBuf_.mapped, lts.data(), ltBytes);
            flush(lightsBuf_);
        } else {
            vkDeviceWaitIdle(device_);
            freeBuffer(lightsBuf_);
            lightsBuf_ = makeUploadSsbo(lts.data(), ltBytes);
            descriptorsNeedUpdate = true;
        }

        std::vector<float> lightCdf = buildLightCdfTable(lts, lightCdfReady_);
        const VkDeviceSize cdfBytes = lightCdf.size() * sizeof(float);
        if (cdfBytes <= lightCdfBuf_.size && lightCdfBuf_.mapped) {
            std::memcpy(lightCdfBuf_.mapped, lightCdf.data(), cdfBytes);
            flush(lightCdfBuf_);
        } else {
            vkDeviceWaitIdle(device_);
            freeBuffer(lightCdfBuf_);
            lightCdfBuf_ = makeUploadSsbo(lightCdf.data(), cdfBytes);
            descriptorsNeedUpdate = true;
        }

        // Rebuild TLAS in-place only when transforms/flags actually changed (zero allocations!)
        if (anyTransformChanged || anyInstMetaChanged) {
            rebuildTlasInPlace(vkInstances);
            stats_.tlasOnlyUpdates += 1;
        }

        if (descriptorsNeedUpdate && width_ > 0 && height_ > 0) {
            updateDescriptors();
        }
        frameIndex_ = 0;
        stats_.accumulatedSamples = 0;
    }

    // Zero-allocation in-place TLAS rebuild reusing preallocated tlasInstancesBuf_, tlas_.handle, and tlasScratchBuf_.
    void rebuildTlasInPlace(const std::vector<VkAccelerationStructureInstanceKHR>& vkInstances) {
        const uint32_t count = static_cast<uint32_t>(vkInstances.size());
        const VkDeviceSize neededBytes = VkDeviceSize(count) * sizeof(VkAccelerationStructureInstanceKHR);
        if (tlas_.handle == VK_NULL_HANDLE || !tlasInstancesBuf_.mapped || neededBytes > tlasInstancesBuf_.size ||
            tlasScratchBuf_.buffer == VK_NULL_HANDLE) {
            buildTlas(vkInstances);
            if (width_ > 0 && height_ > 0) {
                updateDescriptors();
            }
            return;
        }
        std::memcpy(tlasInstancesBuf_.mapped, vkInstances.data(), static_cast<size_t>(neededBytes));
        flush(tlasInstancesBuf_);

        VkAccelerationStructureGeometryInstancesDataKHR id{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR};
        id.data.deviceAddress = addressOf(tlasInstancesBuf_.buffer);

        VkAccelerationStructureGeometryKHR tg{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
        tg.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
        tg.geometry.instances = id;

        VkAccelerationStructureBuildGeometryInfoKHR tb{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
        tb.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
        tb.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
        tb.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
        tb.dstAccelerationStructure = tlas_.handle;
        tb.geometryCount = 1;
        tb.pGeometries = &tg;
        tb.scratchData.deviceAddress = addressOf(tlasScratchBuf_.buffer);

        VkAccelerationStructureBuildRangeInfoKHR tr{};
        tr.primitiveCount = count;
        const VkAccelerationStructureBuildRangeInfoKHR* trs[] = {&tr};

        beginCmd();
        cmdBuildAS_(cmd_, 1, &tb, trs);
        submitCmd();
    }

    uint32_t memoryType(
        uint32_t bits,
        VkMemoryPropertyFlags required,
        VkMemoryPropertyFlags preferred,
        VkMemoryPropertyFlags bonus = 0) const {
        int score = -1;
        uint32_t best = UINT32_MAX;
        for (uint32_t i = 0; i < memProps_.memoryTypeCount; ++i) {
            if (!(bits & (1u << i))) continue;
            auto f = memProps_.memoryTypes[i].propertyFlags;
            if ((f & required) != required) continue;
            int s = __builtin_popcount(f & preferred) + 4 * __builtin_popcount(f & bonus);
            if (s > score) { score = s; best = i; }
        }
        if (best == UINT32_MAX) throw std::runtime_error("no suitable Vulkan memory type");
        return best;
    }

    Buffer makeBuffer(
        VkDeviceSize size,
        VkBufferUsageFlags usage,
        VkMemoryPropertyFlags required,
        VkMemoryPropertyFlags preferred,
        bool map,
        bool devAddr,
        VkMemoryPropertyFlags bonus = 0) {
        Buffer b{};
        b.size = std::max<VkDeviceSize>(size, 16);
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.size = b.size;
        bi.usage = usage;
        bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        check(vkCreateBuffer(device_, &bi, nullptr, &b.buffer), "vkCreateBuffer");
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device_, b.buffer, &req);
        uint32_t mt = memoryType(req.memoryTypeBits, required, preferred, bonus);
        b.properties = memProps_.memoryTypes[mt].propertyFlags;
        VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
        flags.flags = devAddr ? VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT : 0;
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.pNext = devAddr ? &flags : nullptr;
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = mt;
        VkResult allocRes = vkAllocateMemory(device_, &ai, nullptr, &b.memory);
        if (allocRes == VK_ERROR_OUT_OF_DEVICE_MEMORY && bonus != 0) {
            uint32_t fallbackMt = memoryType(req.memoryTypeBits, required, preferred, 0);
            if (fallbackMt != mt) {
                mt = fallbackMt;
                b.properties = memProps_.memoryTypes[mt].propertyFlags;
                ai.memoryTypeIndex = mt;
                allocRes = vkAllocateMemory(device_, &ai, nullptr, &b.memory);
            }
        }
        if (allocRes != VK_SUCCESS) {
            vkDestroyBuffer(device_, b.buffer, nullptr);
            b.buffer = VK_NULL_HANDLE;
            check(allocRes, "vkAllocateMemory");
        }
        check(vkBindBufferMemory(device_, b.buffer, b.memory, 0), "vkBindBufferMemory");
        if (map) {
            check(vkMapMemory(device_, b.memory, 0, VK_WHOLE_SIZE, 0, &b.mapped), "vkMapMemory");
        }
        return b;
    }

    Buffer makeUploadSsbo(const void* data, VkDeviceSize bytes) {
        // Prefer ReBAR DEVICE_LOCAL|HOST_VISIBLE VRAM on RDNA2/3/4 so GPU ray/texture/material
        // fetches hit 256+ GB/s VRAM instead of crossing PCIe to system RAM!
        Buffer b = makeBuffer(
            bytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
            true,
            false,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (data && bytes > 0) {
            std::memcpy(b.mapped, data, bytes);
            flush(b);
        }
        return b;
    }

    void freeBuffer(Buffer& b) {
        if (!device_) return;
        if (b.mapped) vkUnmapMemory(device_, b.memory);
        if (b.buffer) vkDestroyBuffer(device_, b.buffer, nullptr);
        if (b.memory) vkFreeMemory(device_, b.memory, nullptr);
        b = {};
    }

    void flush(const Buffer& b) const {
        if (b.properties & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) return;
        VkMappedMemoryRange r{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
        r.memory = b.memory;
        r.size = VK_WHOLE_SIZE;
        check(vkFlushMappedMemoryRanges(device_, 1, &r), "vkFlushMappedMemoryRanges");
    }

    void invalidate(const Buffer& b) const {
        if (b.properties & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) return;
        VkMappedMemoryRange r{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
        r.memory = b.memory;
        r.size = VK_WHOLE_SIZE;
        check(vkInvalidateMappedMemoryRanges(device_, 1, &r), "vkInvalidateMappedMemoryRanges");
    }

    VkDeviceAddress addressOf(VkBuffer b) const {
        VkBufferDeviceAddressInfo i{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
        i.buffer = b;
        return vkGetBufferDeviceAddress(device_, &i);
    }

    template <class T>
    T loadProc(const char* name) const {
        auto p = reinterpret_cast<T>(vkGetDeviceProcAddr(device_, name));
        if (!p) throw std::runtime_error(std::string("missing Vulkan proc: ") + name);
        return p;
    }

    void beginCmd() {
        check(vkResetCommandBuffer(cmd_, 0), "vkResetCommandBuffer");
        VkCommandBufferBeginInfo b{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        check(vkBeginCommandBuffer(cmd_, &b), "vkBeginCommandBuffer");
    }

    void submitCmd() {
        check(vkEndCommandBuffer(cmd_), "vkEndCommandBuffer");
        check(vkResetFences(device_, 1, &fence_), "vkResetFences");
        VkSubmitInfo s{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        s.commandBufferCount = 1;
        s.pCommandBuffers = &cmd_;
        check(vkQueueSubmit(queue_, 1, &s, fence_), "vkQueueSubmit");
        check(vkWaitForFences(device_, 1, &fence_, VK_TRUE, UINT64_MAX), "vkWaitForFences");
    }

    void destroyAS(AS& a) {
        if (a.handle && destroyAS_) destroyAS_(device_, a.handle, nullptr);
        a.handle = VK_NULL_HANDLE;
        freeBuffer(a.storage);
        a.address = 0;
    }

    static std::vector<uint32_t> readSpv(const std::string& path) {
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        if (!in) throw std::runtime_error("cannot open SPIR-V: " + path);
        auto n = in.tellg();
        if (n <= 0 || n % 4 != 0) throw std::runtime_error("invalid SPIR-V size: " + path);
        in.seekg(0);
        std::vector<uint32_t> words(size_t(n) / 4);
        if (!in.read(reinterpret_cast<char*>(words.data()), n) || words[0] != 0x07230203u) {
            throw std::runtime_error("invalid SPIR-V header: " + path);
        }
        return words;
    }

    BlasEntry buildBlas(
        const float* verts3,
        uint32_t vCount,
        const uint32_t* inds,
        uint32_t iCount,
        bool allowUpdate = false) {
        BlasEntry entry{};
        entry.vertCount = vCount;
        entry.indexCount = iCount;
        entry.allowUpdate = allowUpdate;
        const auto usage =
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
            VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        entry.verts = makeBuffer(
            VkDeviceSize(vCount) * 3 * sizeof(float), usage,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
            true, true);
        entry.inds = makeBuffer(
            VkDeviceSize(iCount) * sizeof(uint32_t), usage,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
            true, true);
        std::memcpy(entry.verts.mapped, verts3, VkDeviceSize(vCount) * 3 * sizeof(float));
        std::memcpy(entry.inds.mapped, inds, VkDeviceSize(iCount) * sizeof(uint32_t));
        flush(entry.verts);
        flush(entry.inds);

        VkAccelerationStructureGeometryTrianglesDataKHR tri{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR};
        tri.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
        tri.vertexData.deviceAddress = addressOf(entry.verts.buffer);
        tri.vertexStride = 12;
        tri.maxVertex = vCount - 1;
        tri.indexType = VK_INDEX_TYPE_UINT32;
        tri.indexData.deviceAddress = addressOf(entry.inds.buffer);

        VkAccelerationStructureGeometryKHR geom{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
        geom.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
        geom.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
        geom.geometry.triangles = tri;

        uint32_t primCount = iCount / 3;
        const bool tryCompact = !allowUpdate && blasCompactionEnabled_ &&
            cmdWriteASProps_ != nullptr && cmdCopyAS_ != nullptr && primCount >= 64u;
        VkAccelerationStructureBuildGeometryInfoKHR build{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
        build.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
        build.flags = allowUpdate
            ? (VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR |
               VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR)
            : (VkBuildAccelerationStructureFlagsKHR(VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR) |
               (tryCompact
                    ? VkBuildAccelerationStructureFlagsKHR(VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR)
                    : VkBuildAccelerationStructureFlagsKHR(0)));
        build.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
        build.geometryCount = 1;
        build.pGeometries = &geom;

        VkAccelerationStructureBuildSizesInfoKHR sz{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
        getASSizes_(device_, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &build, &primCount, &sz);
        entry.updateScratchSize = sz.updateScratchSize;
        stats_.blasUncompactedBytes += sz.accelerationStructureSize;

        entry.as.storage = makeBuffer(
            sz.accelerationStructureSize,
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
                VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            false, true);

        VkAccelerationStructureCreateInfoKHR ac{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
        ac.buffer = entry.as.storage.buffer;
        ac.size = sz.accelerationStructureSize;
        ac.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
        check(createAS_(device_, &ac, nullptr, &entry.as.handle), "create BLAS");

        Buffer scratch = makeBuffer(
            sz.buildScratchSize,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            false, true);

        build.dstAccelerationStructure = entry.as.handle;
        build.scratchData.deviceAddress = addressOf(scratch.buffer);
        VkAccelerationStructureBuildRangeInfoKHR range{};
        range.primitiveCount = primCount;
        const VkAccelerationStructureBuildRangeInfoKHR* ranges[] = {&range};

        VkQueryPool qpool = VK_NULL_HANDLE;
        if (tryCompact) {
            VkQueryPoolCreateInfo qp{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
            qp.queryType = VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR;
            qp.queryCount = 1;
            if (vkCreateQueryPool(device_, &qp, nullptr, &qpool) != VK_SUCCESS) {
                qpool = VK_NULL_HANDLE;
            }
        }

        beginCmd();
        if (qpool != VK_NULL_HANDLE) {
            vkCmdResetQueryPool(cmd_, qpool, 0, 1);
        }
        cmdBuildAS_(cmd_, 1, &build, ranges);
        if (qpool != VK_NULL_HANDLE) {
            VkMemoryBarrier qmb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            qmb.srcAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
            qmb.dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR;
            vkCmdPipelineBarrier(
                cmd_,
                VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                0, 1, &qmb, 0, nullptr, 0, nullptr);
            cmdWriteASProps_(
                cmd_, 1, &entry.as.handle,
                VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR, qpool, 0);
        }
        submitCmd();
        freeBuffer(scratch);

        VkDeviceSize finalBytes = sz.accelerationStructureSize;
        if (qpool != VK_NULL_HANDLE) {
            VkDeviceSize compactedSize = 0;
            if (vkGetQueryPoolResults(
                    device_, qpool, 0, 1, sizeof(compactedSize), &compactedSize,
                    sizeof(compactedSize), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS &&
                compactedSize > 0 && compactedSize < sz.accelerationStructureSize) {
                AS compacted{};
                compacted.storage = makeBuffer(
                    compactedSize,
                    VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
                        VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                    false, true);
                VkAccelerationStructureCreateInfoKHR cac{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
                cac.buffer = compacted.storage.buffer;
                cac.size = compactedSize;
                cac.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
                if (createAS_(device_, &cac, nullptr, &compacted.handle) == VK_SUCCESS) {
                    VkCopyAccelerationStructureInfoKHR cp{VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_INFO_KHR};
                    cp.src = entry.as.handle;
                    cp.dst = compacted.handle;
                    cp.mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR;
                    beginCmd();
                    cmdCopyAS_(cmd_, &cp);
                    submitCmd();
                    destroyAS(entry.as);
                    entry.as = std::move(compacted);
                    finalBytes = compactedSize;
                } else {
                    destroyAS(compacted);
                }
            }
            vkDestroyQueryPool(device_, qpool, nullptr);
        }
        stats_.blasCompactedBytes += finalBytes;

        VkAccelerationStructureDeviceAddressInfoKHR bai{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
        bai.accelerationStructure = entry.as.handle;
        entry.as.address = getASAddress_(device_, &bai);
        if (!entry.as.address) throw std::runtime_error("zero BLAS device address");
        return entry;
    }

    void refitOrRebuildBlas(BlasEntry& entry) {
        VkAccelerationStructureGeometryTrianglesDataKHR tri{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR};
        tri.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
        tri.vertexData.deviceAddress = addressOf(entry.verts.buffer);
        tri.vertexStride = 12;
        tri.maxVertex = entry.vertCount - 1;
        tri.indexType = VK_INDEX_TYPE_UINT32;
        tri.indexData.deviceAddress = addressOf(entry.inds.buffer);

        VkAccelerationStructureGeometryKHR geom{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
        geom.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
        geom.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
        geom.geometry.triangles = tri;

        uint32_t primCount = entry.indexCount / 3u;
        VkAccelerationStructureBuildGeometryInfoKHR build{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
        build.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
        build.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR |
            VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
        build.geometryCount = 1;
        build.pGeometries = &geom;

        VkAccelerationStructureBuildSizesInfoKHR sz{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
        getASSizes_(device_, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &build, &primCount, &sz);

        if (entry.allowUpdate && entry.as.handle != VK_NULL_HANDLE) {
            build.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR;
            build.srcAccelerationStructure = entry.as.handle;
            build.dstAccelerationStructure = entry.as.handle;
            const VkDeviceSize scratchBytes = std::max<VkDeviceSize>(sz.updateScratchSize, 256u);
            Buffer scratch = makeBuffer(
                scratchBytes,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                false, true);
            build.scratchData.deviceAddress = addressOf(scratch.buffer);
            VkAccelerationStructureBuildRangeInfoKHR range{};
            range.primitiveCount = primCount;
            const VkAccelerationStructureBuildRangeInfoKHR* ranges[] = {&range};
            beginCmd();
            cmdBuildAS_(cmd_, 1, &build, ranges);
            submitCmd();
            freeBuffer(scratch);
        } else {
            // Promote static BLAS to updatable BLAS on first deformation, then future calls take MODE_UPDATE_KHR!
            vkDeviceWaitIdle(device_);
            destroyAS(entry.as);
            entry.allowUpdate = true;
            entry.as.storage = makeBuffer(
                sz.accelerationStructureSize,
                VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
                    VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                false, true);
            VkAccelerationStructureCreateInfoKHR ac{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
            ac.buffer = entry.as.storage.buffer;
            ac.size = sz.accelerationStructureSize;
            ac.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
            check(createAS_(device_, &ac, nullptr, &entry.as.handle), "create updatable BLAS");
            Buffer scratch = makeBuffer(
                std::max<VkDeviceSize>(sz.buildScratchSize, 256u),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                false, true);
            build.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
            build.dstAccelerationStructure = entry.as.handle;
            build.scratchData.deviceAddress = addressOf(scratch.buffer);
            VkAccelerationStructureBuildRangeInfoKHR range{};
            range.primitiveCount = primCount;
            const VkAccelerationStructureBuildRangeInfoKHR* ranges[] = {&range};
            beginCmd();
            cmdBuildAS_(cmd_, 1, &build, ranges);
            submitCmd();
            freeBuffer(scratch);
            VkAccelerationStructureDeviceAddressInfoKHR bai{
                VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
            bai.accelerationStructure = entry.as.handle;
            entry.as.address = getASAddress_(device_, &bai);
        }
    }

    void buildTlas(const std::vector<VkAccelerationStructureInstanceKHR>& vkInstances) {
        if (tlas_.handle != VK_NULL_HANDLE) {
            vkDeviceWaitIdle(device_);
            destroyAS_(device_, tlas_.handle, nullptr);
            tlas_.handle = VK_NULL_HANDLE;
            freeBuffer(tlas_.storage);
            freeBuffer(tlasInstancesBuf_);
            freeBuffer(tlasScratchBuf_);
        }
        const uint32_t count = static_cast<uint32_t>(vkInstances.size());
        tlasInstancesBuf_ = makeBuffer(
            VkDeviceSize(count) * sizeof(VkAccelerationStructureInstanceKHR),
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
                VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            true, true);
        std::memcpy(tlasInstancesBuf_.mapped, vkInstances.data(), tlasInstancesBuf_.size);
        flush(tlasInstancesBuf_);

        VkAccelerationStructureGeometryInstancesDataKHR id{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR};
        id.data.deviceAddress = addressOf(tlasInstancesBuf_.buffer);

        VkAccelerationStructureGeometryKHR tg{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
        tg.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
        tg.geometry.instances = id;

        VkAccelerationStructureBuildGeometryInfoKHR tb{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
        tb.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
        tb.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
        tb.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
        tb.geometryCount = 1;
        tb.pGeometries = &tg;

        VkAccelerationStructureBuildSizesInfoKHR ts{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
        getASSizes_(device_, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &tb, &count, &ts);

        tlas_.storage = makeBuffer(
            ts.accelerationStructureSize,
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
                VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            false, true);

        VkAccelerationStructureCreateInfoKHR tc{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
        tc.buffer = tlas_.storage.buffer;
        tc.size = ts.accelerationStructureSize;
        tc.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
        check(createAS_(device_, &tc, nullptr, &tlas_.handle), "create TLAS");

        tlasScratchBuf_ = makeBuffer(
            ts.buildScratchSize,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            false, true);

        tb.dstAccelerationStructure = tlas_.handle;
        tb.scratchData.deviceAddress = addressOf(tlasScratchBuf_.buffer);
        VkAccelerationStructureBuildRangeInfoKHR tr{};
        tr.primitiveCount = count;
        const VkAccelerationStructureBuildRangeInfoKHR* trs[] = {&tr};

        beginCmd();
        cmdBuildAS_(cmd_, 1, &tb, trs);
        submitCmd();
    }

    void ensureStagingBuf(Buffer& buf, VkDeviceSize bytes) {
        if (buf.buffer != VK_NULL_HANDLE && buf.size >= bytes) return;
        freeBuffer(buf);
        buf = makeBuffer(
            bytes,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
            true, false);
    }

    Buffer makeExportableDevSsbo(VkDeviceSize bytes, uint64_t& allocSizeOut) {
        allocSizeOut = 0;
        if (!extMemFdSupported_) {
            return makeBuffer(
                bytes,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                false, false);
        }
        Buffer b{};
        b.size = bytes;
        VkExternalMemoryBufferCreateInfo emci{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
        emci.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;

        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.pNext = &emci;
        bci.size = bytes;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        check(vkCreateBuffer(device_, &bci, nullptr, &b.buffer), "vkCreateBuffer(export)");

        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(device_, b.buffer, &mr);

        VkExportMemoryAllocateInfo emai{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO};
        emai.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
        VkMemoryDedicatedAllocateInfo mdai{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
        mdai.pNext = &emai;
        mdai.buffer = b.buffer;

        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.pNext = &mdai;
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = memoryType(
            mr.memoryTypeBits,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        b.properties = memProps_.memoryTypes[mai.memoryTypeIndex].propertyFlags;
        check(vkAllocateMemory(device_, &mai, nullptr, &b.memory), "vkAllocateMemory(export)");
        check(vkBindBufferMemory(device_, b.buffer, b.memory, 0), "vkBindBufferMemory(export)");
        allocSizeOut = mr.size;
        return b;
    }

    bool exportBufferFd(
        const Buffer& b,
        uint64_t allocSize,
        int& outFd,
        uint64_t& outAllocSize,
        uint64_t& outDataSize) const {
        outFd = -1;
        outAllocSize = 0;
        outDataSize = 0;
        if (!extMemFdSupported_ || !getMemoryFd_ || !b.memory || allocSize == 0) return false;
        VkMemoryGetFdInfoKHR gi{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR};
        gi.memory = b.memory;
        gi.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
        if (getMemoryFd_(device_, &gi, &outFd) != VK_SUCCESS || outFd < 0) return false;
        outAllocSize = allocSize;
        outDataSize = b.size;
        return true;
    }

    void ensureRenderTargets(uint32_t w, uint32_t h, uint32_t outW = 0, uint32_t outH = 0) {
        if (outW == 0) outW = w;
        if (outH == 0) outH = h;
        if (w == width_ && h == height_ && outW == outWidth_ && outH == outHeight_ && accumBuf_.buffer) return;
        vkDeviceWaitIdle(device_);
        freeBuffer(accumBuf_);
        freeBuffer(diffAccumBuf_);
        freeBuffer(prevDiffAccumBuf_);
        freeBuffer(specAccumBuf_);
        freeBuffer(prevSpecAccumBuf_);
        freeBuffer(emitGbufBuf_);
        freeBuffer(gbufSpecAlbedoBuf_);
        freeBuffer(denoisePingBuf_);
        freeBuffer(denoisePongBuf_);
        freeBuffer(denoiseSpecPingBuf_);
        freeBuffer(denoiseSpecPongBuf_);
        freeBuffer(gbufNormalDepthBuf_);
        freeBuffer(prevGbufNormalDepthBuf_);
        freeBuffer(gbufAlbedoBuf_);
        freeBuffer(momentsBuf_);
        freeBuffer(prevMomentsBuf_);
        freeBuffer(curReservoirsBuf_);
        freeBuffer(prevReservoirsBuf_);
        freeBuffer(curGiReservoirsBuf_);
        freeBuffer(spatialGiReservoirsBuf_);
        freeBuffer(prevGiReservoirsBuf_);
        freeBuffer(stageColorBuf_);
        freeBuffer(stageAlbedoBuf_);
        freeBuffer(stageNormalBuf_);
        freeBuffer(stageHalfBuf_);
        freeBuffer(stageDepthBuf_);
        freeBuffer(stageIdsBuf_);
        freeBuffer(outColorBuf_);
        freeBuffer(outDepthBuf_);
        freeBuffer(outIdsBuf_);
        freeBuffer(prevIdsBuf_);
        freeBuffer(motionVecBuf_);
        freeBuffer(postOutBuf_);
        freeBuffer(bloomPingBuf_);
        freeBuffer(bloomPongBuf_);
        freeBuffer(taauHistBuf_[0]);
        freeBuffer(taauHistBuf_[1]);
        freeBuffer(curSpecResBuf_);
        freeBuffer(spatialSpecResBuf_);
        freeBuffer(wfCountersBuf_);
        freeBuffer(wfRayBuf_[0]);
        freeBuffer(wfRayBuf_[1]);
        freeBuffer(wfHitBuf_);
        freeBuffer(wfSortedHitBuf_);
        freeBuffer(wfShadowBuf_);
        freeBuffer(wfPixQBuf_);
        freeBuffer(wfPixGbufBuf_);
        freeBuffer(wfPixStateBuf_);
        outColorAllocSize_ = 0;
        outDepthAllocSize_ = 0;
        outNormalDepthAllocSize_ = 0;
        outAlbedoAllocSize_ = 0;
        outIdsAllocSize_ = 0;

        const VkDeviceSize pixels = VkDeviceSize(w) * VkDeviceSize(h);
        const VkDeviceSize outPixels = VkDeviceSize(outW) * VkDeviceSize(outH);
        const VkDeviceSize vec4Bytes = pixels * 4u * sizeof(float);
        const VkDeviceSize halfBytes = outPixels * 4u * sizeof(uint16_t);
        const VkDeviceSize idsBytes = pixels * 2u * sizeof(int32_t);
        auto makeDevSsbo = [&](VkDeviceSize bytes) {
            return makeBuffer(
                bytes,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                false, false);
        };
        accumBuf_ = makeDevSsbo(vec4Bytes);
        diffAccumBuf_ = makeDevSsbo(vec4Bytes);
        prevDiffAccumBuf_ = makeDevSsbo(vec4Bytes);
        specAccumBuf_ = makeDevSsbo(vec4Bytes);
        prevSpecAccumBuf_ = makeDevSsbo(vec4Bytes);
        emitGbufBuf_ = makeDevSsbo(vec4Bytes);
        gbufSpecAlbedoBuf_ = makeDevSsbo(vec4Bytes);
        denoisePingBuf_ = makeDevSsbo(vec4Bytes);
        denoisePongBuf_ = makeDevSsbo(vec4Bytes);
        denoiseSpecPingBuf_ = makeDevSsbo(vec4Bytes);
        denoiseSpecPongBuf_ = makeDevSsbo(vec4Bytes);
        gbufNormalDepthBuf_ = makeExportableDevSsbo(vec4Bytes, outNormalDepthAllocSize_);
        prevGbufNormalDepthBuf_ = makeDevSsbo(vec4Bytes);
        gbufAlbedoBuf_ = makeExportableDevSsbo(vec4Bytes, outAlbedoAllocSize_);
        momentsBuf_ = makeDevSsbo(vec4Bytes);
        prevMomentsBuf_ = makeDevSsbo(vec4Bytes);
        curReservoirsBuf_ = makeDevSsbo(vec4Bytes);
        prevReservoirsBuf_ = makeDevSsbo(vec4Bytes);
        curGiReservoirsBuf_ = makeDevSsbo(vec4Bytes * 4u);
        spatialGiReservoirsBuf_ = makeDevSsbo(vec4Bytes * 4u);
        prevGiReservoirsBuf_ = makeDevSsbo(vec4Bytes * 4u);
        outColorBuf_ = makeExportableDevSsbo(halfBytes, outColorAllocSize_);
        outDepthBuf_ = makeExportableDevSsbo(pixels * sizeof(float), outDepthAllocSize_);
        outIdsBuf_ = makeExportableDevSsbo(idsBytes, outIdsAllocSize_);
        prevIdsBuf_ = makeDevSsbo(idsBytes);
        motionVecBuf_ = makeDevSsbo(pixels * 2u * sizeof(float));
        postOutBuf_ = makeDevSsbo(vec4Bytes);
        const VkDeviceSize halfPixels = VkDeviceSize((w + 1u) / 2u) * VkDeviceSize((h + 1u) / 2u);
        bloomPingBuf_ = makeDevSsbo(halfPixels * 4u * sizeof(float));
        bloomPongBuf_ = makeDevSsbo(halfPixels * 4u * sizeof(float));
        const VkDeviceSize outVec4Bytes = outPixels * 4u * sizeof(float);
        taauHistBuf_[0] = makeDevSsbo(outVec4Bytes);
        taauHistBuf_[1] = makeDevSsbo(outVec4Bytes);
        curSpecResBuf_ = makeDevSsbo(vec4Bytes * 2u);
        spatialSpecResBuf_ = makeDevSsbo(vec4Bytes * 2u);
        if (wavefrontReady_) {
            // Allocate compact Wavefront SoA ray/hit/shadow queues + indirect dispatch counter buffer
            wfCountersBuf_ = makeBuffer(
                256u,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                false, false);
            wfRayBuf_[0] = makeDevSsbo(pixels * 4u * 4u * sizeof(float));
            wfRayBuf_[1] = makeDevSsbo(pixels * 4u * 4u * sizeof(float));
            wfHitBuf_ = makeDevSsbo(pixels * 2u * 4u * sizeof(float));
            wfSortedHitBuf_ = makeDevSsbo(pixels * sizeof(uint32_t));
            wfShadowBuf_ = makeDevSsbo(pixels * 2u * 3u * 4u * sizeof(float));
            wfPixQBuf_ = makeDevSsbo(pixels * 3u * 4u * sizeof(uint32_t));
            wfPixGbufBuf_ = makeDevSsbo(pixels * 4u * 4u * sizeof(float));
            wfPixStateBuf_ = makeDevSsbo(pixels * 2u * 4u * sizeof(float));
        }

        width_ = w;
        height_ = h;
        outWidth_ = outW;
        outHeight_ = outH;
        frameIndex_ = 0;
        temporalParity_ = 0;
        hasPrevFrame_ = false;
        hasPrevReservoirs_ = false;
        hasPrevGiReservoirs_ = false;
        prevFrameWasTemporal_ = false;
        taauHasPrev_ = false;
        taauParity_ = 0u;
        exposureNeedsReset_ = true;
        rcNeedsReset_ = true;
        renderTargetGen_ += 1u;
        stats_.accumulatedSamples = 0;
        if (sceneReady_) updateDescriptors();
    }

    static uint16_t encodeHalfBits(float f) {
        if (!std::isfinite(f)) {
            if (std::isnan(f)) return 0u;
            return (f < 0.0f) ? uint16_t(0xFBFFu) : uint16_t(0x7BFFu);
        }
        uint32_t u = 0;
        std::memcpy(&u, &f, sizeof(u));
        const uint32_t sign = (u >> 16u) & 0x8000u;
        const int32_t exp = static_cast<int32_t>((u >> 23u) & 0xFFu) - 127 + 15;
        uint32_t mant = u & 0x007FFFFFu;
        if (exp <= 0) {
            if (exp < -10) return static_cast<uint16_t>(sign);
            mant = (mant | 0x00800000u) >> static_cast<uint32_t>(1 - exp);
            return static_cast<uint16_t>(sign | ((mant + 0x00001000u) >> 13u));
        }
        if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
        // Use addition (not bitwise OR!) so mantissa rounding carry increments odd exponents instead of dropping by 2x!
        uint32_t mag = (static_cast<uint32_t>(exp) << 10u) + ((mant + 0x00001000u) >> 13u);
        if (mag >= 0x7C00u) mag = 0x7BFFu;
        return static_cast<uint16_t>(sign | mag);
    }

    void destroyGpuTexture(GpuTexture& t) {
        if (t.view) vkDestroyImageView(device_, t.view, nullptr);
        if (t.image) vkDestroyImage(device_, t.image, nullptr);
        if (t.memory) vkFreeMemory(device_, t.memory, nullptr);
        t = GpuTexture{};
    }

    void clearTextures() {
        for (auto& t : textures_) destroyGpuTexture(t);
        textures_.clear();
    }

    GpuTexture createGpuTexture(const TextureInput& t, bool isHdri, uint32_t& mipCountOut) {
        const uint32_t w = std::max(t.width, 1u);
        const uint32_t h = std::max(t.height, 1u);
        const size_t expected = size_t(w) * size_t(h) * 4u;

        auto srgbToLin = [](float c) -> float {
            c = std::clamp(c, 0.0f, 1.0f);
            return (c <= 0.04045f) ? (c / 12.92f) : std::pow((c + 0.055f) / 1.055f, 2.4f);
        };
        auto linToSrgbByte = [](float c) -> uint8_t {
            c = std::clamp(c, 0.0f, 1.0f);
            const float s = (c <= 0.0031308f) ? (c * 12.92f) : (1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f);
            return static_cast<uint8_t>(std::clamp(s * 255.0f + 0.5f, 0.0f, 255.0f));
        };
        auto linToUnormByte = [](float c) -> uint8_t {
            return static_cast<uint8_t>(std::clamp(c * 255.0f + 0.5f, 0.0f, 255.0f));
        };

        auto sanitizeTexel = [](float v, float lo, float hi) -> float {
            return std::isfinite(v) ? std::clamp(v, lo, hi) : 0.0f;
        };

        std::vector<float> baseLin(expected, 1.0f);
        bool needsFp16 = isHdri;
        if (t.rgba32f.size() == expected) {
            if (t.isSrgb) {
                for (size_t p = 0; p < size_t(w) * size_t(h); ++p) {
                    baseLin[p * 4 + 0] = srgbToLin(sanitizeTexel(t.rgba32f[p * 4 + 0], 0.0f, 1.0f));
                    baseLin[p * 4 + 1] = srgbToLin(sanitizeTexel(t.rgba32f[p * 4 + 1], 0.0f, 1.0f));
                    baseLin[p * 4 + 2] = srgbToLin(sanitizeTexel(t.rgba32f[p * 4 + 2], 0.0f, 1.0f));
                    baseLin[p * 4 + 3] = sanitizeTexel(t.rgba32f[p * 4 + 3], 0.0f, 1.0f);
                }
            } else {
                for (size_t i = 0; i < expected; ++i) {
                    baseLin[i] = sanitizeTexel(t.rgba32f[i], -65504.0f, 65504.0f);
                }
                if (!needsFp16) {
                    for (size_t i = 0; i < expected; i += 4) {
                        if (baseLin[i] > 1.05f || baseLin[i + 1] > 1.05f || baseLin[i + 2] > 1.05f ||
                            baseLin[i] < -0.01f || baseLin[i + 1] < -0.01f || baseLin[i + 2] < -0.01f) {
                            needsFp16 = true;
                            break;
                        }
                    }
                }
            }
        }

        // Build linear-space box-filtered mip chain for 2D textures (1 mip for equirectangular HDRI)
        struct MipLevel {
            uint32_t w = 1;
            uint32_t h = 1;
            std::vector<float> lin;
        };
        std::vector<MipLevel> levels;
        levels.push_back({w, h, std::move(baseLin)});
        if (!isHdri && (w >= 2u || h >= 2u)) {
            while ((levels.back().w > 1u || levels.back().h > 1u) && levels.size() < 16u) {
                const auto& prev = levels.back();
                const uint32_t nw = std::max(prev.w >> 1u, 1u);
                const uint32_t nh = std::max(prev.h >> 1u, 1u);
                std::vector<float> next(size_t(nw) * size_t(nh) * 4u, 0.0f);
                for (uint32_t y = 0; y < nh; ++y) {
                    const uint32_t sy0 = std::min(y * 2u, prev.h - 1u);
                    const uint32_t sy1 = std::min(y * 2u + 1u, prev.h - 1u);
                    for (uint32_t x = 0; x < nw; ++x) {
                        const uint32_t sx0 = std::min(x * 2u, prev.w - 1u);
                        const uint32_t sx1 = std::min(x * 2u + 1u, prev.w - 1u);
                        const size_t i00 = (size_t(sy0) * prev.w + sx0) * 4u;
                        const size_t i10 = (size_t(sy0) * prev.w + sx1) * 4u;
                        const size_t i01 = (size_t(sy1) * prev.w + sx0) * 4u;
                        const size_t i11 = (size_t(sy1) * prev.w + sx1) * 4u;
                        const size_t di = (size_t(y) * nw + x) * 4u;
                        for (int c = 0; c < 4; ++c) {
                            next[di + c] = 0.25f * (prev.lin[i00 + c] + prev.lin[i10 + c] +
                                                    prev.lin[i01 + c] + prev.lin[i11 + c]);
                        }
                    }
                }
                levels.push_back({nw, nh, std::move(next)});
            }
        }
        mipCountOut = static_cast<uint32_t>(levels.size());

        const VkFormat fmt = needsFp16
            ? VK_FORMAT_R16G16B16A16_SFLOAT
            : (t.isSrgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM);
        const size_t bytesPerPx = needsFp16 ? 8u : 4u;

        size_t totalBytes = 0;
        std::vector<VkBufferImageCopy> copies;
        copies.reserve(levels.size());
        for (uint32_t m = 0; m < mipCountOut; ++m) {
            totalBytes = (totalBytes + 15u) & ~size_t(15u);
            VkBufferImageCopy c{};
            c.bufferOffset = totalBytes;
            c.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            c.imageSubresource.mipLevel = m;
            c.imageSubresource.baseArrayLayer = 0;
            c.imageSubresource.layerCount = 1;
            c.imageExtent = {levels[m].w, levels[m].h, 1u};
            copies.push_back(c);
            totalBytes += size_t(levels[m].w) * size_t(levels[m].h) * bytesPerPx;
        }

        Buffer staging = makeBuffer(
            std::max<VkDeviceSize>(totalBytes, 16u),
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            true, false);

        auto* dstBase = static_cast<uint8_t*>(staging.mapped);
        for (uint32_t m = 0; m < mipCountOut; ++m) {
            const size_t nPix = size_t(levels[m].w) * size_t(levels[m].h);
            const float* src = levels[m].lin.data();
            if (needsFp16) {
                auto* dst16 = reinterpret_cast<uint16_t*>(dstBase + copies[m].bufferOffset);
                for (size_t i = 0; i < nPix * 4u; ++i) {
                    dst16[i] = encodeHalfBits(std::clamp(src[i], -65504.0f, 65504.0f));
                }
            } else if (t.isSrgb) {
                uint8_t* dst8 = dstBase + copies[m].bufferOffset;
                for (size_t p = 0; p < nPix; ++p) {
                    dst8[p * 4 + 0] = linToSrgbByte(src[p * 4 + 0]);
                    dst8[p * 4 + 1] = linToSrgbByte(src[p * 4 + 1]);
                    dst8[p * 4 + 2] = linToSrgbByte(src[p * 4 + 2]);
                    dst8[p * 4 + 3] = linToUnormByte(src[p * 4 + 3]);
                }
            } else {
                uint8_t* dst8 = dstBase + copies[m].bufferOffset;
                for (size_t i = 0; i < nPix * 4u; ++i) {
                    dst8[i] = linToUnormByte(src[i]);
                }
            }
        }
        flush(staging);

        GpuTexture out{};
        out.isHdri = isHdri;

        VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = fmt;
        ici.extent = {w, h, 1u};
        ici.mipLevels = mipCountOut;
        ici.arrayLayers = 1;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        check(vkCreateImage(device_, &ici, nullptr, &out.image), "vkCreateImage");

        VkMemoryRequirements mr{};
        vkGetImageMemoryRequirements(device_, out.image, &mr);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = memoryType(
            mr.memoryTypeBits,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        check(vkAllocateMemory(device_, &mai, nullptr, &out.memory), "vkAllocateMemory(image)");
        check(vkBindImageMemory(device_, out.image, out.memory, 0), "vkBindImageMemory");

        beginCmd();
        VkImageMemoryBarrier toDst{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        toDst.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        toDst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        toDst.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        toDst.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        toDst.image = out.image;
        toDst.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, mipCountOut, 0, 1};
        toDst.srcAccessMask = 0;
        toDst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(
            cmd_,
            VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            0, 0, nullptr, 0, nullptr, 1, &toDst);

        vkCmdCopyBufferToImage(
            cmd_, staging.buffer, out.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            static_cast<uint32_t>(copies.size()), copies.data());

        VkImageMemoryBarrier toRead{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        toRead.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        toRead.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        toRead.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        toRead.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        toRead.image = out.image;
        toRead.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, mipCountOut, 0, 1};
        toRead.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        toRead.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(
            cmd_,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0, 0, nullptr, 0, nullptr, 1, &toRead);
        submitCmd();
        freeBuffer(staging);

        VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        ivci.image = out.image;
        ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        ivci.format = fmt;
        ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, mipCountOut, 0, 1};
        check(vkCreateImageView(device_, &ivci, nullptr, &out.view), "vkCreateImageView");
        return out;
    }

    void updateDescriptors() {
        if (!sceneReady_ || !accumBuf_.buffer) return;

        VkWriteDescriptorSetAccelerationStructureKHR aw{
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR};
        aw.accelerationStructureCount = 1;
        aw.pAccelerationStructures = &tlas_.handle;

        std::vector<VkDescriptorImageInfo> imgInfos(kMaxTextures);
        for (uint32_t i = 0; i < kMaxTextures; ++i) {
            if (i < textures_.size() && textures_[i].view != VK_NULL_HANDLE) {
                imgInfos[i].sampler = textures_[i].isHdri ? texSamplerHdri_ : texSamplerRepeat_;
                imgInfos[i].imageView = textures_[i].view;
            } else {
                imgInfos[i].sampler = texSamplerRepeat_;
                imgInfos[i].imageView = defaultTexture_.view;
            }
            imgInfos[i].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        }

        for (uint32_t parity = 0; parity < 2; ++parity) {
            const Buffer& curDiff = (parity == 0u) ? diffAccumBuf_ : prevDiffAccumBuf_;
            const Buffer& prevDiff = (parity == 0u) ? prevDiffAccumBuf_ : diffAccumBuf_;
            const Buffer& curSpec = (parity == 0u) ? specAccumBuf_ : prevSpecAccumBuf_;
            const Buffer& prevSpec = (parity == 0u) ? prevSpecAccumBuf_ : specAccumBuf_;
            const Buffer& curMom = (parity == 0u) ? momentsBuf_ : prevMomentsBuf_;
            const Buffer& prevMom = (parity == 0u) ? prevMomentsBuf_ : momentsBuf_;
            const Buffer& curRes = (parity == 0u) ? curReservoirsBuf_ : prevReservoirsBuf_;
            const Buffer& prevRes = (parity == 0u) ? prevReservoirsBuf_ : curReservoirsBuf_;
            const Buffer& prevGi = (parity == 0u) ? prevGiReservoirsBuf_ : spatialGiReservoirsBuf_;

            std::array<VkDescriptorBufferInfo, 41> bis{{
                {verticesBuf_.buffer, 0, verticesBuf_.size},                      // 1
                {normalsBuf_.buffer, 0, normalsBuf_.size},                        // 2
                {indicesBuf_.buffer, 0, indicesBuf_.size},                        // 3
                {instancesBuf_.buffer, 0, instancesBuf_.size},                    // 4
                {materialsBuf_.buffer, 0, materialsBuf_.size},                    // 5
                {lightsBuf_.buffer, 0, lightsBuf_.size},                          // 6
                {accumBuf_.buffer, 0, accumBuf_.size},                            // 7
                {outColorBuf_.buffer, 0, outColorBuf_.size},                      // 8 (uvec2 Float16Vec4)
                {outDepthBuf_.buffer, 0, outDepthBuf_.size},                      // 9
                {camUbo_.buffer, 0, camUbo_.size},                                // 10 (UBO)
                {texMetaBuf_.buffer, 0, texMetaBuf_.size},                        // 11
                {VK_NULL_HANDLE, 0, 0},                                           // 12 (combined image sampler array)
                {gbufNormalDepthBuf_.buffer, 0, gbufNormalDepthBuf_.size},        // 13
                {gbufAlbedoBuf_.buffer, 0, gbufAlbedoBuf_.size},                  // 14
                {envCdfBuf_.buffer, 0, envCdfBuf_.size},                          // 15 (HDRI 2D CDF)
                {triMaterialsBuf_.buffer, 0, triMaterialsBuf_.size},              // 16 (per-triangle material ID)
                {displayColorsBuf_.buffer, 0, displayColorsBuf_.size},            // 17 (per-vertex displayColor)
                {outIdsBuf_.buffer, 0, outIdsBuf_.size},                          // 18 (ivec2 primId, instanceId)
                {lightCdfBuf_.buffer, 0, lightCdfBuf_.size},                      // 19 (vec2 light CDF/PMF)
                {prevDiff.buffer, 0, prevDiff.size},                              // 20 (prev diffuse)
                {prevGbufNormalDepthBuf_.buffer, 0, prevGbufNormalDepthBuf_.size},// 21
                {prevIdsBuf_.buffer, 0, prevIdsBuf_.size},                        // 22
                {prevMom.buffer, 0, prevMom.size},                                // 23 (prev moments)
                {curMom.buffer, 0, curMom.size},                                  // 24 (cur moments)
                {prevRes.buffer, 0, prevRes.size},                                // 25 (ReSTIR-DI prev)
                {curRes.buffer, 0, curRes.size},                                  // 26 (ReSTIR-DI cur)
                {curDiff.buffer, 0, curDiff.size},                                // 27 (split diffuse)
                {curSpec.buffer, 0, curSpec.size},                                // 28 (split specular)
                {prevSpec.buffer, 0, prevSpec.size},                              // 29 (prev specular)
                {emitGbufBuf_.buffer, 0, emitGbufBuf_.size},                      // 30 (primary emit + specHitDist)
                {gbufSpecAlbedoBuf_.buffer, 0, gbufSpecAlbedoBuf_.size},          // 31 (specDemodTint + metallic/glass)
                {prevGi.buffer, 0, prevGi.size},                                  // 32 (ReSTIR-GI prev)
                {curGiReservoirsBuf_.buffer, 0, curGiReservoirsBuf_.size},        // 33 (ReSTIR-GI cur)
                {uv1Buf_.buffer, 0, uv1Buf_.size},                                // 34 (secondary UV set)
                {udimTableBuf_.buffer, 0, udimTableBuf_.size},                    // 35 (UDIM tile LUT)
                {viewCamerasBuf_.buffer, 0, viewCamerasBuf_.size},                // 36 (multi-view cameras)
                {rcReadBuf_.buffer, 0, rcReadBuf_.size},                          // 37 (Radiance Cache read)
                {rcAccumBuf_.buffer, 0, rcAccumBuf_.size},                        // 38 (Radiance Cache accum)
                {rcTagsBuf_.buffer, 0, rcTagsBuf_.size},                          // 39 (Radiance Cache tags)
                {motionVecBuf_.buffer, 0, motionVecBuf_.size},                    // 40 (screen-space motion vectors)
                {curSpecResBuf_.buffer, 0, curSpecResBuf_.size},                  // 41 (Specular ReSTIR cur)
            }};

            std::array<VkWriteDescriptorSet, 42> w{};
            w[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w[0].pNext = &aw;
            w[0].dstSet = descriptorSets_[parity];
            w[0].dstBinding = 0;
            w[0].descriptorCount = 1;
            w[0].descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;

            for (uint32_t i = 0; i < 41; ++i) {
                w[i + 1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                w[i + 1].dstSet = descriptorSets_[parity];
                w[i + 1].dstBinding = i + 1;
                if (i == 11) {
                    w[i + 1].descriptorCount = kMaxTextures;
                    w[i + 1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                    w[i + 1].pImageInfo = imgInfos.data();
                } else {
                    w[i + 1].descriptorCount = 1;
                    w[i + 1].descriptorType = (i == 9)
                        ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
                        : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                    w[i + 1].pBufferInfo = &bis[i];
                }
            }
            vkUpdateDescriptorSets(device_, static_cast<uint32_t>(w.size()), w.data(), 0, nullptr);
        }

        // Update 4 ping-pong descriptor sets for Split Diffuse/Specular NRD-style SVGF denoiser:
        // 0: pass 0 parity 0 (diffAccum, specAccum, moments)         -> (ping, specPing)
        // 1: odd             (ping, specPing)                        -> (pong, specPong)
        // 2: even            (pong, specPong)                        -> (ping, specPing)
        // 3: pass 0 parity 1 (prevDiffAccum, prevSpecAccum, prevMom) -> (ping, specPing)
        if (denoisePipeline_ != VK_NULL_HANDLE) {
            struct DenoisePair {
                const Buffer* inDiff;
                const Buffer* inSpec;
                const Buffer* mom;
                const Buffer* outDiff;
                const Buffer* outSpec;
            };
            const std::array<DenoisePair, 4> pairs{{
                {&diffAccumBuf_, &specAccumBuf_, &momentsBuf_, &denoisePingBuf_, &denoiseSpecPingBuf_},
                {&denoisePingBuf_, &denoiseSpecPingBuf_, &momentsBuf_, &denoisePongBuf_, &denoiseSpecPongBuf_},
                {&denoisePongBuf_, &denoiseSpecPongBuf_, &momentsBuf_, &denoisePingBuf_, &denoiseSpecPingBuf_},
                {&prevDiffAccumBuf_, &prevSpecAccumBuf_, &prevMomentsBuf_, &denoisePingBuf_, &denoiseSpecPingBuf_},
            }};
            for (int p = 0; p < 4; ++p) {
                std::array<VkDescriptorBufferInfo, 10> dbis{{
                    {pairs[p].inDiff->buffer, 0, pairs[p].inDiff->size},              // 0
                    {pairs[p].inSpec->buffer, 0, pairs[p].inSpec->size},              // 1
                    {gbufNormalDepthBuf_.buffer, 0, gbufNormalDepthBuf_.size},        // 2
                    {gbufAlbedoBuf_.buffer, 0, gbufAlbedoBuf_.size},                  // 3
                    {gbufSpecAlbedoBuf_.buffer, 0, gbufSpecAlbedoBuf_.size},          // 4
                    {emitGbufBuf_.buffer, 0, emitGbufBuf_.size},                      // 5
                    {pairs[p].mom->buffer, 0, pairs[p].mom->size},                    // 6
                    {pairs[p].outDiff->buffer, 0, pairs[p].outDiff->size},            // 7
                    {pairs[p].outSpec->buffer, 0, pairs[p].outSpec->size},            // 8
                    {outColorBuf_.buffer, 0, outColorBuf_.size},                      // 9
                }};
                std::array<VkWriteDescriptorSet, 10> dw{};
                for (uint32_t b = 0; b < 10; ++b) {
                    dw[b].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                    dw[b].dstSet = denoiseSets_[p];
                    dw[b].dstBinding = b;
                    dw[b].descriptorCount = 1;
                    dw[b].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                    dw[b].pBufferInfo = &dbis[b];
                }
                vkUpdateDescriptorSets(device_, 10, dw.data(), 0, nullptr);
            }
        }

        // Update 4 input-source descriptor sets for FXAA 3.11 edge AA (0=accum, 1=ping, 2=pong, 3=postOut -> outColor)
        if (aaPipeline_ != VK_NULL_HANDLE) {
            const std::array<const Buffer*, 4> srcs{{&accumBuf_, &denoisePingBuf_, &denoisePongBuf_, &postOutBuf_}};
            for (int s = 0; s < 4; ++s) {
                std::array<VkDescriptorBufferInfo, 2> abis{{
                    {srcs[s]->buffer, 0, srcs[s]->size},
                    {outColorBuf_.buffer, 0, outColorBuf_.size},
                }};
                std::array<VkWriteDescriptorSet, 2> aw2{};
                for (uint32_t b = 0; b < 2; ++b) {
                    aw2[b].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                    aw2[b].dstSet = aaSets_[s];
                    aw2[b].dstBinding = b;
                    aw2[b].descriptorCount = 1;
                    aw2[b].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                    aw2[b].pBufferInfo = &abis[b];
                }
                vkUpdateDescriptorSets(device_, 2, aw2.data(), 0, nullptr);
            }
        }

        // Update 3 input-source descriptor sets for Post-FX stack (0=accum, 1=ping, 2=pong -> postOut)
        if (postPipeline_ != VK_NULL_HANDLE) {
            const std::array<const Buffer*, 3> pSrcs{{&accumBuf_, &denoisePingBuf_, &denoisePongBuf_}};
            for (int s = 0; s < 3; ++s) {
                std::array<VkDescriptorBufferInfo, 7> pbis{{
                    {pSrcs[s]->buffer, 0, pSrcs[s]->size},                         // 0: inHdr
                    {postOutBuf_.buffer, 0, postOutBuf_.size},                     // 1: outHdr
                    {bloomPingBuf_.buffer, 0, bloomPingBuf_.size},                 // 2: bloomPing
                    {bloomPongBuf_.buffer, 0, bloomPongBuf_.size},                 // 3: bloomPong
                    {motionVecBuf_.buffer, 0, motionVecBuf_.size},                 // 4: motionVecs
                    {gbufNormalDepthBuf_.buffer, 0, gbufNormalDepthBuf_.size},     // 5: gbufNormalDepth
                    {exposureBuf_.buffer, 0, exposureBuf_.size},                   // 6: exposureBuf
                }};
                std::array<VkWriteDescriptorSet, 7> pw{};
                for (uint32_t b = 0; b < 7; ++b) {
                    pw[b].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                    pw[b].dstSet = postSets_[s];
                    pw[b].dstBinding = b;
                    pw[b].descriptorCount = 1;
                    pw[b].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                    pw[b].pBufferInfo = &pbis[b];
                }
                vkUpdateDescriptorSets(device_, 7, pw.data(), 0, nullptr);
            }
        }

        // Update 8 descriptor sets for Motion-Vector TAAU (4 src x 2 history ping-pong parity)
        if (taauPipeline_ != VK_NULL_HANDLE) {
            const std::array<const Buffer*, 4> tSrcs{{&accumBuf_, &denoisePingBuf_, &denoisePongBuf_, &postOutBuf_}};
            for (uint32_t s = 0; s < 4u; ++s) {
                for (uint32_t p = 0; p < 2u; ++p) {
                    const Buffer& prevH = taauHistBuf_[p ^ 1u];
                    const Buffer& curH = taauHistBuf_[p];
                    std::array<VkDescriptorBufferInfo, 8> tbis{{
                        {tSrcs[s]->buffer, 0, tSrcs[s]->size},                     // 0: inHdr
                        {motionVecBuf_.buffer, 0, motionVecBuf_.size},             // 1: motionVecs
                        {gbufNormalDepthBuf_.buffer, 0, gbufNormalDepthBuf_.size}, // 2: gbufNormalDepth
                        {gbufAlbedoBuf_.buffer, 0, gbufAlbedoBuf_.size},           // 3: gbufAlbedo
                        {gbufSpecAlbedoBuf_.buffer, 0, gbufSpecAlbedoBuf_.size},   // 4: gbufSpecAlbedo
                        {prevH.buffer, 0, prevH.size},                             // 5: prevTaauHist
                        {curH.buffer, 0, curH.size},                               // 6: curTaauHist
                        {outColorBuf_.buffer, 0, outColorBuf_.size},               // 7: outColor
                    }};
                    std::array<VkWriteDescriptorSet, 8> tw{};
                    for (uint32_t b = 0; b < 8; ++b) {
                        tw[b].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                        tw[b].dstSet = taauSets_[s * 2u + p];
                        tw[b].dstBinding = b;
                        tw[b].descriptorCount = 1;
                        tw[b].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                        tw[b].pBufferInfo = &tbis[b];
                    }
                    vkUpdateDescriptorSets(device_, 8, tw.data(), 0, nullptr);
                }
            }
        }

        // Update double-buffered ReSTIR-GI Spatial Reuse descriptor sets (0=TLAS, 1..9=SSBOs)
        if (giSpatialPipeline_ != VK_NULL_HANDLE) {
            VkWriteDescriptorSetAccelerationStructureKHR gaw{
                VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR};
            gaw.accelerationStructureCount = 1;
            gaw.pAccelerationStructures = &tlas_.handle;

            for (uint32_t parity = 0; parity < 2; ++parity) {
                const Buffer& outSpatialGi = (parity == 0u) ? spatialGiReservoirsBuf_ : prevGiReservoirsBuf_;
                const Buffer& curDiff = (parity == 0u) ? diffAccumBuf_ : prevDiffAccumBuf_;
                const Buffer& curMom = (parity == 0u) ? momentsBuf_ : prevMomentsBuf_;
                std::array<VkDescriptorBufferInfo, 9> gbis{{
                    {curGiReservoirsBuf_.buffer, 0, curGiReservoirsBuf_.size}, // 1
                    {outSpatialGi.buffer, 0, outSpatialGi.size},               // 2 (becomes next frame's prevGi!)
                    {gbufNormalDepthBuf_.buffer, 0, gbufNormalDepthBuf_.size}, // 3
                    {gbufAlbedoBuf_.buffer, 0, gbufAlbedoBuf_.size},           // 4
                    {outIdsBuf_.buffer, 0, outIdsBuf_.size},                   // 5
                    {curDiff.buffer, 0, curDiff.size},                         // 6
                    {accumBuf_.buffer, 0, accumBuf_.size},                     // 7
                    {curMom.buffer, 0, curMom.size},                           // 8
                    {outColorBuf_.buffer, 0, outColorBuf_.size},               // 9
                }};
                std::array<VkWriteDescriptorSet, 10> gw{};
                gw[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                gw[0].pNext = &gaw;
                gw[0].dstSet = giSpatialSets_[parity];
                gw[0].dstBinding = 0;
                gw[0].descriptorCount = 1;
                gw[0].descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
                for (uint32_t b = 0; b < 9; ++b) {
                    gw[b + 1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                    gw[b + 1].dstSet = giSpatialSets_[parity];
                    gw[b + 1].dstBinding = b + 1;
                    gw[b + 1].descriptorCount = 1;
                    gw[b + 1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                    gw[b + 1].pBufferInfo = &gbis[b];
                }
                vkUpdateDescriptorSets(device_, static_cast<uint32_t>(gw.size()), gw.data(), 0, nullptr);
            }
        }

        // Update Pass 1.6 Specular ReSTIR descriptor sets (0=TLAS, 1..8=SSBO, 9=UBO)
        if (specResPipeline_ != VK_NULL_HANDLE) {
            VkWriteDescriptorSetAccelerationStructureKHR saw{
                VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR};
            saw.accelerationStructureCount = 1;
            saw.pAccelerationStructures = &tlas_.handle;
            for (uint32_t parity = 0; parity < 2u; ++parity) {
                const Buffer& curSpec = (parity == 0u) ? specAccumBuf_ : prevSpecAccumBuf_;
                const Buffer& curMom = (parity == 0u) ? momentsBuf_ : prevMomentsBuf_;
                std::array<VkDescriptorBufferInfo, 9> sbis{{
                    {curSpecResBuf_.buffer, 0, curSpecResBuf_.size},               // 1
                    {spatialSpecResBuf_.buffer, 0, spatialSpecResBuf_.size},       // 2
                    {gbufNormalDepthBuf_.buffer, 0, gbufNormalDepthBuf_.size},     // 3
                    {gbufAlbedoBuf_.buffer, 0, gbufAlbedoBuf_.size},               // 4
                    {gbufSpecAlbedoBuf_.buffer, 0, gbufSpecAlbedoBuf_.size},       // 5
                    {outIdsBuf_.buffer, 0, outIdsBuf_.size},                       // 6
                    {curSpec.buffer, 0, curSpec.size},                             // 7
                    {curMom.buffer, 0, curMom.size},                               // 8
                    {camUbo_.buffer, 0, camUbo_.size},                             // 9 (UBO)
                }};
                std::array<VkWriteDescriptorSet, 10> sw{};
                sw[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                sw[0].pNext = &saw;
                sw[0].dstSet = specResSets_[parity];
                sw[0].dstBinding = 0;
                sw[0].descriptorCount = 1;
                sw[0].descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
                for (uint32_t b = 0; b < 9u; ++b) {
                    sw[b + 1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                    sw[b + 1].dstSet = specResSets_[parity];
                    sw[b + 1].dstBinding = b + 1u;
                    sw[b + 1].descriptorCount = 1;
                    sw[b + 1].descriptorType = (b == 8u)
                        ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
                        : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                    sw[b + 1].pBufferInfo = &sbis[b];
                }
                vkUpdateDescriptorSets(device_, static_cast<uint32_t>(sw.size()), sw.data(), 0, nullptr);
            }
        }

        // Update Pass 2b Neural WMMA/ALU Denoiser descriptor sets (0..9=SSBO, outputs into denoisePingBuf_)
        if (neuralWmmaPipeline_ != VK_NULL_HANDLE || neuralAluPipeline_ != VK_NULL_HANDLE) {
            for (uint32_t parity = 0; parity < 2u; ++parity) {
                const Buffer& curDiff = (parity == 0u) ? diffAccumBuf_ : prevDiffAccumBuf_;
                const Buffer& curSpec = (parity == 0u) ? specAccumBuf_ : prevSpecAccumBuf_;
                const Buffer& curMom = (parity == 0u) ? momentsBuf_ : prevMomentsBuf_;
                std::array<VkDescriptorBufferInfo, 10> nbis{{
                    {curDiff.buffer, 0, curDiff.size},                             // 0
                    {curSpec.buffer, 0, curSpec.size},                             // 1
                    {gbufNormalDepthBuf_.buffer, 0, gbufNormalDepthBuf_.size},     // 2
                    {gbufAlbedoBuf_.buffer, 0, gbufAlbedoBuf_.size},               // 3
                    {gbufSpecAlbedoBuf_.buffer, 0, gbufSpecAlbedoBuf_.size},       // 4
                    {emitGbufBuf_.buffer, 0, emitGbufBuf_.size},                   // 5
                    {curMom.buffer, 0, curMom.size},                               // 6
                    {neuralWeightsBuf_.buffer, 0, neuralWeightsBuf_.size},         // 7
                    {denoisePingBuf_.buffer, 0, denoisePingBuf_.size},             // 8
                    {outColorBuf_.buffer, 0, outColorBuf_.size},                   // 9
                }};
                std::array<VkWriteDescriptorSet, 10> nw{};
                for (uint32_t b = 0; b < 10u; ++b) {
                    nw[b].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                    nw[b].dstSet = neuralSets_[parity];
                    nw[b].dstBinding = b;
                    nw[b].descriptorCount = 1;
                    nw[b].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                    nw[b].pBufferInfo = &nbis[b];
                }
                vkUpdateDescriptorSets(device_, 10, nw.data(), 0, nullptr);
            }
        }

        // Update all 6 Wavefront Path Tracing descriptor sets when allocated
        if (wavefrontReady_ && wfCountersBuf_.buffer != VK_NULL_HANDLE) {
            // 1. wfRaygenSet_ (0=UBO, 1..5=SSBO)
            {
                std::array<VkDescriptorBufferInfo, 6> bis{{
                    {camUbo_.buffer, 0, camUbo_.size},
                    {wfRayBuf_[0].buffer, 0, wfRayBuf_[0].size},
                    {wfCountersBuf_.buffer, 0, wfCountersBuf_.size},
                    {wfPixQBuf_.buffer, 0, wfPixQBuf_.size},
                    {wfPixGbufBuf_.buffer, 0, wfPixGbufBuf_.size},
                    {wfPixStateBuf_.buffer, 0, wfPixStateBuf_.size},
                }};
                std::array<VkWriteDescriptorSet, 6> ws{};
                for (uint32_t b = 0; b < 6u; ++b) {
                    ws[b].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                    ws[b].dstSet = wfRaygenSet_;
                    ws[b].dstBinding = b;
                    ws[b].descriptorCount = 1;
                    ws[b].descriptorType = (b == 0u) ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                    ws[b].pBufferInfo = &bis[b];
                }
                vkUpdateDescriptorSets(device_, 6, ws.data(), 0, nullptr);
            }
            // 2. wfIntersectSets_[0..1] (0=TLAS, 1=UBO, 2..4=SSBO, 5=textures, 6..9=SSBO)
            for (uint32_t q = 0; q < 2u; ++q) {
                std::array<VkDescriptorBufferInfo, 10> bis{{
                    {VK_NULL_HANDLE, 0, 0},
                    {camUbo_.buffer, 0, camUbo_.size},
                    {instancesBuf_.buffer, 0, instancesBuf_.size},
                    {materialsBuf_.buffer, 0, materialsBuf_.size},
                    {triMaterialsBuf_.buffer, 0, triMaterialsBuf_.size},
                    {VK_NULL_HANDLE, 0, 0},
                    {wfRayBuf_[q].buffer, 0, wfRayBuf_[q].size},
                    {wfHitBuf_.buffer, 0, wfHitBuf_.size},
                    {wfCountersBuf_.buffer, 0, wfCountersBuf_.size},
                    {wfPixQBuf_.buffer, 0, wfPixQBuf_.size},
                }};
                std::array<VkWriteDescriptorSet, 10> ws{};
                ws[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                ws[0].pNext = &aw;
                ws[0].dstSet = wfIntersectSets_[q];
                ws[0].dstBinding = 0;
                ws[0].descriptorCount = 1;
                ws[0].descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
                for (uint32_t b = 1u; b < 10u; ++b) {
                    ws[b].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                    ws[b].dstSet = wfIntersectSets_[q];
                    ws[b].dstBinding = b;
                    if (b == 5u) {
                        ws[b].descriptorCount = kMaxTextures;
                        ws[b].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                        ws[b].pImageInfo = imgInfos.data();
                    } else {
                        ws[b].descriptorCount = 1;
                        ws[b].descriptorType = (b == 1u) ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                        ws[b].pBufferInfo = &bis[b];
                    }
                }
                vkUpdateDescriptorSets(device_, 10, ws.data(), 0, nullptr);
            }
            // 3. wfSortSet_ (0..2=SSBO)
            {
                std::array<VkDescriptorBufferInfo, 3> bis{{
                    {wfHitBuf_.buffer, 0, wfHitBuf_.size},
                    {wfSortedHitBuf_.buffer, 0, wfSortedHitBuf_.size},
                    {wfCountersBuf_.buffer, 0, wfCountersBuf_.size},
                }};
                std::array<VkWriteDescriptorSet, 3> ws{};
                for (uint32_t b = 0; b < 3u; ++b) {
                    ws[b].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                    ws[b].dstSet = wfSortSet_;
                    ws[b].dstBinding = b;
                    ws[b].descriptorCount = 1;
                    ws[b].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                    ws[b].pBufferInfo = &bis[b];
                }
                vkUpdateDescriptorSets(device_, 3, ws.data(), 0, nullptr);
            }
            // 4. wfShadeSets_[0..1] (0=UBO, 1..10=SSBO, 11=textures, 12..28=SSBO)
            for (uint32_t q = 0; q < 2u; ++q) {
                std::array<VkDescriptorBufferInfo, 29> bis{{
                    {camUbo_.buffer, 0, camUbo_.size},                       // 0
                    {verticesBuf_.buffer, 0, verticesBuf_.size},             // 1
                    {normalsBuf_.buffer, 0, normalsBuf_.size},               // 2
                    {indicesBuf_.buffer, 0, indicesBuf_.size},               // 3
                    {instancesBuf_.buffer, 0, instancesBuf_.size},           // 4
                    {materialsBuf_.buffer, 0, materialsBuf_.size},           // 5
                    {lightsBuf_.buffer, 0, lightsBuf_.size},                 // 6
                    {lightCdfBuf_.buffer, 0, lightCdfBuf_.size},             // 7
                    {triMaterialsBuf_.buffer, 0, triMaterialsBuf_.size},     // 8
                    {displayColorsBuf_.buffer, 0, displayColorsBuf_.size},   // 9
                    {texMetaBuf_.buffer, 0, texMetaBuf_.size},               // 10
                    {VK_NULL_HANDLE, 0, 0},                                  // 11 (textures)
                    {envCdfBuf_.buffer, 0, envCdfBuf_.size},                 // 12
                    {uv1Buf_.buffer, 0, uv1Buf_.size},                       // 13
                    {udimTableBuf_.buffer, 0, udimTableBuf_.size},           // 14
                    {wfRayBuf_[q].buffer, 0, wfRayBuf_[q].size},             // 15 (inRays)
                    {wfRayBuf_[q ^ 1u].buffer, 0, wfRayBuf_[q ^ 1u].size},   // 16 (outRays)
                    {wfHitBuf_.buffer, 0, wfHitBuf_.size},                   // 17
                    {wfSortedHitBuf_.buffer, 0, wfSortedHitBuf_.size},       // 18
                    {wfShadowBuf_.buffer, 0, wfShadowBuf_.size},             // 19
                    {wfCountersBuf_.buffer, 0, wfCountersBuf_.size},         // 20
                    {wfPixQBuf_.buffer, 0, wfPixQBuf_.size},                 // 21
                    {wfPixGbufBuf_.buffer, 0, wfPixGbufBuf_.size},           // 22
                    {wfPixStateBuf_.buffer, 0, wfPixStateBuf_.size},         // 23
                    {outDepthBuf_.buffer, 0, outDepthBuf_.size},             // 24
                    {outIdsBuf_.buffer, 0, outIdsBuf_.size},                 // 25
                    {motionVecBuf_.buffer, 0, motionVecBuf_.size},           // 26
                    {rcReadBuf_.buffer, 0, rcReadBuf_.size},                 // 27
                    {rcTagsBuf_.buffer, 0, rcTagsBuf_.size},                 // 28
                }};
                std::array<VkWriteDescriptorSet, 29> ws{};
                for (uint32_t b = 0; b < 29u; ++b) {
                    ws[b].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                    ws[b].dstSet = wfShadeSets_[q];
                    ws[b].dstBinding = b;
                    if (b == 11u) {
                        ws[b].descriptorCount = kMaxTextures;
                        ws[b].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                        ws[b].pImageInfo = imgInfos.data();
                    } else {
                        ws[b].descriptorCount = 1;
                        ws[b].descriptorType = (b == 0u) ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                        ws[b].pBufferInfo = &bis[b];
                    }
                }
                vkUpdateDescriptorSets(device_, 29, ws.data(), 0, nullptr);
            }
            // 5. wfShadowSet_ (0=TLAS, 1..3=SSBO)
            {
                std::array<VkDescriptorBufferInfo, 3> bis{{
                    {wfShadowBuf_.buffer, 0, wfShadowBuf_.size},
                    {wfCountersBuf_.buffer, 0, wfCountersBuf_.size},
                    {wfPixQBuf_.buffer, 0, wfPixQBuf_.size},
                }};
                std::array<VkWriteDescriptorSet, 4> ws{};
                ws[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                ws[0].pNext = &aw;
                ws[0].dstSet = wfShadowSet_;
                ws[0].dstBinding = 0;
                ws[0].descriptorCount = 1;
                ws[0].descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
                for (uint32_t b = 0; b < 3u; ++b) {
                    ws[b + 1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                    ws[b + 1].dstSet = wfShadowSet_;
                    ws[b + 1].dstBinding = b + 1u;
                    ws[b + 1].descriptorCount = 1;
                    ws[b + 1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                    ws[b + 1].pBufferInfo = &bis[b];
                }
                vkUpdateDescriptorSets(device_, 4, ws.data(), 0, nullptr);
            }
            // 6. wfResolveSets_[0..1] (0=UBO, 1..20=SSBO)
            for (uint32_t parity = 0; parity < 2u; ++parity) {
                const Buffer& curDiff = (parity == 0u) ? diffAccumBuf_ : prevDiffAccumBuf_;
                const Buffer& prevDiff = (parity == 0u) ? prevDiffAccumBuf_ : diffAccumBuf_;
                const Buffer& curSpec = (parity == 0u) ? specAccumBuf_ : prevSpecAccumBuf_;
                const Buffer& prevSpec = (parity == 0u) ? prevSpecAccumBuf_ : specAccumBuf_;
                const Buffer& curMom = (parity == 0u) ? momentsBuf_ : prevMomentsBuf_;
                const Buffer& prevMom = (parity == 0u) ? prevMomentsBuf_ : momentsBuf_;
                std::array<VkDescriptorBufferInfo, 21> bis{{
                    {camUbo_.buffer, 0, camUbo_.size},                       // 0
                    {wfPixQBuf_.buffer, 0, wfPixQBuf_.size},                 // 1
                    {wfPixGbufBuf_.buffer, 0, wfPixGbufBuf_.size},           // 2
                    {wfPixStateBuf_.buffer, 0, wfPixStateBuf_.size},         // 3
                    {accumBuf_.buffer, 0, accumBuf_.size},                   // 4
                    {curDiff.buffer, 0, curDiff.size},                       // 5
                    {curSpec.buffer, 0, curSpec.size},                       // 6
                    {prevDiff.buffer, 0, prevDiff.size},                     // 7
                    {prevSpec.buffer, 0, prevSpec.size},                     // 8
                    {curMom.buffer, 0, curMom.size},                         // 9
                    {prevMom.buffer, 0, prevMom.size},                       // 10
                    {gbufNormalDepthBuf_.buffer, 0, gbufNormalDepthBuf_.size}, // 11
                    {prevGbufNormalDepthBuf_.buffer, 0, prevGbufNormalDepthBuf_.size}, // 12
                    {gbufAlbedoBuf_.buffer, 0, gbufAlbedoBuf_.size},         // 13
                    {gbufSpecAlbedoBuf_.buffer, 0, gbufSpecAlbedoBuf_.size}, // 14
                    {emitGbufBuf_.buffer, 0, emitGbufBuf_.size},             // 15
                    {outIdsBuf_.buffer, 0, outIdsBuf_.size},                 // 16
                    {prevIdsBuf_.buffer, 0, prevIdsBuf_.size},               // 17
                    {outColorBuf_.buffer, 0, outColorBuf_.size},             // 18
                    {rcAccumBuf_.buffer, 0, rcAccumBuf_.size},               // 19
                    {rcTagsBuf_.buffer, 0, rcTagsBuf_.size},                 // 20
                }};
                std::array<VkWriteDescriptorSet, 21> ws{};
                for (uint32_t b = 0; b < 21u; ++b) {
                    ws[b].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                    ws[b].dstSet = wfResolveSets_[parity];
                    ws[b].dstBinding = b;
                    ws[b].descriptorCount = 1;
                    ws[b].descriptorType = (b == 0u) ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                    ws[b].pBufferInfo = &bis[b];
                }
                vkUpdateDescriptorSets(device_, 21, ws.data(), 0, nullptr);
            }
        }
    }

    void clearScene() {
        sceneReady_ = false;
        cachedInstLayout_.clear();
        freeBuffer(tlasScratchBuf_);
        freeBuffer(tlasInstancesBuf_);
        destroyAS(tlas_);
        for (auto& b : blases_) {
            destroyAS(b.as);
            freeBuffer(b.inds);
            freeBuffer(b.verts);
        }
        blases_.clear();
        freeBuffer(verticesBuf_);
        freeBuffer(normalsBuf_);
        freeBuffer(uv1Buf_);
        freeBuffer(indicesBuf_);
        freeBuffer(triMaterialsBuf_);
        freeBuffer(displayColorsBuf_);
        freeBuffer(instancesBuf_);
        freeBuffer(materialsBuf_);
        freeBuffer(lightsBuf_);
        freeBuffer(lightCdfBuf_);
        hasPrevFrame_ = false;
        hasPrevReservoirs_ = false;
        hasPrevGiReservoirs_ = false;
        prevFrameWasTemporal_ = false;
        rcNeedsReset_ = true;
        taauHasPrev_ = false;
        exposureNeedsReset_ = true;
    }

    void init(
        const std::string& spirvPath,
        const std::string& denoiseSpvPath,
        const std::string& aaSpvPath,
        const std::string& restirGiSpvPath) {
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "isaac-radeon-pathtracer";
        app.apiVersion = VK_API_VERSION_1_2;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo = &app;
        check(vkCreateInstance(&ici, nullptr, &instance_), "vkCreateInstance");

        uint32_t n = 0;
        check(vkEnumeratePhysicalDevices(instance_, &n, nullptr), "vkEnumeratePhysicalDevices");
        std::vector<VkPhysicalDevice> ps(n);
        check(vkEnumeratePhysicalDevices(instance_, &n, ps.data()), "vkEnumeratePhysicalDevices(list)");

        int bestScore = -1;
        bool bestHasExtMemFd = false;
        bool bestHasPciBusInfo = false;
        bool bestHasCoopMatrix = false;
        for (auto p : ps) {
            VkPhysicalDeviceProperties pr{};
            vkGetPhysicalDeviceProperties(p, &pr);
            uint32_t ec = 0;
            vkEnumerateDeviceExtensionProperties(p, nullptr, &ec, nullptr);
            std::vector<VkExtensionProperties> eps(ec);
            vkEnumerateDeviceExtensionProperties(p, nullptr, &ec, eps.data());
            bool hasAS = false, hasRQ = false, hasDHO = false, hasExtMemFd = false, hasPciBusInfo = false;
            bool hasCoopExt = false, hasFp16Ext = false, has16BitExt = false, hasVmmExt = false;
            for (const auto& e : eps) {
                if (std::strcmp(e.extensionName, VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME) == 0) hasAS = true;
                if (std::strcmp(e.extensionName, VK_KHR_RAY_QUERY_EXTENSION_NAME) == 0) hasRQ = true;
                if (std::strcmp(e.extensionName, VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME) == 0) hasDHO = true;
                if (std::strcmp(e.extensionName, VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME) == 0) hasExtMemFd = true;
                if (std::strcmp(e.extensionName, VK_EXT_PCI_BUS_INFO_EXTENSION_NAME) == 0) hasPciBusInfo = true;
                if (std::strcmp(e.extensionName, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) == 0) hasCoopExt = true;
                if (std::strcmp(e.extensionName, VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME) == 0) hasFp16Ext = true;
                if (std::strcmp(e.extensionName, VK_KHR_16BIT_STORAGE_EXTENSION_NAME) == 0) has16BitExt = true;
                if (std::strcmp(e.extensionName, VK_KHR_VULKAN_MEMORY_MODEL_EXTENSION_NAME) == 0) hasVmmExt = true;
            }
            if (!hasAS || !hasRQ || !hasDHO) continue;

            VkPhysicalDeviceBufferDeviceAddressFeatures bq{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES};
            VkPhysicalDeviceAccelerationStructureFeaturesKHR aq{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
            VkPhysicalDeviceRayQueryFeaturesKHR rq{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
            bq.pNext = &aq;
            aq.pNext = &rq;
            VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
            f2.pNext = &bq;
            vkGetPhysicalDeviceFeatures2(p, &f2);
            if (!bq.bufferDeviceAddress || !aq.accelerationStructure || !rq.rayQuery) continue;

            bool coopOk = false;
            if (hasCoopExt && hasFp16Ext && has16BitExt && hasVmmExt) {
                VkPhysicalDeviceCooperativeMatrixFeaturesKHR cmf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
                VkPhysicalDeviceShaderFloat16Int8Features f16f{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
                VkPhysicalDevice16BitStorageFeatures s16f{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES};
                VkPhysicalDeviceVulkanMemoryModelFeatures vmmf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES};
                cmf.pNext = &f16f;
                f16f.pNext = &s16f;
                s16f.pNext = &vmmf;
                VkPhysicalDeviceFeatures2 cf2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
                cf2.pNext = &cmf;
                vkGetPhysicalDeviceFeatures2(p, &cf2);
                if (cmf.cooperativeMatrix && f16f.shaderFloat16 && s16f.storageBuffer16BitAccess &&
                    vmmf.vulkanMemoryModel && vmmf.vulkanMemoryModelDeviceScope) {
                    auto pfnGetCoop = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
                        vkGetInstanceProcAddr(instance_, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
                    if (pfnGetCoop) {
                        uint32_t propCount = 0;
                        pfnGetCoop(p, &propCount, nullptr);
                        std::vector<VkCooperativeMatrixPropertiesKHR> props(
                            propCount, {VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR});
                        if (propCount > 0 && pfnGetCoop(p, &propCount, props.data()) == VK_SUCCESS) {
                            for (const auto& mp : props) {
                                if (mp.MSize == 16u && mp.NSize == 16u && mp.KSize == 16u &&
                                    mp.AType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                                    mp.BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                                    mp.CType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                                    mp.ResultType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                                    mp.scope == VK_SCOPE_SUBGROUP_KHR) {
                                    coopOk = true;
                                    break;
                                }
                            }
                        }
                    }
                }
            }

            int score = 1;
            if (pr.vendorID == 0x1002) score += 100;
            if (pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) score += 50;
            if (score > bestScore) {
                bestScore = score;
                physical_ = p;
                deviceName_ = pr.deviceName;
                isIntegratedApu_ = (pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU);
                bestHasExtMemFd = hasExtMemFd;
                bestHasPciBusInfo = hasPciBusInfo;
                bestHasCoopMatrix = coopOk;
            }
        }
        coopMatrixSupported_ = bestHasCoopMatrix;
        stats_.neuralWmmaSupported = coopMatrixSupported_;
        if (!physical_) {
            throw std::runtime_error("no Vulkan physical device with VK_KHR_ray_query found");
        }
        if (bestHasPciBusInfo) {
            VkPhysicalDevicePCIBusInfoPropertiesEXT pciInfo{
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT};
            VkPhysicalDeviceProperties2 props2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
            props2.pNext = &pciInfo;
            vkGetPhysicalDeviceProperties2(physical_, &props2);
            char bdf[32];
            std::snprintf(
                bdf,
                sizeof(bdf),
                "%04x:%02x:%02x.%x",
                pciInfo.pciDomain & 0xFFFFu,
                pciInfo.pciBus & 0xFFu,
                pciInfo.pciDevice & 0xFFu,
                pciInfo.pciFunction & 0xFu);
            devicePciBusId_ = bdf;
        }
        stats_.deviceName = deviceName_;
        stats_.isIntegratedGpu = isIntegratedApu_;
        vkGetPhysicalDeviceMemoryProperties(physical_, &memProps_);

        uint32_t qc = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(physical_, &qc, nullptr);
        std::vector<VkQueueFamilyProperties> qs(qc);
        vkGetPhysicalDeviceQueueFamilyProperties(physical_, &qc, qs.data());
        for (uint32_t i = 0; i < qc; ++i) {
            if (qs[i].queueCount && (qs[i].queueFlags & VK_QUEUE_COMPUTE_BIT)) {
                queueFamily_ = i;
                if (qs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) break;
            }
        }
        if (queueFamily_ == UINT32_MAX) throw std::runtime_error("no Vulkan compute queue");

        std::vector<const char*> requiredExts = {
            VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
            VK_KHR_RAY_QUERY_EXTENSION_NAME,
            VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME,
        };
        if (bestHasExtMemFd) {
            requiredExts.push_back(VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME);
        }
        if (coopMatrixSupported_) {
            requiredExts.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
            requiredExts.push_back(VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME);
            requiredExts.push_back(VK_KHR_16BIT_STORAGE_EXTENSION_NAME);
            requiredExts.push_back(VK_KHR_VULKAN_MEMORY_MODEL_EXTENSION_NAME);
        }
        VkPhysicalDeviceBufferDeviceAddressFeatures be{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES};
        VkPhysicalDeviceAccelerationStructureFeaturesKHR ae{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
        VkPhysicalDeviceRayQueryFeaturesKHR re{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
        VkPhysicalDeviceDescriptorIndexingFeatures di{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES};
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR cme{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
        VkPhysicalDeviceShaderFloat16Int8Features f16e{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
        VkPhysicalDevice16BitStorageFeatures s16e{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES};
        VkPhysicalDeviceVulkanMemoryModelFeatures vmme{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES};
        be.bufferDeviceAddress = VK_TRUE;
        ae.accelerationStructure = VK_TRUE;
        re.rayQuery = VK_TRUE;
        di.shaderSampledImageArrayNonUniformIndexing = VK_TRUE;
        di.descriptorBindingPartiallyBound = VK_TRUE;
        be.pNext = &ae;
        ae.pNext = &re;
        re.pNext = &di;
        if (coopMatrixSupported_) {
            cme.cooperativeMatrix = VK_TRUE;
            f16e.shaderFloat16 = VK_TRUE;
            s16e.storageBuffer16BitAccess = VK_TRUE;
            vmme.vulkanMemoryModel = VK_TRUE;
            vmme.vulkanMemoryModelDeviceScope = VK_TRUE;
            di.pNext = &cme;
            cme.pNext = &f16e;
            f16e.pNext = &s16e;
            s16e.pNext = &vmme;
        }

        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qci.queueFamilyIndex = queueFamily_;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;

        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        dci.pNext = &be;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = static_cast<uint32_t>(requiredExts.size());
        dci.ppEnabledExtensionNames = requiredExts.data();
        check(vkCreateDevice(physical_, &dci, nullptr, &device_), "vkCreateDevice");
        vkGetDeviceQueue(device_, queueFamily_, 0, &queue_);

        createAS_ = loadProc<PFN_vkCreateAccelerationStructureKHR>("vkCreateAccelerationStructureKHR");
        destroyAS_ = loadProc<PFN_vkDestroyAccelerationStructureKHR>("vkDestroyAccelerationStructureKHR");
        getASSizes_ = loadProc<PFN_vkGetAccelerationStructureBuildSizesKHR>("vkGetAccelerationStructureBuildSizesKHR");
        cmdBuildAS_ = loadProc<PFN_vkCmdBuildAccelerationStructuresKHR>("vkCmdBuildAccelerationStructuresKHR");
        getASAddress_ = loadProc<PFN_vkGetAccelerationStructureDeviceAddressKHR>("vkGetAccelerationStructureDeviceAddressKHR");
        cmdWriteASProps_ = reinterpret_cast<PFN_vkCmdWriteAccelerationStructuresPropertiesKHR>(
            vkGetDeviceProcAddr(device_, "vkCmdWriteAccelerationStructuresPropertiesKHR"));
        cmdCopyAS_ = reinterpret_cast<PFN_vkCmdCopyAccelerationStructureKHR>(
            vkGetDeviceProcAddr(device_, "vkCmdCopyAccelerationStructureKHR"));
        if (bestHasExtMemFd) {
            getMemoryFd_ = reinterpret_cast<PFN_vkGetMemoryFdKHR>(
                vkGetDeviceProcAddr(device_, "vkGetMemoryFdKHR"));
            extMemFdSupported_ = (getMemoryFd_ != nullptr);
        }

        VkCommandPoolCreateInfo cp{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cp.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cp.queueFamilyIndex = queueFamily_;
        check(vkCreateCommandPool(device_, &cp, nullptr, &commandPool_), "vkCreateCommandPool");

        VkCommandBufferAllocateInfo ca{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ca.commandPool = commandPool_;
        ca.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ca.commandBufferCount = 1;
        check(vkAllocateCommandBuffers(device_, &ca, &cmd_), "vkAllocateCommandBuffers");

        VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        check(vkCreateFence(device_, &fi, nullptr, &fence_), "vkCreateFence");

        // Descriptor layout: 0=TLAS, 1..9=SSBO, 10=UBO, 11=SSBO, 12=bindless sampler2D[1024], 13..41=SSBO
        std::array<VkDescriptorSetLayoutBinding, 42> bindings{};
        bindings[0] = {0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        for (uint32_t i = 1; i <= 41; ++i) {
            if (i == 12) {
                bindings[i] = {
                    i,
                    VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                    kMaxTextures,
                    VK_SHADER_STAGE_COMPUTE_BIT,
                    nullptr,
                };
            } else {
                bindings[i] = {
                    i,
                    (i == 10) ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    1,
                    VK_SHADER_STAGE_COMPUTE_BIT,
                    nullptr,
                };
            }
        }

        std::array<VkDescriptorBindingFlags, 42> bindingFlags{};
        bindingFlags[12] = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT;
        VkDescriptorSetLayoutBindingFlagsCreateInfo bfci{
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO};
        bfci.bindingCount = static_cast<uint32_t>(bindingFlags.size());
        bfci.pBindingFlags = bindingFlags.data();

        VkDescriptorSetLayoutCreateInfo dl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dl.pNext = &bfci;
        dl.bindingCount = static_cast<uint32_t>(bindings.size());
        dl.pBindings = bindings.data();
        check(vkCreateDescriptorSetLayout(device_, &dl, nullptr, &descriptorLayout_), "vkCreateDescriptorSetLayout");

        std::array<VkDescriptorPoolSize, 4> psizes{{
            {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 2},
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 78},
            {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 2},
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kMaxTextures * 2},
        }};
        VkDescriptorPoolCreateInfo dp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dp.maxSets = 2;
        dp.poolSizeCount = static_cast<uint32_t>(psizes.size());
        dp.pPoolSizes = psizes.data();
        check(vkCreateDescriptorPool(device_, &dp, nullptr, &descriptorPool_), "vkCreateDescriptorPool");

        std::array<VkDescriptorSetLayout, 2> mainLayouts{descriptorLayout_, descriptorLayout_};
        VkDescriptorSetAllocateInfo da{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        da.descriptorPool = descriptorPool_;
        da.descriptorSetCount = 2;
        da.pSetLayouts = mainLayouts.data();
        check(vkAllocateDescriptorSets(device_, &da, descriptorSets_.data()), "vkAllocateDescriptorSets");

        VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pl.setLayoutCount = 1;
        pl.pSetLayouts = &descriptorLayout_;
        check(vkCreatePipelineLayout(device_, &pl, nullptr, &pipelineLayout_), "vkCreatePipelineLayout");

        auto words = readSpv(spirvPath);
        VkShaderModuleCreateInfo sm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        sm.codeSize = words.size() * 4;
        sm.pCode = words.data();
        check(vkCreateShaderModule(device_, &sm, nullptr, &shader_), "vkCreateShaderModule");

        VkPipelineShaderStageCreateInfo st{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        st.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        st.module = shader_;
        st.pName = "main";

        VkComputePipelineCreateInfo pi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        pi.stage = st;
        pi.layout = pipelineLayout_;
        check(vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &pi, nullptr, &pipeline_), "vkCreateComputePipelines");

        camUbo_ = makeBuffer(
            sizeof(GpuCameraParams),
            VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            true, false);

        // Hardware trilinear samplers for 2D surface textures (REPEAT) & equirectangular HDRI (CLAMP_TO_EDGE on V)
        VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        sci.magFilter = VK_FILTER_LINEAR;
        sci.minFilter = VK_FILTER_LINEAR;
        sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        sci.minLod = 0.0f;
        sci.maxLod = 16.0f;
        check(vkCreateSampler(device_, &sci, nullptr, &texSamplerRepeat_), "vkCreateSampler(repeat)");
        sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        check(vkCreateSampler(device_, &sci, nullptr, &texSamplerHdri_), "vkCreateSampler(hdri)");

        // Initialize default 1x1 white VkImage & dummy HDRI CDF buffers so descriptors are always valid
        const uint32_t defMeta[4] = {0u, 1u, 1u, (1u << 8u)};
        const float defCdf[6] = {0.0f, 1.0f, 1.0f, 0.0f, 1.0f, 1.0f};
        texMetaBuf_ = makeUploadSsbo(defMeta, sizeof(defMeta));
        TextureInput whiteTex{};
        whiteTex.width = 1;
        whiteTex.height = 1;
        whiteTex.isSrgb = false;
        whiteTex.rgba32f = {1.0f, 1.0f, 1.0f, 1.0f};
        uint32_t defMips = 1u;
        defaultTexture_ = createGpuTexture(whiteTex, false, defMips);
        envCdfBuf_ = makeUploadSsbo(defCdf, sizeof(defCdf));
        const int32_t dummyUdim = -1;
        udimTableBuf_ = makeUploadSsbo(&dummyUdim, sizeof(dummyUdim));
        GpuViewCamera dummyViewCam{};
        viewCamerasBuf_ = makeBuffer(
            sizeof(GpuViewCamera),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            true,
            false);
        std::memcpy(viewCamerasBuf_.mapped, &dummyViewCam, sizeof(dummyViewCam));
        flush(viewCamerasBuf_);

        // Persistent World-Space Radiance Hash-Grid Cache (262,144 cells = 10 MB VRAM) & Auto-Exposure state
        auto makeInitDevSsbo = [&](VkDeviceSize bytes) {
            return makeBuffer(
                bytes,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                false, false);
        };
        rcReadBuf_ = makeInitDevSsbo(VkDeviceSize(kRadianceCacheEntries) * 4u * sizeof(float));
        rcAccumBuf_ = makeInitDevSsbo(VkDeviceSize(kRadianceCacheEntries) * 4u * sizeof(uint32_t));
        rcTagsBuf_ = makeInitDevSsbo(VkDeviceSize(kRadianceCacheEntries) * 2u * sizeof(uint32_t));
        {
            std::array<uint32_t, 66> initExp{};
            float one = 1.0f;
            std::memcpy(&initExp[64], &one, sizeof(one));
            exposureBuf_ = makeUploadSsbo(initExp.data(), sizeof(initExp));
        }
        {
            const auto weightsF32 = buildDefaultNeuralDenoiseWeights();
            std::array<uint16_t, 816> weightsF16{};
            for (size_t i = 0; i < weightsF32.size(); ++i) {
                weightsF16[i] = encodeHalfBits(weightsF32[i]);
            }
            neuralWeightsBuf_ = makeUploadSsbo(weightsF16.data(), weightsF16.size() * sizeof(uint16_t));
        }

        // Helper to discover sibling v8.0 SPIR-V shaders alongside spirvPath without breaking C ABI signatures
        auto siblingSpv = [&](const char* filename) -> std::string {
            const size_t slash = spirvPath.find_last_of("/\\");
            const std::string dir = (slash == std::string::npos) ? std::string(".") : spirvPath.substr(0, slash);
            return dir + "/" + filename;
        };

        // Optional A-Trous Vulkan GPU denoiser pipeline
        if (!denoiseSpvPath.empty()) {
            std::ifstream checkFile(denoiseSpvPath, std::ios::binary);
            if (checkFile.good()) {
                initDenoiser(denoiseSpvPath);
            }
        }

        // Optional FXAA 3.11 Quality edge anti-aliasing pipeline
        if (!aaSpvPath.empty()) {
            std::ifstream checkAa(aaSpvPath, std::ios::binary);
            if (checkAa.good()) {
                initFxaa(aaSpvPath);
            }
        }

        // Optional Spatiotemporal ReSTIR-GI Spatial Reuse pipeline (Pass 1.5)
        if (!restirGiSpvPath.empty()) {
            std::ifstream checkRgi(restirGiSpvPath, std::ios::binary);
            if (checkRgi.good()) {
                initRestirGiSpatial(restirGiSpvPath);
            }
        }

        // Optional v8.0 sibling pipelines: Radiance Cache Resolve, Post-FX, TAAU, Specular ReSTIR, Neural WMMA/ALU, Wavefront
        {
            const std::string rcPath = siblingSpv("radeon-pathtracer-rc-resolve.comp.spv");
            if (std::ifstream(rcPath, std::ios::binary).good()) {
                initRcResolve(rcPath);
            }
            const std::string postPath = siblingSpv("radeon-pathtracer-post.comp.spv");
            if (std::ifstream(postPath, std::ios::binary).good()) {
                initPost(postPath);
            }
            const std::string taauPath = siblingSpv("radeon-pathtracer-taau.comp.spv");
            if (std::ifstream(taauPath, std::ios::binary).good()) {
                initTaau(taauPath);
            }
            const std::string specPath = siblingSpv("radeon-pathtracer-restir-spec.comp.spv");
            if (std::ifstream(specPath, std::ios::binary).good()) {
                initRestirSpec(specPath);
            }
            const std::string nWmmaPath = siblingSpv("radeon-pathtracer-neural-wmma.comp.spv");
            const std::string nAluPath = siblingSpv("radeon-pathtracer-neural-alu.comp.spv");
            if ((coopMatrixSupported_ && std::ifstream(nWmmaPath, std::ios::binary).good()) ||
                std::ifstream(nAluPath, std::ios::binary).good()) {
                initNeuralDenoiser(coopMatrixSupported_ ? nWmmaPath : std::string(), nAluPath);
            }
            const std::string wfRay = siblingSpv("radeon-pathtracer-wf-raygen.comp.spv");
            const std::string wfInt = siblingSpv("radeon-pathtracer-wf-intersect.comp.spv");
            const std::string wfSrt = siblingSpv("radeon-pathtracer-wf-sort.comp.spv");
            const std::string wfShd = siblingSpv("radeon-pathtracer-wf-shade.comp.spv");
            const std::string wfShw = siblingSpv("radeon-pathtracer-wf-shadow.comp.spv");
            const std::string wfRes = siblingSpv("radeon-pathtracer-wf-resolve.comp.spv");
            if (std::ifstream(wfRay, std::ios::binary).good() &&
                std::ifstream(wfInt, std::ios::binary).good() &&
                std::ifstream(wfSrt, std::ios::binary).good() &&
                std::ifstream(wfShd, std::ios::binary).good() &&
                std::ifstream(wfShw, std::ios::binary).good() &&
                std::ifstream(wfRes, std::ios::binary).good()) {
                initWavefront(wfRay, wfInt, wfSrt, wfShd, wfShw, wfRes);
            }
        }

        // Optional Intel OIDN 2.x AI Denoiser (dlopen -> native AMD HIP GPU or CPU)
        denoiserMode_ = isaac_radeon::envChoice(
            "ISAAC_RADEON_PT_DENOISER",
            denoiserMode_.c_str(),
            {"auto", "atrous", "neural", "neural-wmma", "neural-alu", "oidn", "oidn-always", "off"},
            "PT_VK");
        temporalEnabled_ = isaac_radeon::envBool("ISAAC_RADEON_PT_TEMPORAL", temporalEnabled_, "PT_VK");
        restirEnabled_ = isaac_radeon::envBool("ISAAC_RADEON_PT_RESTIR", restirEnabled_, "PT_VK");
        restirGiEnabled_ = isaac_radeon::envBool("ISAAC_RADEON_PT_RESTIR_GI", restirGiEnabled_, "PT_VK");
        restirGiSpatialEnabled_ =
            isaac_radeon::envBool("ISAAC_RADEON_PT_RESTIR_GI_SPATIAL", restirGiSpatialEnabled_, "PT_VK");
        restirSpecEnabled_ = isaac_radeon::envBool("ISAAC_RADEON_PT_RESTIR_SPEC", restirSpecEnabled_, "PT_VK");
        wavefrontMode_ = isaac_radeon::envChoice(
            "ISAAC_RADEON_PT_WAVEFRONT",
            wavefrontMode_.c_str(),
            {"0", "1", "off", "on", "auto", "true", "false"},
            "PT_VK");
        if (wavefrontMode_ == "true") wavefrontMode_ = "1";
        else if (wavefrontMode_ == "false") wavefrontMode_ = "0";
        fxaaEnabled_ = isaac_radeon::envBool("ISAAC_RADEON_PT_FXAA", fxaaEnabled_, "PT_VK");
        radianceCacheMode_ = isaac_radeon::envChoice(
            "ISAAC_RADEON_PT_RADIANCE_CACHE",
            radianceCacheMode_.c_str(),
            {"auto", "on", "off", "1", "0", "true", "false"},
            "PT_VK");
        if (radianceCacheMode_ == "1" || radianceCacheMode_ == "true") radianceCacheMode_ = "on";
        else if (radianceCacheMode_ == "0" || radianceCacheMode_ == "false") radianceCacheMode_ = "off";
        upscalerMode_ = isaac_radeon::envChoice(
            "ISAAC_RADEON_PT_UPSCALER",
            upscalerMode_.c_str(),
            {"taau", "spatial"},
            "PT_VK");
        const float parsedBloom = isaac_radeon::envFloat("ISAAC_RADEON_PT_BLOOM", -1.0f, 0.0f, 1.0f, "PT_VK");
        if (parsedBloom >= 0.0f) {
            bloomExplicit_ = true;
            bloomStrength_ = parsedBloom;
        }
        bloomThreshold_ = isaac_radeon::envFloat("ISAAC_RADEON_PT_BLOOM_THRESHOLD", bloomThreshold_, 0.5f, 20.0f, "PT_VK");
        autoExposureEnabled_ = isaac_radeon::envBool("ISAAC_RADEON_PT_AUTO_EXPOSURE", autoExposureEnabled_, "PT_VK");
        motionBlurScale_ = isaac_radeon::envFloat("ISAAC_RADEON_PT_MOTION_BLUR", motionBlurScale_, 0.0f, 1.0f, "PT_VK");
        renderScale_ = isaac_radeon::envFloat("ISAAC_RADEON_PT_RENDER_SCALE", renderScale_, 0.5f, 1.0f, "PT_VK");
        stats_.renderScale = renderScale_;
        blasCompactionEnabled_ =
            isaac_radeon::envBool("ISAAC_RADEON_PT_BLAS_COMPACTION", blasCompactionEnabled_, "PT_VK");
        if (isaac_radeon_trace_path()) {
            char escDev[192], escBdf[48], extra[512];
            isaac_radeon_json_escape(deviceName_.c_str(), escDev, sizeof(escDev));
            isaac_radeon_json_escape(devicePciBusId_.c_str(), escBdf, sizeof(escBdf));
            std::snprintf(
                extra,
                sizeof(extra),
                "\"device\":\"%s\",\"pci_bus_id\":\"%s\",\"is_igpu\":%s,\"ext_mem_fd\":%s,\"render_scale\":%.3f",
                escDev,
                escBdf,
                isIntegratedApu_ ? "true" : "false",
                extMemFdSupported_ ? "true" : "false",
                static_cast<double>(renderScale_));
            isaac_radeon_trace_event("PT_VK", "device_selected", extra);
        }
        if (denoiserMode_ != "atrous" && denoiserMode_ != "off") {
            const bool preferHip = (denoiserMode_ != "oidn-cpu");
            oidn_.init(preferHip);
        }
    }

    void initDenoiser(const std::string& denoiseSpvPath) {
        std::array<VkDescriptorSetLayoutBinding, 10> dbs{};
        for (uint32_t i = 0; i < 10; ++i) {
            dbs[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        }
        VkDescriptorSetLayoutCreateInfo dl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dl.bindingCount = 10;
        dl.pBindings = dbs.data();
        check(vkCreateDescriptorSetLayout(device_, &dl, nullptr, &denoiseLayout_), "denoise layout");

        VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 40};
        VkDescriptorPoolCreateInfo dp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dp.maxSets = 4;
        dp.poolSizeCount = 1;
        dp.pPoolSizes = &dps;
        check(vkCreateDescriptorPool(device_, &dp, nullptr, &denoisePool_), "denoise pool");

        std::array<VkDescriptorSetLayout, 4> layouts{denoiseLayout_, denoiseLayout_, denoiseLayout_, denoiseLayout_};
        VkDescriptorSetAllocateInfo da{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        da.descriptorPool = denoisePool_;
        da.descriptorSetCount = 4;
        da.pSetLayouts = layouts.data();
        check(vkAllocateDescriptorSets(device_, &da, denoiseSets_.data()), "denoise sets");

        VkPushConstantRange pcr{};
        pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pcr.offset = 0;
        pcr.size = sizeof(DenoisePushConstants);

        VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pl.setLayoutCount = 1;
        pl.pSetLayouts = &denoiseLayout_;
        pl.pushConstantRangeCount = 1;
        pl.pPushConstantRanges = &pcr;
        check(vkCreatePipelineLayout(device_, &pl, nullptr, &denoisePipelineLayout_), "denoise pipeline layout");

        auto words = readSpv(denoiseSpvPath);
        VkShaderModuleCreateInfo sm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        sm.codeSize = words.size() * 4;
        sm.pCode = words.data();
        check(vkCreateShaderModule(device_, &sm, nullptr, &denoiseShader_), "denoise shader");

        VkPipelineShaderStageCreateInfo st{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        st.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        st.module = denoiseShader_;
        st.pName = "main";

        VkComputePipelineCreateInfo pi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        pi.stage = st;
        pi.layout = denoisePipelineLayout_;
        check(vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &pi, nullptr, &denoisePipeline_), "denoise pipeline");
    }

    void initFxaa(const std::string& aaSpvPath) {
        std::array<VkDescriptorSetLayoutBinding, 2> bindings{};
        for (uint32_t i = 0; i < 2; ++i) {
            bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        }
        VkDescriptorSetLayoutCreateInfo dl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dl.bindingCount = 2;
        dl.pBindings = bindings.data();
        check(vkCreateDescriptorSetLayout(device_, &dl, nullptr, &aaLayout_), "aa layout");

        VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 8};
        VkDescriptorPoolCreateInfo dp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dp.maxSets = 4;
        dp.poolSizeCount = 1;
        dp.pPoolSizes = &dps;
        check(vkCreateDescriptorPool(device_, &dp, nullptr, &aaPool_), "aa pool");

        std::array<VkDescriptorSetLayout, 4> layouts{aaLayout_, aaLayout_, aaLayout_, aaLayout_};
        VkDescriptorSetAllocateInfo da{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        da.descriptorPool = aaPool_;
        da.descriptorSetCount = 4;
        da.pSetLayouts = layouts.data();
        check(vkAllocateDescriptorSets(device_, &da, aaSets_.data()), "aa sets");

        VkPushConstantRange pcr{};
        pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pcr.offset = 0;
        pcr.size = sizeof(FxaaPushConstants);

        VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pl.setLayoutCount = 1;
        pl.pSetLayouts = &aaLayout_;
        pl.pushConstantRangeCount = 1;
        pl.pPushConstantRanges = &pcr;
        check(vkCreatePipelineLayout(device_, &pl, nullptr, &aaPipelineLayout_), "aa pipeline layout");

        auto words = readSpv(aaSpvPath);
        VkShaderModuleCreateInfo sm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        sm.codeSize = words.size() * 4;
        sm.pCode = words.data();
        check(vkCreateShaderModule(device_, &sm, nullptr, &aaShader_), "aa shader");

        VkPipelineShaderStageCreateInfo st{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        st.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        st.module = aaShader_;
        st.pName = "main";

        VkComputePipelineCreateInfo pi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        pi.stage = st;
        pi.layout = aaPipelineLayout_;
        check(vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &pi, nullptr, &aaPipeline_), "aa pipeline");
    }

    void initRestirGiSpatial(const std::string& restirGiSpvPath) {
        std::array<VkDescriptorSetLayoutBinding, 10> bindings{};
        bindings[0] = {0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        for (uint32_t i = 1; i < 10; ++i) {
            bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        }
        VkDescriptorSetLayoutCreateInfo dl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dl.bindingCount = 10;
        dl.pBindings = bindings.data();
        check(vkCreateDescriptorSetLayout(device_, &dl, nullptr, &giSpatialLayout_), "restir-gi spatial layout");

        std::array<VkDescriptorPoolSize, 2> dps{{
            {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 2},
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 18},
        }};
        VkDescriptorPoolCreateInfo dp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dp.maxSets = 2;
        dp.poolSizeCount = static_cast<uint32_t>(dps.size());
        dp.pPoolSizes = dps.data();
        check(vkCreateDescriptorPool(device_, &dp, nullptr, &giSpatialPool_), "restir-gi spatial pool");

        std::array<VkDescriptorSetLayout, 2> giLayouts{giSpatialLayout_, giSpatialLayout_};
        VkDescriptorSetAllocateInfo da{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        da.descriptorPool = giSpatialPool_;
        da.descriptorSetCount = 2;
        da.pSetLayouts = giLayouts.data();
        check(vkAllocateDescriptorSets(device_, &da, giSpatialSets_.data()), "restir-gi spatial set");

        VkPushConstantRange pcr{};
        pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pcr.offset = 0;
        pcr.size = sizeof(RestirGiPushConstants);

        VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pl.setLayoutCount = 1;
        pl.pSetLayouts = &giSpatialLayout_;
        pl.pushConstantRangeCount = 1;
        pl.pPushConstantRanges = &pcr;
        check(
            vkCreatePipelineLayout(device_, &pl, nullptr, &giSpatialPipelineLayout_),
            "restir-gi spatial pipeline layout");

        auto words = readSpv(restirGiSpvPath);
        VkShaderModuleCreateInfo sm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        sm.codeSize = words.size() * 4;
        sm.pCode = words.data();
        check(vkCreateShaderModule(device_, &sm, nullptr, &giSpatialShader_), "restir-gi spatial shader");

        VkPipelineShaderStageCreateInfo st{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        st.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        st.module = giSpatialShader_;
        st.pName = "main";

        VkComputePipelineCreateInfo pi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        pi.stage = st;
        pi.layout = giSpatialPipelineLayout_;
        check(
            vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &pi, nullptr, &giSpatialPipeline_),
            "restir-gi spatial pipeline");
    }

    void initRcResolve(const std::string& rcSpvPath) {
        std::array<VkDescriptorSetLayoutBinding, 3> bindings{};
        for (uint32_t i = 0; i < 3; ++i) {
            bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        }
        VkDescriptorSetLayoutCreateInfo dl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dl.bindingCount = 3;
        dl.pBindings = bindings.data();
        check(vkCreateDescriptorSetLayout(device_, &dl, nullptr, &rcResolveLayout_), "rc resolve layout");

        VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3};
        VkDescriptorPoolCreateInfo dp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dp.maxSets = 1;
        dp.poolSizeCount = 1;
        dp.pPoolSizes = &dps;
        check(vkCreateDescriptorPool(device_, &dp, nullptr, &rcResolvePool_), "rc resolve pool");

        VkDescriptorSetAllocateInfo da{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        da.descriptorPool = rcResolvePool_;
        da.descriptorSetCount = 1;
        da.pSetLayouts = &rcResolveLayout_;
        check(vkAllocateDescriptorSets(device_, &da, &rcResolveSet_), "rc resolve set");

        std::array<VkDescriptorBufferInfo, 3> rbis{{
            {rcReadBuf_.buffer, 0, rcReadBuf_.size},
            {rcAccumBuf_.buffer, 0, rcAccumBuf_.size},
            {rcTagsBuf_.buffer, 0, rcTagsBuf_.size},
        }};
        std::array<VkWriteDescriptorSet, 3> rw{};
        for (uint32_t b = 0; b < 3; ++b) {
            rw[b].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            rw[b].dstSet = rcResolveSet_;
            rw[b].dstBinding = b;
            rw[b].descriptorCount = 1;
            rw[b].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            rw[b].pBufferInfo = &rbis[b];
        }
        vkUpdateDescriptorSets(device_, 3, rw.data(), 0, nullptr);

        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(RcResolvePushConstants)};
        VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pl.setLayoutCount = 1;
        pl.pSetLayouts = &rcResolveLayout_;
        pl.pushConstantRangeCount = 1;
        pl.pPushConstantRanges = &pcr;
        check(vkCreatePipelineLayout(device_, &pl, nullptr, &rcResolvePipelineLayout_), "rc resolve pipeline layout");

        auto words = readSpv(rcSpvPath);
        VkShaderModuleCreateInfo sm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        sm.codeSize = words.size() * 4;
        sm.pCode = words.data();
        check(vkCreateShaderModule(device_, &sm, nullptr, &rcResolveShader_), "rc resolve shader");

        VkPipelineShaderStageCreateInfo st{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        st.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        st.module = rcResolveShader_;
        st.pName = "main";
        VkComputePipelineCreateInfo pi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        pi.stage = st;
        pi.layout = rcResolvePipelineLayout_;
        check(vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &pi, nullptr, &rcResolvePipeline_), "rc resolve pipeline");
    }

    void initPost(const std::string& postSpvPath) {
        std::array<VkDescriptorSetLayoutBinding, 7> bindings{};
        for (uint32_t i = 0; i < 7; ++i) {
            bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        }
        VkDescriptorSetLayoutCreateInfo dl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dl.bindingCount = 7;
        dl.pBindings = bindings.data();
        check(vkCreateDescriptorSetLayout(device_, &dl, nullptr, &postLayout_), "post layout");

        VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 21};
        VkDescriptorPoolCreateInfo dp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dp.maxSets = 3;
        dp.poolSizeCount = 1;
        dp.pPoolSizes = &dps;
        check(vkCreateDescriptorPool(device_, &dp, nullptr, &postPool_), "post pool");

        std::array<VkDescriptorSetLayout, 3> layouts{postLayout_, postLayout_, postLayout_};
        VkDescriptorSetAllocateInfo da{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        da.descriptorPool = postPool_;
        da.descriptorSetCount = 3;
        da.pSetLayouts = layouts.data();
        check(vkAllocateDescriptorSets(device_, &da, postSets_.data()), "post sets");

        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PostPushConstants)};
        VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pl.setLayoutCount = 1;
        pl.pSetLayouts = &postLayout_;
        pl.pushConstantRangeCount = 1;
        pl.pPushConstantRanges = &pcr;
        check(vkCreatePipelineLayout(device_, &pl, nullptr, &postPipelineLayout_), "post pipeline layout");

        auto words = readSpv(postSpvPath);
        VkShaderModuleCreateInfo sm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        sm.codeSize = words.size() * 4;
        sm.pCode = words.data();
        check(vkCreateShaderModule(device_, &sm, nullptr, &postShader_), "post shader");

        VkPipelineShaderStageCreateInfo st{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        st.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        st.module = postShader_;
        st.pName = "main";
        VkComputePipelineCreateInfo pi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        pi.stage = st;
        pi.layout = postPipelineLayout_;
        check(vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &pi, nullptr, &postPipeline_), "post pipeline");
    }

    void initTaau(const std::string& taauSpvPath) {
        std::array<VkDescriptorSetLayoutBinding, 8> bindings{};
        for (uint32_t i = 0; i < 8; ++i) {
            bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        }
        VkDescriptorSetLayoutCreateInfo dl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dl.bindingCount = 8;
        dl.pBindings = bindings.data();
        check(vkCreateDescriptorSetLayout(device_, &dl, nullptr, &taauLayout_), "taau layout");

        VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 64};
        VkDescriptorPoolCreateInfo dp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dp.maxSets = 8;
        dp.poolSizeCount = 1;
        dp.pPoolSizes = &dps;
        check(vkCreateDescriptorPool(device_, &dp, nullptr, &taauPool_), "taau pool");

        std::array<VkDescriptorSetLayout, 8> layouts{
            taauLayout_, taauLayout_, taauLayout_, taauLayout_,
            taauLayout_, taauLayout_, taauLayout_, taauLayout_};
        VkDescriptorSetAllocateInfo da{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        da.descriptorPool = taauPool_;
        da.descriptorSetCount = 8;
        da.pSetLayouts = layouts.data();
        check(vkAllocateDescriptorSets(device_, &da, taauSets_.data()), "taau sets");

        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(TaauPushConstants)};
        VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pl.setLayoutCount = 1;
        pl.pSetLayouts = &taauLayout_;
        pl.pushConstantRangeCount = 1;
        pl.pPushConstantRanges = &pcr;
        check(vkCreatePipelineLayout(device_, &pl, nullptr, &taauPipelineLayout_), "taau pipeline layout");

        auto words = readSpv(taauSpvPath);
        VkShaderModuleCreateInfo sm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        sm.codeSize = words.size() * 4;
        sm.pCode = words.data();
        check(vkCreateShaderModule(device_, &sm, nullptr, &taauShader_), "taau shader");

        VkPipelineShaderStageCreateInfo st{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        st.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        st.module = taauShader_;
        st.pName = "main";
        VkComputePipelineCreateInfo pi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        pi.stage = st;
        pi.layout = taauPipelineLayout_;
        check(vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &pi, nullptr, &taauPipeline_), "taau pipeline");
    }

    void initRestirSpec(const std::string& specSpvPath) {
        std::array<VkDescriptorSetLayoutBinding, 10> bindings{};
        bindings[0] = {0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        for (uint32_t i = 1; i <= 8; ++i) {
            bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        }
        bindings[9] = {9, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo dl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dl.bindingCount = 10;
        dl.pBindings = bindings.data();
        check(vkCreateDescriptorSetLayout(device_, &dl, nullptr, &specResLayout_), "restir-spec layout");

        std::array<VkDescriptorPoolSize, 3> dps{{
            {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 2},
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 16},
            {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 2},
        }};
        VkDescriptorPoolCreateInfo dp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dp.maxSets = 2;
        dp.poolSizeCount = static_cast<uint32_t>(dps.size());
        dp.pPoolSizes = dps.data();
        check(vkCreateDescriptorPool(device_, &dp, nullptr, &specResPool_), "restir-spec pool");

        std::array<VkDescriptorSetLayout, 2> layouts{specResLayout_, specResLayout_};
        VkDescriptorSetAllocateInfo da{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        da.descriptorPool = specResPool_;
        da.descriptorSetCount = 2;
        da.pSetLayouts = layouts.data();
        check(vkAllocateDescriptorSets(device_, &da, specResSets_.data()), "restir-spec sets");

        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(RestirSpecPushConstants)};
        VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pl.setLayoutCount = 1;
        pl.pSetLayouts = &specResLayout_;
        pl.pushConstantRangeCount = 1;
        pl.pPushConstantRanges = &pcr;
        check(vkCreatePipelineLayout(device_, &pl, nullptr, &specResPipelineLayout_), "restir-spec pipeline layout");

        auto words = readSpv(specSpvPath);
        VkShaderModuleCreateInfo sm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        sm.codeSize = words.size() * 4;
        sm.pCode = words.data();
        check(vkCreateShaderModule(device_, &sm, nullptr, &specResShader_), "restir-spec shader");

        VkPipelineShaderStageCreateInfo st{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        st.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        st.module = specResShader_;
        st.pName = "main";
        VkComputePipelineCreateInfo pi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        pi.stage = st;
        pi.layout = specResPipelineLayout_;
        check(vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &pi, nullptr, &specResPipeline_), "restir-spec pipeline");
    }

    void initNeuralDenoiser(const std::string& wmmaSpvPath, const std::string& aluSpvPath) {
        std::array<VkDescriptorSetLayoutBinding, 10> bindings{};
        for (uint32_t i = 0; i < 10; ++i) {
            bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        }
        VkDescriptorSetLayoutCreateInfo dl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dl.bindingCount = 10;
        dl.pBindings = bindings.data();
        check(vkCreateDescriptorSetLayout(device_, &dl, nullptr, &neuralLayout_), "neural layout");

        VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 20};
        VkDescriptorPoolCreateInfo dp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dp.maxSets = 2;
        dp.poolSizeCount = 1;
        dp.pPoolSizes = &dps;
        check(vkCreateDescriptorPool(device_, &dp, nullptr, &neuralPool_), "neural pool");

        std::array<VkDescriptorSetLayout, 2> layouts{neuralLayout_, neuralLayout_};
        VkDescriptorSetAllocateInfo da{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        da.descriptorPool = neuralPool_;
        da.descriptorSetCount = 2;
        da.pSetLayouts = layouts.data();
        check(vkAllocateDescriptorSets(device_, &da, neuralSets_.data()), "neural sets");

        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(NeuralDenoisePushConstants)};
        VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pl.setLayoutCount = 1;
        pl.pSetLayouts = &neuralLayout_;
        pl.pushConstantRangeCount = 1;
        pl.pPushConstantRanges = &pcr;
        check(vkCreatePipelineLayout(device_, &pl, nullptr, &neuralPipelineLayout_), "neural pipeline layout");

        auto buildPipe = [&](const std::string& path, VkShaderModule& mod, VkPipeline& pipe, const char* tag) {
            if (path.empty() || !std::ifstream(path, std::ios::binary).good()) return;
            auto words = readSpv(path);
            VkShaderModuleCreateInfo sm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            sm.codeSize = words.size() * 4;
            sm.pCode = words.data();
            check(vkCreateShaderModule(device_, &sm, nullptr, &mod), tag);
            VkPipelineShaderStageCreateInfo st{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
            st.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            st.module = mod;
            st.pName = "main";
            VkComputePipelineCreateInfo pi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
            pi.stage = st;
            pi.layout = neuralPipelineLayout_;
            check(vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &pi, nullptr, &pipe), tag);
        };
        buildPipe(wmmaSpvPath, neuralWmmaShader_, neuralWmmaPipeline_, "neural-wmma");
        buildPipe(aluSpvPath, neuralAluShader_, neuralAluPipeline_, "neural-alu");
    }

    void initWavefront(
        const std::string& rayPath,
        const std::string& intPath,
        const std::string& srtPath,
        const std::string& shdPath,
        const std::string& shwPath,
        const std::string& resPath) {
        auto buildSimple = [&](
            const std::vector<VkDescriptorSetLayoutBinding>& bds,
            const std::vector<VkDescriptorBindingFlags>& bflags,
            uint32_t numSets,
            uint32_t pushBytes,
            const std::string& spvFile,
            VkDescriptorSetLayout& outLayout,
            VkDescriptorPool& outPool,
            VkDescriptorSet* outSets,
            VkPipelineLayout& outPipeLayout,
            VkShaderModule& outMod,
            VkPipeline& outPipe,
            const char* tag) {
            VkDescriptorSetLayoutBindingFlagsCreateInfo bfci{
                VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO};
            bfci.bindingCount = static_cast<uint32_t>(bflags.size());
            bfci.pBindingFlags = bflags.data();
            VkDescriptorSetLayoutCreateInfo dl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
            if (!bflags.empty()) dl.pNext = &bfci;
            dl.bindingCount = static_cast<uint32_t>(bds.size());
            dl.pBindings = bds.data();
            check(vkCreateDescriptorSetLayout(device_, &dl, nullptr, &outLayout), tag);

            uint32_t nSsbo = 0, nUbo = 0, nAs = 0, nImg = 0;
            for (const auto& b : bds) {
                if (b.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER) nSsbo += b.descriptorCount;
                else if (b.descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER) nUbo += b.descriptorCount;
                else if (b.descriptorType == VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR) nAs += b.descriptorCount;
                else if (b.descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) nImg += b.descriptorCount;
            }
            std::vector<VkDescriptorPoolSize> pss;
            if (nSsbo) pss.push_back({VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nSsbo * numSets});
            if (nUbo) pss.push_back({VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nUbo * numSets});
            if (nAs) pss.push_back({VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, nAs * numSets});
            if (nImg) pss.push_back({VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, nImg * numSets});
            VkDescriptorPoolCreateInfo dp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
            dp.maxSets = numSets;
            dp.poolSizeCount = static_cast<uint32_t>(pss.size());
            dp.pPoolSizes = pss.data();
            check(vkCreateDescriptorPool(device_, &dp, nullptr, &outPool), tag);

            std::vector<VkDescriptorSetLayout> lays(numSets, outLayout);
            VkDescriptorSetAllocateInfo da{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
            da.descriptorPool = outPool;
            da.descriptorSetCount = numSets;
            da.pSetLayouts = lays.data();
            check(vkAllocateDescriptorSets(device_, &da, outSets), tag);

            VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, pushBytes};
            VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
            pl.setLayoutCount = 1;
            pl.pSetLayouts = &outLayout;
            if (pushBytes > 0u) {
                pl.pushConstantRangeCount = 1;
                pl.pPushConstantRanges = &pcr;
            }
            check(vkCreatePipelineLayout(device_, &pl, nullptr, &outPipeLayout), tag);

            auto words = readSpv(spvFile);
            VkShaderModuleCreateInfo sm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            sm.codeSize = words.size() * 4;
            sm.pCode = words.data();
            check(vkCreateShaderModule(device_, &sm, nullptr, &outMod), tag);

            VkPipelineShaderStageCreateInfo st{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
            st.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            st.module = outMod;
            st.pName = "main";
            VkComputePipelineCreateInfo pi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
            pi.stage = st;
            pi.layout = outPipeLayout;
            check(vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &pi, nullptr, &outPipe), tag);
        };

        // 1. wf-raygen (0=UBO, 1..5=SSBO)
        {
            std::vector<VkDescriptorSetLayoutBinding> b(6);
            b[0] = {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
            for (uint32_t i = 1; i < 6; ++i) b[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
            buildSimple(b, {}, 1, sizeof(WfPushConstants), rayPath, wfRaygenLayout_, wfRaygenPool_, &wfRaygenSet_, wfRaygenPipelineLayout_, wfRaygenShader_, wfRaygenPipeline_, "wf-raygen");
        }
        // 2. wf-intersect (0=TLAS, 1=UBO, 2..4=SSBO, 5=textures, 6..9=SSBO)
        {
            std::vector<VkDescriptorSetLayoutBinding> b(10);
            std::vector<VkDescriptorBindingFlags> fl(10, 0);
            b[0] = {0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
            b[1] = {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
            for (uint32_t i = 2; i < 10; ++i) {
                if (i == 5) {
                    b[i] = {i, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kMaxTextures, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
                    fl[i] = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT;
                } else {
                    b[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
                }
            }
            buildSimple(b, fl, 2, sizeof(WfPushConstants), intPath, wfIntersectLayout_, wfIntersectPool_, wfIntersectSets_.data(), wfIntersectPipelineLayout_, wfIntersectShader_, wfIntersectPipeline_, "wf-intersect");
        }
        // 3. wf-sort (0..2=SSBO)
        {
            std::vector<VkDescriptorSetLayoutBinding> b(3);
            for (uint32_t i = 0; i < 3; ++i) b[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
            buildSimple(b, {}, 1, sizeof(WfPushConstants), srtPath, wfSortLayout_, wfSortPool_, &wfSortSet_, wfSortPipelineLayout_, wfSortShader_, wfSortPipeline_, "wf-sort");
        }
        // 4. wf-shade (0=UBO, 1..10=SSBO, 11=textures, 12..28=SSBO)
        {
            std::vector<VkDescriptorSetLayoutBinding> b(29);
            std::vector<VkDescriptorBindingFlags> fl(29, 0);
            b[0] = {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
            for (uint32_t i = 1; i < 29; ++i) {
                if (i == 11) {
                    b[i] = {i, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kMaxTextures, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
                    fl[i] = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT;
                } else {
                    b[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
                }
            }
            buildSimple(b, fl, 2, sizeof(WfPushConstants), shdPath, wfShadeLayout_, wfShadePool_, wfShadeSets_.data(), wfShadePipelineLayout_, wfShadeShader_, wfShadePipeline_, "wf-shade");
        }
        // 5. wf-shadow (0=TLAS, 1..3=SSBO)
        {
            std::vector<VkDescriptorSetLayoutBinding> b(4);
            b[0] = {0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
            for (uint32_t i = 1; i < 4; ++i) b[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
            buildSimple(b, {}, 1, 0u, shwPath, wfShadowLayout_, wfShadowPool_, &wfShadowSet_, wfShadowPipelineLayout_, wfShadowShader_, wfShadowPipeline_, "wf-shadow");
        }
        // 6. wf-resolve (0=UBO, 1..20=SSBO)
        {
            std::vector<VkDescriptorSetLayoutBinding> b(21);
            b[0] = {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
            for (uint32_t i = 1; i < 21; ++i) b[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
            buildSimple(b, {}, 2, 0u, resPath, wfResolveLayout_, wfResolvePool_, wfResolveSets_.data(), wfResolvePipelineLayout_, wfResolveShader_, wfResolvePipeline_, "wf-resolve");
        }
        wavefrontReady_ = true;
    }

    void cleanup() {
        if (!device_) {
            if (instance_) vkDestroyInstance(instance_, nullptr);
            instance_ = VK_NULL_HANDLE;
            return;
        }
        vkDeviceWaitIdle(device_);
        clearScene();
        clearTextures();
        destroyGpuTexture(defaultTexture_);
        if (texSamplerHdri_) { vkDestroySampler(device_, texSamplerHdri_, nullptr); texSamplerHdri_ = VK_NULL_HANDLE; }
        if (texSamplerRepeat_) { vkDestroySampler(device_, texSamplerRepeat_, nullptr); texSamplerRepeat_ = VK_NULL_HANDLE; }
        freeBuffer(viewCamerasBuf_);
        freeBuffer(udimTableBuf_);
        freeBuffer(envCdfBuf_);
        freeBuffer(texMetaBuf_);
        freeBuffer(camUbo_);
        freeBuffer(wfPixStateBuf_);
        freeBuffer(wfPixGbufBuf_);
        freeBuffer(wfPixQBuf_);
        freeBuffer(wfShadowBuf_);
        freeBuffer(wfSortedHitBuf_);
        freeBuffer(wfHitBuf_);
        freeBuffer(wfRayBuf_[1]);
        freeBuffer(wfRayBuf_[0]);
        freeBuffer(wfCountersBuf_);
        freeBuffer(spatialSpecResBuf_);
        freeBuffer(curSpecResBuf_);
        freeBuffer(neuralWeightsBuf_);
        freeBuffer(rcTagsBuf_);
        freeBuffer(rcAccumBuf_);
        freeBuffer(rcReadBuf_);
        freeBuffer(taauHistBuf_[1]);
        freeBuffer(taauHistBuf_[0]);
        freeBuffer(exposureBuf_);
        freeBuffer(bloomPongBuf_);
        freeBuffer(bloomPingBuf_);
        freeBuffer(postOutBuf_);
        freeBuffer(motionVecBuf_);
        freeBuffer(prevIdsBuf_);
        freeBuffer(outIdsBuf_);
        freeBuffer(outDepthBuf_);
        freeBuffer(outColorBuf_);
        freeBuffer(stageIdsBuf_);
        freeBuffer(stageDepthBuf_);
        freeBuffer(stageHalfBuf_);
        freeBuffer(stageNormalBuf_);
        freeBuffer(stageAlbedoBuf_);
        freeBuffer(stageColorBuf_);
        freeBuffer(prevGiReservoirsBuf_);
        freeBuffer(spatialGiReservoirsBuf_);
        freeBuffer(curGiReservoirsBuf_);
        freeBuffer(prevReservoirsBuf_);
        freeBuffer(curReservoirsBuf_);
        freeBuffer(prevMomentsBuf_);
        freeBuffer(momentsBuf_);
        freeBuffer(gbufAlbedoBuf_);
        freeBuffer(prevGbufNormalDepthBuf_);
        freeBuffer(gbufNormalDepthBuf_);
        freeBuffer(denoiseSpecPongBuf_);
        freeBuffer(denoiseSpecPingBuf_);
        freeBuffer(denoisePongBuf_);
        freeBuffer(denoisePingBuf_);
        freeBuffer(gbufSpecAlbedoBuf_);
        freeBuffer(emitGbufBuf_);
        freeBuffer(prevSpecAccumBuf_);
        freeBuffer(specAccumBuf_);
        freeBuffer(prevDiffAccumBuf_);
        freeBuffer(diffAccumBuf_);
        freeBuffer(accumBuf_);
        auto destroyPipe = [&](VkPipeline& p, VkShaderModule& s, VkPipelineLayout& pl, VkDescriptorPool& dp, VkDescriptorSetLayout& dl) {
            if (p) vkDestroyPipeline(device_, p, nullptr);
            if (s) vkDestroyShaderModule(device_, s, nullptr);
            if (pl) vkDestroyPipelineLayout(device_, pl, nullptr);
            if (dp) vkDestroyDescriptorPool(device_, dp, nullptr);
            if (dl) vkDestroyDescriptorSetLayout(device_, dl, nullptr);
        };
        destroyPipe(wfResolvePipeline_, wfResolveShader_, wfResolvePipelineLayout_, wfResolvePool_, wfResolveLayout_);
        destroyPipe(wfShadowPipeline_, wfShadowShader_, wfShadowPipelineLayout_, wfShadowPool_, wfShadowLayout_);
        destroyPipe(wfShadePipeline_, wfShadeShader_, wfShadePipelineLayout_, wfShadePool_, wfShadeLayout_);
        destroyPipe(wfSortPipeline_, wfSortShader_, wfSortPipelineLayout_, wfSortPool_, wfSortLayout_);
        destroyPipe(wfIntersectPipeline_, wfIntersectShader_, wfIntersectPipelineLayout_, wfIntersectPool_, wfIntersectLayout_);
        destroyPipe(wfRaygenPipeline_, wfRaygenShader_, wfRaygenPipelineLayout_, wfRaygenPool_, wfRaygenLayout_);
        if (neuralWmmaPipeline_) vkDestroyPipeline(device_, neuralWmmaPipeline_, nullptr);
        if (neuralWmmaShader_) vkDestroyShaderModule(device_, neuralWmmaShader_, nullptr);
        if (neuralAluPipeline_) vkDestroyPipeline(device_, neuralAluPipeline_, nullptr);
        if (neuralAluShader_) vkDestroyShaderModule(device_, neuralAluShader_, nullptr);
        if (neuralPipelineLayout_) vkDestroyPipelineLayout(device_, neuralPipelineLayout_, nullptr);
        if (neuralPool_) vkDestroyDescriptorPool(device_, neuralPool_, nullptr);
        if (neuralLayout_) vkDestroyDescriptorSetLayout(device_, neuralLayout_, nullptr);
        destroyPipe(specResPipeline_, specResShader_, specResPipelineLayout_, specResPool_, specResLayout_);
        if (taauPipeline_) vkDestroyPipeline(device_, taauPipeline_, nullptr);
        if (taauShader_) vkDestroyShaderModule(device_, taauShader_, nullptr);
        if (taauPipelineLayout_) vkDestroyPipelineLayout(device_, taauPipelineLayout_, nullptr);
        if (taauPool_) vkDestroyDescriptorPool(device_, taauPool_, nullptr);
        if (taauLayout_) vkDestroyDescriptorSetLayout(device_, taauLayout_, nullptr);
        if (postPipeline_) vkDestroyPipeline(device_, postPipeline_, nullptr);
        if (postShader_) vkDestroyShaderModule(device_, postShader_, nullptr);
        if (postPipelineLayout_) vkDestroyPipelineLayout(device_, postPipelineLayout_, nullptr);
        if (postPool_) vkDestroyDescriptorPool(device_, postPool_, nullptr);
        if (postLayout_) vkDestroyDescriptorSetLayout(device_, postLayout_, nullptr);
        if (rcResolvePipeline_) vkDestroyPipeline(device_, rcResolvePipeline_, nullptr);
        if (rcResolveShader_) vkDestroyShaderModule(device_, rcResolveShader_, nullptr);
        if (rcResolvePipelineLayout_) vkDestroyPipelineLayout(device_, rcResolvePipelineLayout_, nullptr);
        if (rcResolvePool_) vkDestroyDescriptorPool(device_, rcResolvePool_, nullptr);
        if (rcResolveLayout_) vkDestroyDescriptorSetLayout(device_, rcResolveLayout_, nullptr);
        if (giSpatialPipeline_) vkDestroyPipeline(device_, giSpatialPipeline_, nullptr);
        if (giSpatialShader_) vkDestroyShaderModule(device_, giSpatialShader_, nullptr);
        if (giSpatialPipelineLayout_) vkDestroyPipelineLayout(device_, giSpatialPipelineLayout_, nullptr);
        if (giSpatialPool_) vkDestroyDescriptorPool(device_, giSpatialPool_, nullptr);
        if (giSpatialLayout_) vkDestroyDescriptorSetLayout(device_, giSpatialLayout_, nullptr);
        if (aaPipeline_) vkDestroyPipeline(device_, aaPipeline_, nullptr);
        if (aaShader_) vkDestroyShaderModule(device_, aaShader_, nullptr);
        if (aaPipelineLayout_) vkDestroyPipelineLayout(device_, aaPipelineLayout_, nullptr);
        if (aaPool_) vkDestroyDescriptorPool(device_, aaPool_, nullptr);
        if (aaLayout_) vkDestroyDescriptorSetLayout(device_, aaLayout_, nullptr);
        if (denoisePipeline_) vkDestroyPipeline(device_, denoisePipeline_, nullptr);
        if (denoiseShader_) vkDestroyShaderModule(device_, denoiseShader_, nullptr);
        if (denoisePipelineLayout_) vkDestroyPipelineLayout(device_, denoisePipelineLayout_, nullptr);
        if (denoisePool_) vkDestroyDescriptorPool(device_, denoisePool_, nullptr);
        if (denoiseLayout_) vkDestroyDescriptorSetLayout(device_, denoiseLayout_, nullptr);
        if (pipeline_) vkDestroyPipeline(device_, pipeline_, nullptr);
        if (shader_) vkDestroyShaderModule(device_, shader_, nullptr);
        if (pipelineLayout_) vkDestroyPipelineLayout(device_, pipelineLayout_, nullptr);
        if (descriptorPool_) vkDestroyDescriptorPool(device_, descriptorPool_, nullptr);
        if (descriptorLayout_) vkDestroyDescriptorSetLayout(device_, descriptorLayout_, nullptr);
        if (fence_) vkDestroyFence(device_, fence_, nullptr);
        if (commandPool_) vkDestroyCommandPool(device_, commandPool_, nullptr);
        vkDestroyDevice(device_, nullptr);
        device_ = VK_NULL_HANDLE;
        if (instance_) vkDestroyInstance(instance_, nullptr);
        instance_ = VK_NULL_HANDLE;
    }
};

} // namespace radeon_pt
