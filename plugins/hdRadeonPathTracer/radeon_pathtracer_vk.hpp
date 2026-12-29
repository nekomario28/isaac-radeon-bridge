// Copyright 2026 isaac-radeon-bridge contributors
// SPDX-License-Identifier: Apache-2.0
//
// Thin class declaration for AMD Radeon Vulkan Ray-Query Hardware Path Tracer Engine.
// Implementations live in pt_device_init.cpp, pt_scene_bvh.cpp, pt_pipelines.cpp, and pt_render_pass.cpp.
#pragma once

#include "pt_types.hpp"

namespace radeon_pt {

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
        if (!enableDenoise || !oidn_.available() || denoiserMode_ == "atrous" ||
            denoiserMode_ == "atrous-fast" || denoiserMode_ == "off" ||
            denoiserMode_ == "neural" || denoiserMode_ == "neural-wmma" || denoiserMode_ == "neural-alu" ||
            denoiserMode_ == "rr" || denoiserMode_ == "wmma-rr" || denoiserMode_ == "alu-rr") {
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
        renderScaleExplicit_ = true;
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
        if (mode == "auto" || mode == "oidn" || mode == "oidn-always" || mode == "atrous" ||
            mode == "atrous-fast" || mode == "neural" || mode == "neural-wmma" || mode == "neural-alu" ||
            mode == "rr" || mode == "wmma-rr" || mode == "alu-rr" || mode == "off") {
            if (denoiserMode_ != mode) {
                denoiserMode_ = mode;
                neuralHasPrev_ = false;
                rrHasPrev_ = false;
                if (!renderScaleExplicit_ && (mode == "rr" || mode == "wmma-rr" || mode == "alu-rr")) {
                    renderScale_ = 0.5f;
                    stats_.renderScale = renderScale_;
                }
                resetAccumulation(/*invalidateHistory=*/false);
            }
        }
    }

    void setRlFastEnabled(bool enabled) { rlFastEnabled_ = enabled; }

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

    struct PassTiming {
        const char* name;
        double gpuMs;
    };
    void setGpuProfileEnabled(bool enabled) { gpuProfileEnabled_ = enabled; }
    bool gpuProfileEnabled() const { return gpuProfileEnabled_; }
    const std::vector<PassTiming>& lastPassTimings() const { return lastPassTimings_; }
    double lastGpuTotalMs() const { return lastGpuTotalMs_; }
    std::string formatPassTimingsJson() const {
        std::string out;
        out.reserve(512);
        char buf[160];
        std::snprintf(
            buf,
            sizeof(buf),
            "{\"gpu_total_ms\":%.4f,\"wall_ms\":%.4f,\"ts_period_ns\":%.3f,\"passes\":[",
            lastGpuTotalMs_,
            stats_.lastRenderMs,
            static_cast<double>(timestampPeriodNs_));
        out += buf;
        for (size_t i = 0; i < lastPassTimings_.size(); ++i) {
            if (i > 0) out += ",";
            const double pct = (lastGpuTotalMs_ > 1e-6) ? (100.0 * lastPassTimings_[i].gpuMs / lastGpuTotalMs_) : 0.0;
            std::snprintf(
                buf,
                sizeof(buf),
                "{\"name\":\"%s\",\"ms\":%.4f,\"pct\":%.1f}",
                lastPassTimings_[i].name,
                lastPassTimings_[i].gpuMs,
                pct);
            out += buf;
        }
        out += "]}";
        return out;
    }

    float renderScale() const { return renderScale_; }
    const std::string& denoiserMode() const { return denoiserMode_; }
    bool sceneReady() const { return sceneReady_; }


    bool updateMaterials(const std::vector<GpuMaterialData>& materials);
    bool updateLights(
        const std::vector<GpuLightData>& lights,
        const std::array<float, 3>& domeTint,
        float hdriYawRad = 0.0f);
    bool updateMeshVertices(
        uint32_t instanceIdx,
        const float* positions3,
        const float* normals3,
        uint32_t vertCount);
    static constexpr uint32_t kMaxTextures = 1024u;
    void uploadTextures(const std::vector<TextureInput>& textures, int32_t hdriEnvTexId = -1);
    void uploadUdimTable(const std::vector<int32_t>& udimTiles);
    bool updateInstanceTransforms(const float* transforms12, uint32_t count);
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
        bool domeHasExplicitOffset = false);
    void uploadGaussians(
        const std::vector<GpuGaussianData>& gaussians,
        const std::vector<float>& sh1Coeffs12 = {});
    bool updateGaussianGroupTransforms(uint32_t groupCount, const float* posScale4Quat4);
    void setGaussianShadowCatcher(float shadowStrength, float aoStrength, float aoRadius);
    void clearGaussians();
    uint32_t gaussianCount() const { return gaussianCount_; }
    void resetAccumulation(bool invalidateHistory = false);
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
        uint32_t* outRows = nullptr);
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
        bool* outOidnRan = nullptr);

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
    static constexpr uint32_t kMaxTimestampQueries = 64u;
    VkQueryPool tsQueryPool_ = VK_NULL_HANDLE;
    float timestampPeriodNs_ = 0.0f;
    bool gpuProfileEnabled_ = false;
    std::vector<PassTiming> lastPassTimings_;
    double lastGpuTotalMs_ = 0.0;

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

    // Optional Post-Tonemap FXAA 3.11 Edge Anti-Aliasing pipeline (0=accum, 1=ping, 2=pong, 3=postOut, 4=rrOutHdr)
    VkDescriptorSetLayout aaLayout_ = VK_NULL_HANDLE;
    VkDescriptorPool aaPool_ = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, 5> aaSets_{};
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
    std::array<VkDescriptorSet, 4> neuralSets_{};
    VkPipelineLayout neuralPipelineLayout_ = VK_NULL_HANDLE;
    VkShaderModule neuralWmmaShader_ = VK_NULL_HANDLE;
    VkPipeline neuralWmmaPipeline_ = VK_NULL_HANDLE;
    VkShaderModule neuralAluShader_ = VK_NULL_HANDLE;
    VkPipeline neuralAluPipeline_ = VK_NULL_HANDLE;
    Buffer neuralWeightsBuf_;

    // Phase 1 Ray Reconstruction (1x Native Primary G-Buffer + 0.5x Trace -> 1-Pass WMMA/ALU RR)
    VkDescriptorSetLayout rrGbufLayout_ = VK_NULL_HANDLE;
    VkDescriptorPool rrGbufPool_ = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, 2> rrGbufSets_{};
    VkPipelineLayout rrGbufPipelineLayout_ = VK_NULL_HANDLE;
    VkShaderModule rrGbufShader_ = VK_NULL_HANDLE;
    VkPipeline rrGbufPipeline_ = VK_NULL_HANDLE;

    VkDescriptorSetLayout rrDenoiseLayout_ = VK_NULL_HANDLE;
    VkDescriptorPool rrDenoisePool_ = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, 4> rrDenoiseSets_{};
    VkPipelineLayout rrDenoisePipelineLayout_ = VK_NULL_HANDLE;
    VkShaderModule rrWmmaShader_ = VK_NULL_HANDLE;
    VkPipeline rrWmmaPipeline_ = VK_NULL_HANDLE;
    VkShaderModule rrAluShader_ = VK_NULL_HANDLE;
    VkPipeline rrAluPipeline_ = VK_NULL_HANDLE;
    Buffer rrWeightsBuf_;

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

    // Tile-based 3D Gaussian Splatting (3DGS) hybrid compositing pipelines (lazy VRAM: 0 B when count == 0)
    bool gsReady_ = false;
    bool gsHasSh1_ = false;
    uint32_t gaussianCount_ = 0u;
    uint32_t gsAllocatedGaussians_ = 0u;
    uint32_t gsAllocatedTiles_ = 0u;
    uint32_t gsMaxEntries_ = 0u;

    VkDescriptorSetLayout gsProjectLayout_ = VK_NULL_HANDLE;
    VkDescriptorPool gsProjectPool_ = VK_NULL_HANDLE;
    VkDescriptorSet gsProjectSet_ = VK_NULL_HANDLE;
    VkPipelineLayout gsProjectPipelineLayout_ = VK_NULL_HANDLE;
    VkShaderModule gsProjectShader_ = VK_NULL_HANDLE;
    VkPipeline gsProjectPipeline_ = VK_NULL_HANDLE;

    VkDescriptorSetLayout gsPrefixLayout_ = VK_NULL_HANDLE;
    VkDescriptorPool gsPrefixPool_ = VK_NULL_HANDLE;
    VkDescriptorSet gsPrefixSet_ = VK_NULL_HANDLE;
    VkPipelineLayout gsPrefixPipelineLayout_ = VK_NULL_HANDLE;
    VkShaderModule gsPrefixShader_ = VK_NULL_HANDLE;
    VkPipeline gsPrefixPipeline_ = VK_NULL_HANDLE;

    VkDescriptorSetLayout gsBinLayout_ = VK_NULL_HANDLE;
    VkDescriptorPool gsBinPool_ = VK_NULL_HANDLE;
    VkDescriptorSet gsBinSet_ = VK_NULL_HANDLE;
    VkPipelineLayout gsBinPipelineLayout_ = VK_NULL_HANDLE;
    VkShaderModule gsBinShader_ = VK_NULL_HANDLE;
    VkPipeline gsBinPipeline_ = VK_NULL_HANDLE;

    VkDescriptorSetLayout gsRasterLayout_ = VK_NULL_HANDLE;
    VkDescriptorPool gsRasterPool_ = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, 3> gsRasterSets_{};
    VkPipelineLayout gsRasterPipelineLayout_ = VK_NULL_HANDLE;
    VkShaderModule gsRasterShader_ = VK_NULL_HANDLE;
    VkPipeline gsRasterPipeline_ = VK_NULL_HANDLE;

    Buffer gsDataBuf_;
    Buffer gsSh1Buf_;
    Buffer gsGroupXformsBuf_;
    uint32_t gsGroupCount_ = 0u;
    float gsShadowStrength_ = 0.0f;
    float gsAoStrength_ = 0.0f;
    float gsAoRadius_ = 0.22f;
    Buffer gsProjBuf_;
    Buffer gsTileCountsBuf_;
    Buffer gsTileOffsetsBuf_;
    Buffer gsTileCursorsBuf_;
    Buffer gsBlockSumsBuf_;
    Buffer gsTileEntriesBuf_;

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
    std::array<Buffer, 2> neuralHistBuf_{};
    std::array<Buffer, 2> rrGbufNDBuf_{};
    Buffer rrGbufAlbedoBuf_;
    Buffer rrGbufSpecAlbBuf_;
    Buffer rrGbufEmitBuf_;
    Buffer rrMotionBuf_;
    std::array<Buffer, 2> rrHistDiffBuf_{};
    std::array<Buffer, 2> rrHistSpecBuf_{};
    uint32_t rrOutWidth_ = 0u;
    uint32_t rrOutHeight_ = 0u;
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
    bool neuralHasPrev_ = false;
    uint32_t neuralParity_ = 0u;
    bool rrHasPrev_ = false;
    uint32_t rrParity_ = 0u;
    bool renderScaleExplicit_ = false;
    bool exposureNeedsReset_ = true;
    bool restirSpecEnabled_ = true;
    bool rlFastEnabled_ = false;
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


    template <class T>
    T loadProc(const char* name) const {
        auto p = reinterpret_cast<T>(vkGetDeviceProcAddr(device_, name));
        if (!p) throw std::runtime_error(std::string("missing Vulkan proc: ") + name);
        return p;
    }

    static void computeAutoUv(
        float px, float py, float pz, float nx, float ny, float nz, float& u, float& v,
        float scale = 0.5f, float cx = 0.0f, float cy = 0.0f, float cz = 0.0f);
    static uint32_t instanceInfoFlags(const MeshInput& m);
    static VkGeometryInstanceFlagsKHR instanceFlagsForMesh(
        const MeshInput& m,
        const std::vector<GpuMaterialData>& mats);
    static GpuInstanceData makeInstanceInfo(
        uint32_t indexOffset,
        uint32_t vertexOffset,
        uint32_t materialId,
        size_t matCount,
        uint32_t flags,
        const float transform[12],
        const float prevTransform[12],
        int32_t primId = 0,
        int32_t instanceId = 0);
    static void computeNormalMatrix3x3(
        const float t[12], float r0[4], float r1[4], float r2[4]);
    static uint32_t appendEmissiveMeshLights(
        const std::vector<MeshInput>& meshes,
        const std::vector<GpuMaterialData>& mats,
        std::vector<GpuLightData>& lts);
    static std::vector<float> buildLightCdfTable(
        const std::vector<GpuLightData>& lts,
        bool& readyOut);
    void updateTransformsMaterialsLightsFast(
        const std::vector<MeshInput>& meshes,
        const std::vector<GpuMaterialData>& mats,
        const std::vector<GpuLightData>& ltsIn);
    void rebuildTlasInPlace(const std::vector<VkAccelerationStructureInstanceKHR>& vkInstances);
    void destroyAS(AS& a);
    BlasEntry buildBlas(
        const float* verts3,
        uint32_t vCount,
        const uint32_t* inds,
        uint32_t iCount,
        bool allowUpdate = false);
    void refitOrRebuildBlas(BlasEntry& entry);
    void buildTlas(const std::vector<VkAccelerationStructureInstanceKHR>& vkInstances);
    void destroyGpuTexture(GpuTexture& t);
    void clearTextures();
    GpuTexture createGpuTexture(const TextureInput& t, bool isHdri, uint32_t& mipCountOut);
    void clearScene();
    static void check(VkResult r, const char* what);
    uint32_t memoryType(
        uint32_t bits,
        VkMemoryPropertyFlags required,
        VkMemoryPropertyFlags preferred,
        VkMemoryPropertyFlags bonus = 0) const;
    Buffer makeBuffer(
        VkDeviceSize size,
        VkBufferUsageFlags usage,
        VkMemoryPropertyFlags required,
        VkMemoryPropertyFlags preferred,
        bool map,
        bool devAddr,
        VkMemoryPropertyFlags bonus = 0);
    Buffer makeUploadSsbo(const void* data, VkDeviceSize bytes);
    void freeBuffer(Buffer& b);
    void flush(const Buffer& b) const;
    void invalidate(const Buffer& b) const;
    VkDeviceAddress addressOf(VkBuffer b) const;
    void beginCmd();
    void submitCmd();
    static std::vector<uint32_t> readSpv(const std::string& path);
    void ensureStagingBuf(Buffer& buf, VkDeviceSize bytes);
    Buffer makeExportableDevSsbo(VkDeviceSize bytes, uint64_t& allocSizeOut);
    bool exportBufferFd(
        const Buffer& b,
        uint64_t allocSize,
        int& outFd,
        uint64_t& outAllocSize,
        uint64_t& outDataSize) const;
    static uint16_t encodeHalfBits(float f);
    void init(
        const std::string& spirvPath,
        const std::string& denoiseSpvPath,
        const std::string& aaSpvPath,
        const std::string& restirGiSpvPath);
    void cleanup();
    void ensureRenderTargets(uint32_t w, uint32_t h, uint32_t outW = 0, uint32_t outH = 0);
    void updateDescriptors();
    void initDenoiser(const std::string& denoiseSpvPath);
    void initFxaa(const std::string& aaSpvPath);
    void initRestirGiSpatial(const std::string& restirGiSpvPath);
    void initRcResolve(const std::string& rcSpvPath);
    void initPost(const std::string& postSpvPath);
    void initTaau(const std::string& taauSpvPath);
    void initRestirSpec(const std::string& specSpvPath);
    void initNeuralDenoiser(const std::string& wmmaSpvPath, const std::string& aluSpvPath);
    void initRayRecon(
        const std::string& gbufSpvPath,
        const std::string& wmmaRrSpvPath,
        const std::string& aluRrSpvPath);
    void ensureRrTargets(uint32_t outW, uint32_t outH);
    void updateRrDescriptors();
    void initWavefront(
        const std::string& rayPath,
        const std::string& intPath,
        const std::string& srtPath,
        const std::string& shdPath,
        const std::string& shwPath,
        const std::string& resPath);
    void initGaussianSplat(
        const std::string& projectPath,
        const std::string& prefixPath,
        const std::string& binPath,
        const std::string& rasterPath);
    void cleanupGaussianSplat();
    bool ensureGsTargets(uint32_t outW, uint32_t outH, uint32_t numGaussians);
    void updateGsDescriptors();
    void recordGaussianSplatPass(
        uint32_t outW,
        uint32_t outH,
        uint32_t depthW,
        uint32_t depthH,
        float exposure,
        uint32_t depthSetIdx,
        const std::function<void(const char*, VkPipelineStageFlagBits)>& tsRecord);
};

} // namespace radeon_pt
