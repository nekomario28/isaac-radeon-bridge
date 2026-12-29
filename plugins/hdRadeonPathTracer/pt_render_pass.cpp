// Copyright 2026 isaac-radeon-bridge contributors
// SPDX-License-Identifier: Apache-2.0

#include "radeon_pathtracer_vk.hpp"

namespace radeon_pt {

void PathTracerEngine::resetAccumulation(bool invalidateHistory) {
    frameIndex_ = 0;
    stats_.accumulatedSamples = 0;
    if (invalidateHistory) {
        hasPrevFrame_ = false;
        hasPrevReservoirs_ = false;
        hasPrevGiReservoirs_ = false;
        prevFrameWasTemporal_ = false;
        rcNeedsReset_ = true;
        taauHasPrev_ = false;
        neuralHasPrev_ = false;
        rrHasPrev_ = false;
        exposureNeedsReset_ = true;
        prevMultiViewProjs_.clear();
        prevMultiCamPos_.clear();
    }
}

bool PathTracerEngine::renderMultiViewPass(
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
    uint32_t* outCols,
    uint32_t* outRows) {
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

void PathTracerEngine::renderPass(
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
    float* outDepth,
    bool enableDenoise,
    float* outLinearRgba4,
    uint32_t targetMaxSamples,
    uint16_t* outHalfRgba4,
    float* outNormal4,
    float* outAlbedo4,
    int32_t* outPrimId,
    int32_t* outInstanceId,
    float* outLinearDepth,
    bool isOrtho,
    float apertureRadius,
    float focusDistance,
    float orthoPixelWidth,
    bool skipCpuColorReadback,
    bool skipCpuDepthReadback,
    bool* outOidnRan) {
    if (!sceneReady_ || width == 0 || height == 0) return;

    // Direct renderPass callers (C ABI / standalone) may move the camera without calling resetAccumulation():
    // detect float viewProj drift > 1e-5f and switch to temporal reprojection instead of ghosting static accum.
    bool camMoved = false;
    if (frameIndex_ > 0u && hasPrevFrame_ && activeNumViews_ <= 1u) {
        float vpDiff = 0.0f;
        for (int i = 0; i < 16; ++i) {
            vpDiff = std::max(vpDiff, std::abs(viewProj16[i] - prevViewProj_[i]));
        }
        if (vpDiff > 1e-5f) {
            camMoved = true;
            resetAccumulation(/*invalidateHistory=*/false);
        }
    }

    const uint32_t nextAccumSamples = stats_.accumulatedSamples + std::max<uint32_t>(sppPerFrame, 1u);
    const bool wantRayRecon = enableDenoise &&
        (denoiserMode_ == "rr" || denoiserMode_ == "wmma-rr" || denoiserMode_ == "alu-rr") &&
        (rrGbufPipeline_ != VK_NULL_HANDLE) &&
        (rrWmmaPipeline_ != VK_NULL_HANDLE || rrAluPipeline_ != VK_NULL_HANDLE) &&
        (activeNumViews_ <= 1u) && (outLinearRgba4 == nullptr);
    const bool useWmmaRr = wantRayRecon && (denoiserMode_ != "alu-rr") &&
        coopMatrixSupported_ && (rrWmmaPipeline_ != VK_NULL_HANDLE);
    const bool useRayRecon = wantRayRecon && (useWmmaRr || rrAluPipeline_ != VK_NULL_HANDLE);
    const bool wantNeural = enableDenoise && !useRayRecon &&
        (denoiserMode_ == "neural" || denoiserMode_ == "neural-wmma" || denoiserMode_ == "neural-alu") &&
        (neuralWmmaPipeline_ != VK_NULL_HANDLE || neuralAluPipeline_ != VK_NULL_HANDLE);
    const bool useNeuralWmma = wantNeural && (denoiserMode_ != "neural-alu") &&
        coopMatrixSupported_ && (neuralWmmaPipeline_ != VK_NULL_HANDLE);
    const bool useNeural = wantNeural && (useNeuralWmma || neuralAluPipeline_ != VK_NULL_HANDLE);
    const bool allowOidn = enableDenoise && !useNeural && !useRayRecon && oidn_.available() &&
        denoiserMode_ != "atrous" && denoiserMode_ != "atrous-fast" && denoiserMode_ != "off";
    // Run Intel OIDN AI Denoiser on converged final frames with >= 64 accumulated samples
    // (avoiding both 32-SPP realtime CPU stalls/blotches and mid-convergence 64-SPP popping).
    const bool isConvergedFrame = (targetMaxSamples > 0u && nextAccumSamples >= targetMaxSamples);
    const bool isOidnCheckpoint = (isConvergedFrame && nextAccumSamples >= 64u) ||
        (targetMaxSamples == 0u && nextAccumSamples >= 64u && (nextAccumSamples % 64u) == 0u);
    const bool hasCpuColorDst = (outHalfRgba4 != nullptr) || (outRgba8 != nullptr) || (outLinearRgba4 != nullptr);
    const bool useOidn = allowOidn && hasCpuColorDst &&
        (denoiserMode_ == "oidn" || denoiserMode_ == "oidn-always" || isOidnCheckpoint);
    const bool useAtrous = enableDenoise && !useOidn && !useNeural && !useRayRecon && denoiserMode_ != "off" && denoisePipeline_ != VK_NULL_HANDLE;

    // Catmull-Rom + RCAS upscaler outputs full-res FP16 color into halfOutBuf_.
    // Keep trace resolution stable across OIDN checkpoints (run OIDN at traceW x traceH
    // and smoothly upsample into CPU color outputs) so hitting 64 SPP never wipes accumulated
    // samples or thrashes renderTargetGen_!
    const bool scalingActive = (renderScale_ < 0.999f) && (activeNumViews_ <= 1u) &&
        ((aaPipeline_ != VK_NULL_HANDLE) || useRayRecon) && (outLinearRgba4 == nullptr);
    const uint32_t traceW = scalingActive
        ? std::max<uint32_t>(16u, static_cast<uint32_t>(std::lround(float(width) * renderScale_)) & ~1u)
        : width;
    const uint32_t traceH = scalingActive
        ? std::max<uint32_t>(16u, static_cast<uint32_t>(std::lround(float(height) * renderScale_)) & ~1u)
        : height;

    ensureRenderTargets(traceW, traceH, width, height);
    if (useRayRecon) {
        ensureRrTargets(width, height);
    }
    if (gaussianCount_ > 0u && gsReady_ && !useOidn) {
        const uint32_t gsViewW = (activeNumViews_ > 1u && activeTileW_ > 0u) ? activeTileW_ : width;
        const uint32_t gsViewH = (activeNumViews_ > 1u && activeTileH_ > 0u) ? activeTileH_ : height;
        if (ensureGsTargets(gsViewW, gsViewH, gaussianCount_)) {
            updateGsDescriptors();
        }
    }

    const bool useTaau = !useOidn && !useRayRecon && (upscalerMode_ == "taau") &&
        (taauPipeline_ != VK_NULL_HANDLE) && (activeNumViews_ <= 1u) && (outLinearRgba4 == nullptr) &&
        (scalingActive || ((useAtrous || useNeural) && fxaaEnabled_));
    const bool useFxaa = !useRayRecon && ((!useOidn && !useTaau && scalingActive) ||
        (fxaaEnabled_ && !useOidn && !useTaau && aaPipeline_ != VK_NULL_HANDLE && (nextAccumSamples < 64u)));
    // Camera-wide Halton(2,3) subpixel jitter for TAAU/DLAA, or exact 2x2 Bayer quad offsets for 0.5x Ray Reconstruction.
    const bool rrSubpixel = useRayRecon && (traceW < width || traceH < height);
    static constexpr float kQuadOffX[4] = {-0.25f, +0.25f, +0.25f, -0.25f};
    static constexpr float kQuadOffY[4] = {-0.25f, +0.25f, -0.25f, +0.25f};
    const uint32_t quadSlot = totalFrameCounter_ & 3u;
    const float rrSubX = rrSubpixel ? kQuadOffX[quadSlot] : 0.0f;
    const float rrSubY = rrSubpixel ? kQuadOffY[quadSlot] : 0.0f;
    const bool useCameraWideJitter = useTaau || rrSubpixel;
    auto halton = [](uint32_t idx, uint32_t base) -> float {
        float f = 1.0f;
        float r = 0.0f;
        while (idx > 0u) {
            f /= float(base);
            r += f * float(idx % base);
            idx /= base;
        }
        return r;
    };
    const uint32_t jitterSeq = ((frameIndex_ > 0u) ? frameIndex_ : totalFrameCounter_) % 16u;
    const float camJitterX = rrSubpixel ? rrSubX : (useCameraWideJitter ? (halton(jitterSeq + 1u, 2u) - 0.5f) : 0.0f);
    const float camJitterY = rrSubpixel ? rrSubY : (useCameraWideJitter ? (halton(jitterSeq + 1u, 3u) - 0.5f) : 0.0f);
    // Keep Pass-1 temporal reprojection & ReSTIR-DI/GI temporal reuse active for 0.5x Ray Reconstruction
    // (matching TAAU's camera-wide jitter + sameSurf guard, eliminating 1-SPP firefly-clamp bias).
    const bool temporalActive = (frameIndex_ == 0u) && hasPrevFrame_ && temporalEnabled_ &&
        (apertureRadius <= 1e-6f) && (cameraDistortion_.model == 0);
    const uint32_t effectiveBounces = rlFastEnabled_ ? std::min<uint32_t>(maxBounces, 2u) : maxBounces;
    const bool useLightCdf = (lightCount_ > 8u) && lightCdfReady_;
    const bool restirActive = restirEnabled_ && (lightCount_ > 1u) && lightCdfReady_;
    const bool restirHasPrev = restirActive && hasPrevReservoirs_ && hasPrevFrame_;
    const bool restirGiActive = restirGiEnabled_ && (effectiveBounces >= 2u);
    const bool restirGiHasPrev = restirGiActive && hasPrevGiReservoirs_ && hasPrevFrame_;
    const bool radianceCacheActive = (rcResolvePipeline_ != VK_NULL_HANDLE) && (activeNumViews_ <= 1u) &&
        (effectiveBounces >= 2u) &&
        ((radianceCacheMode_ == "on") || (radianceCacheMode_ == "auto" && enableDenoise));
    const float effBloom = (enableDenoise || bloomExplicit_) ? bloomStrength_ : 0.0f;
    const bool wantBloom = (effBloom > 1e-4f);
    const bool wantAutoExp = autoExposureEnabled_;
    const bool wantMotionBlur = (motionBlurScale_ > 1e-4f) && (hasPrevFrame_ || temporalActive);
    const bool useWavefront = wavefrontReady_ && (activeNumViews_ <= 1u) && !sceneHasCutout_ &&
        ((wavefrontMode_ == "1" || wavefrontMode_ == "on") ||
         (wavefrontMode_ == "auto" && (traceW * traceH >= 921600u) && (sppPerFrame <= 4u)));
    const bool restirSpecActive = restirSpecEnabled_ && !useWavefront && (activeNumViews_ <= 1u) &&
        (effectiveBounces >= 2u) && (specResPipeline_ != VK_NULL_HANDLE);
    const bool usePostFx = (postPipeline_ != VK_NULL_HANDLE) && !useOidn && !useRayRecon &&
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
    cam.counts[1] = std::clamp<uint32_t>(effectiveBounces, 1u, 10u);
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
        | (radianceCacheActive ? 4096u : 0u)
        | (useCameraWideJitter ? 8192u : 0u);
    cam.envParams[0] = domeTint_[0];
    cam.envParams[1] = domeTint_[1];
    cam.envParams[2] = domeTint_[2];
    cam.envParams[3] = exposure;
    cam.hdriParams[0] = envTexId_;
    cam.hdriParams[1] = textureCount_;
    cam.hdriParams[2] = (useAtrous || useNeural || useRayRecon) ? 1 : (useOidn ? 2 : ((useFxaa || useTaau || usePostFx) ? 3 : 0));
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
    cam.clipRange[2] = camJitterX;
    cam.clipRange[3] = camJitterY;

    std::memcpy(camUbo_.mapped, &cam, sizeof(cam));
    flush(camUbo_);

    const auto t0 = std::chrono::steady_clock::now();

    beginCmd();
    const bool doGpuProfile = gpuProfileEnabled_ && (tsQueryPool_ != VK_NULL_HANDLE) && (timestampPeriodNs_ > 0.0f);
    std::array<const char*, kMaxTimestampQueries> tsLabels{};
    uint32_t tsCount = 0u;
    auto tsRecord = [&](const char* label, VkPipelineStageFlagBits stage) {
        if (doGpuProfile && tsCount < kMaxTimestampQueries) {
            vkCmdWriteTimestamp(cmd_, stage, tsQueryPool_, tsCount);
            tsLabels[tsCount] = label;
            ++tsCount;
        }
    };
    if (doGpuProfile) {
        vkCmdResetQueryPool(cmd_, tsQueryPool_, 0u, kMaxTimestampQueries);
        tsRecord("__frame_start__", VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
    }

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
        tsRecord("rc_reset", VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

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

    // Pass 0 (Ray Reconstruction): 1x Native Full-Resolution Primary-Ray G-Buffer
    const uint32_t rrPar = rrParity_ & 1u;
    if (useRayRecon) {
        RrGbufPushConstants gpc{};
        gpc.outWidth = width;
        gpc.outHeight = height;
        gpc.jitterX = 0.0f;
        gpc.jitterY = 0.0f;
        vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, rrGbufPipeline_);
        vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, rrGbufPipelineLayout_, 0, 1, &rrGbufSets_[rrPar], 0, nullptr);
        vkCmdPushConstants(cmd_, rrGbufPipelineLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(gpc), &gpc);
        vkCmdDispatch(cmd_, outGx, outGy, 1u);
        tsRecord("rr_gbuf_primary", VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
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
        const uint32_t basePixels = traceW * traceH;
        const uint32_t maxRays = basePixels + (basePixels >> 1u);
        const uint32_t maxShadows = maxRays * 3u;
        const uint32_t wfSpp = std::max<uint32_t>(sppPerFrame, 1u);
        const uint32_t wfBounces = std::clamp<uint32_t>(effectiveBounces + 6u, 1u, 12u);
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

        tsRecord("wf_bounces", VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        wfBarrier(false);
        // Stage 6: Per-Pixel Split-NRD Resolve, Temporal Reprojection & Radiance Cache Deposit
        vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, wfResolvePipeline_);
        vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, wfResolvePipelineLayout_, 0, 1, &wfResolveSets_[parity], 0, nullptr);
        vkCmdDispatch(cmd_, gx, gy, 1u);
        tsRecord("wf_resolve", VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    } else {
        vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_);
        vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineLayout_, 0, 1, &descriptorSets_[parity], 0, nullptr);
        vkCmdDispatch(cmd_, gx, gy, 1u);
        tsRecord("megakernel_trace", VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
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
        tsRecord("rc_resolve", VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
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
        tsRecord("restir_gi_spatial", VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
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
        tsRecord("restir_spec", VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    }

    // Pass 2: Hybrid Cascaded Split-NRD Pre-Filter (5 passes for 1x Neural, 4 passes step=1,2,4,8 at 0.5x for
    // WMMA Ray Reconstruction -> denoisePong/SpecPong [+/-30px native diffuse radius, crisp specular],
    // or 3/4/5 passes for standalone SVGF Atrous).
    const bool neuralPreFilter = useNeural && (denoisePipeline_ != VK_NULL_HANDLE);
    const bool rrPreFilter = useRayRecon && (denoisePipeline_ != VK_NULL_HANDLE);
    int atrousPasses = 0;
    if (useAtrous || neuralPreFilter || rrPreFilter) {
        atrousPasses = rrPreFilter
            ? 4
            : (neuralPreFilter
                ? 5
                : ((denoiserMode_ == "atrous-fast")
                    ? 3
                    : ((nextAccumSamples < 64u) ? 5 : ((nextAccumSamples < 128u) ? 4 : 3))));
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
            // When feeding Pass 2b Neural WMMA/ALU or Pass 2c Ray Reconstruction, keep demodulated diffuse/specular
            // + propagated variance (do NOT set isLastPass bit0) so WMMA performs multi-scale neural fusion + remodulation!
            const bool isFinalAtrous = (!neuralPreFilter) && (!rrPreFilter) && (p == atrousPasses - 1);
            pc.writeRgba = (isFinalAtrous ? (1u | ((useFxaa || useTaau || usePostFx) ? 4u : 0u)) : 0u) | ((p == 0) ? 2u : 0u);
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
        tsRecord("svgf_atrous", VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    }

    // Pass 2c: 1-Pass Vulkan WMMA / ALU Ray Reconstruction (1x Native G-Buffer + 0.5x Illumination -> 1x Output)
    if (useRayRecon) {
        VkMemoryBarrier rmb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        rmb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        rmb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(
            cmd_,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0, 1, &rmb, 0, nullptr, 0, nullptr);

        RrDenoisePushConstants rpc{};
        rpc.outWidth = width;
        rpc.outHeight = height;
        rpc.traceWidth = traceW;
        rpc.traceHeight = traceH;
        rpc.exposure = exposure;
        const bool useRrFxaa = fxaaEnabled_ && (aaPipeline_ != VK_NULL_HANDLE);
        const bool rrTemporal = rrHasPrev_ && hasPrevFrame_;
        rpc.flags = (rrTemporal ? 1u : 0u)
            | (rrPreFilter ? 2u : 0u)
            | ((camMoved || hasMotionPrevTransforms_) ? 4u : 0u)
            | (rrSubpixel ? 8u : 0u)
            | (useRrFxaa ? 16u : 0u);
        rpc.subOffsetX = rrSubX;
        rpc.subOffsetY = rrSubY;

        const uint32_t rrSetIdx = parity * 2u + rrPar;
        VkPipeline rp = useWmmaRr ? rrWmmaPipeline_ : rrAluPipeline_;
        vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, rp);
        vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, rrDenoisePipelineLayout_, 0, 1, &rrDenoiseSets_[rrSetIdx], 0, nullptr);
        vkCmdPushConstants(cmd_, rrDenoisePipelineLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(rpc), &rpc);
        vkCmdDispatch(cmd_, outGx, outGy, 1u);
        tsRecord(useWmmaRr ? "wmma_rr" : "alu_rr", VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        rrHasPrev_ = true;
        rrParity_ ^= 1u;

        if (useRrFxaa) {
            VkMemoryBarrier amb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            amb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            amb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            vkCmdPipelineBarrier(
                cmd_,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0, 1, &amb, 0, nullptr, 0, nullptr);

            FxaaPushConstants fpc{};
            fpc.width = width;
            fpc.height = height;
            fpc.exposure = exposure;
            fpc.enableAa = 1u;
            fpc.tileW = activeTileW_;
            fpc.tileH = activeTileH_;
            fpc.dstWidth = width;
            fpc.dstHeight = height;

            vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, aaPipeline_);
            vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, aaPipelineLayout_, 0, 1, &aaSets_[4], 0, nullptr);
            vkCmdPushConstants(cmd_, aaPipelineLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(fpc), &fpc);
            vkCmdDispatch(cmd_, outGx, outGy, 1u);
            tsRecord("rr_fxaa", VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        }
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
        const bool neuralTemporal = neuralHasPrev_ && hasPrevFrame_ && activeNumViews_ <= 1u;
        npc.flags = ((useFxaa || useTaau || usePostFx) ? 0u : 1u)
            | (neuralPreFilter ? 2u : 0u)
            | (neuralTemporal ? 4u : 0u);
        npc.tileW = activeTileW_;
        npc.tileH = activeTileH_;

        const uint32_t neuralSetIdx = parity * 2u + (neuralParity_ & 1u);
        VkPipeline np = useNeuralWmma ? neuralWmmaPipeline_ : neuralAluPipeline_;
        vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, np);
        vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, neuralPipelineLayout_, 0, 1, &neuralSets_[neuralSetIdx], 0, nullptr);
        vkCmdPushConstants(cmd_, neuralPipelineLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(npc), &npc);
        // Both neural-wmma (2x Wave32 = 64 pixels) and neural-alu operate on coherent 8x8 pixel tiles
        vkCmdDispatch(cmd_, gx, gy, 1u);
        tsRecord(useNeuralWmma ? "neural_wmma" : "neural_alu", VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        neuralHasPrev_ = true;
        neuralParity_ ^= 1u;
    }

    int hdrSrcIdx = useNeural
        ? (neuralPreFilter ? 2 : 1)
        : (!useAtrous ? 0 : (((atrousPasses & 1) == 0) ? 2 : 1));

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
        tsRecord("post_fx", VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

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
        tpc.jitterX = camJitterX;
        tpc.jitterY = camJitterY;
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
        tsRecord("taau", VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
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
        tsRecord("fxaa_upscale", VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    }

    // Pass 4 (Optional, 0 overhead when gaussianCount_ == 0): Native Tile-Based 3DGS Hybrid Compositing
    if (gaussianCount_ > 0u && gsReady_ && !useOidn) {
        const uint32_t gsDepthSetIdx = useRayRecon ? (1u + rrPar) : 0u;
        const uint32_t gsDepthW = useRayRecon ? width : traceW;
        const uint32_t gsDepthH = useRayRecon ? height : traceH;
        recordGaussianSplatPass(width, height, gsDepthW, gsDepthH, exposure, gsDepthSetIdx, tsRecord);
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
        tsRecord("readback_copy", VK_PIPELINE_STAGE_TRANSFER_BIT);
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

    if (doGpuProfile && tsCount >= 2u) {
        std::array<uint64_t, kMaxTimestampQueries> ticks{};
        const VkResult qrc = vkGetQueryPoolResults(
            device_,
            tsQueryPool_,
            0u,
            tsCount,
            tsCount * sizeof(uint64_t),
            ticks.data(),
            sizeof(uint64_t),
            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
        lastPassTimings_.clear();
        if (qrc == VK_SUCCESS) {
            const double nsToMs = static_cast<double>(timestampPeriodNs_) * 1e-6;
            lastPassTimings_.reserve(tsCount - 1u);
            for (uint32_t i = 1u; i < tsCount; ++i) {
                const uint64_t dt = (ticks[i] >= ticks[i - 1u]) ? (ticks[i] - ticks[i - 1u]) : 0u;
                lastPassTimings_.push_back(PassTiming{tsLabels[i], static_cast<double>(dt) * nsToMs});
            }
            const uint64_t totalDt = (ticks[tsCount - 1u] >= ticks[0]) ? (ticks[tsCount - 1u] - ticks[0]) : 0u;
            lastGpuTotalMs_ = static_cast<double>(totalDt) * nsToMs;
        }
    }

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
        : (useRayRecon
            ? (useWmmaRr ? "Vulkan WMMA Ray Reconstruction" : "Vulkan ALU Ray Reconstruction")
            : (useNeural
                ? (useNeuralWmma ? "Vulkan WMMA Cooperative-Matrix Neural" : "Vulkan ALU Neural")
                : (useAtrous ? (temporalEnabled_ ? "Vulkan Split-NRD SVGF" : "Vulkan Split-NRD A-Trous") : "None")));
    stats_.radianceCacheActive = radianceCacheActive;
    stats_.taauActive = useTaau;
    stats_.postFxActive = usePostFx;
    stats_.wavefrontActive = useWavefront;
    stats_.restirSpecActive = restirSpecActive;
    stats_.neuralWmmaSupported = coopMatrixSupported_;
    stats_.neuralDenoiseActive = useNeural || useRayRecon;
    stats_.gaussianCount = gaussianCount_;
    const double estRays = double(width) * double(height) * double(std::max<uint32_t>(sppPerFrame, 1u)) * 3.5;
    stats_.mraysPerSec = (ms > 1e-4) ? (estRays / (ms * 1000.0)) : 0.0;
}

} // namespace radeon_pt
