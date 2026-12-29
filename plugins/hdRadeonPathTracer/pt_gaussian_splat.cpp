// Copyright 2026 isaac-radeon-bridge contributors
// SPDX-License-Identifier: Apache-2.0
//
// Native Vulkan compute tile-based 3D Gaussian Splatting (3DGS) hybrid
// compositing alongside USD path tracing. Strictly lazy VRAM allocation:
// 0 bytes allocated and 0 dispatches recorded when gaussianCount_ == 0.

#include "radeon_pathtracer_vk.hpp"

namespace radeon_pt {

void PathTracerEngine::initGaussianSplat(
    const std::string& projectPath,
    const std::string& prefixPath,
    const std::string& binPath,
    const std::string& rasterPath) {
    auto createPipe = [&](
        const std::string& spvPath,
        const std::vector<VkDescriptorSetLayoutBinding>& bindings,
        uint32_t setCount,
        uint32_t pushBytes,
        const char* tag,
        VkDescriptorSetLayout& outLayout,
        VkDescriptorPool& outPool,
        VkDescriptorSet* outSets,
        VkPipelineLayout& outPipeLayout,
        VkShaderModule& outShader,
        VkPipeline& outPipe) {
        VkDescriptorSetLayoutCreateInfo dl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dl.bindingCount = static_cast<uint32_t>(bindings.size());
        dl.pBindings = bindings.data();
        check(vkCreateDescriptorSetLayout(device_, &dl, nullptr, &outLayout), tag);

        uint32_t uboCount = 0u;
        uint32_t ssboCount = 0u;
        uint32_t asCount = 0u;
        for (const auto& b : bindings) {
            if (b.descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER) uboCount += setCount;
            else if (b.descriptorType == VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR) asCount += setCount;
            else ssboCount += setCount;
        }
        std::vector<VkDescriptorPoolSize> pss;
        if (uboCount > 0u) pss.push_back({VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, uboCount});
        if (ssboCount > 0u) pss.push_back({VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, ssboCount});
        if (asCount > 0u) pss.push_back({VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, asCount});
        VkDescriptorPoolCreateInfo dp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dp.maxSets = setCount;
        dp.poolSizeCount = static_cast<uint32_t>(pss.size());
        dp.pPoolSizes = pss.data();
        check(vkCreateDescriptorPool(device_, &dp, nullptr, &outPool), tag);

        std::vector<VkDescriptorSetLayout> lays(setCount, outLayout);
        VkDescriptorSetAllocateInfo da{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        da.descriptorPool = outPool;
        da.descriptorSetCount = setCount;
        da.pSetLayouts = lays.data();
        check(vkAllocateDescriptorSets(device_, &da, outSets), tag);

        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, pushBytes};
        VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pl.setLayoutCount = 1;
        pl.pSetLayouts = &outLayout;
        pl.pushConstantRangeCount = 1;
        pl.pPushConstantRanges = &pcr;
        check(vkCreatePipelineLayout(device_, &pl, nullptr, &outPipeLayout), tag);

        auto words = readSpv(spvPath);
        VkShaderModuleCreateInfo sm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        sm.codeSize = words.size() * 4;
        sm.pCode = words.data();
        check(vkCreateShaderModule(device_, &sm, nullptr, &outShader), tag);

        VkPipelineShaderStageCreateInfo st{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        st.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        st.module = outShader;
        st.pName = "main";
        VkComputePipelineCreateInfo pi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        pi.stage = st;
        pi.layout = outPipeLayout;
        check(vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &pi, nullptr, &outPipe), tag);
    };

    try {
        createPipe(
            projectPath,
            {
                {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            },
            1u,
            sizeof(GsProjectPushConstants),
            "gs-project pipeline",
            gsProjectLayout_, gsProjectPool_, &gsProjectSet_,
            gsProjectPipelineLayout_, gsProjectShader_, gsProjectPipeline_);

        createPipe(
            prefixPath,
            {
                {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            },
            1u,
            sizeof(GsPrefixPushConstants),
            "gs-prefix pipeline",
            gsPrefixLayout_, gsPrefixPool_, &gsPrefixSet_,
            gsPrefixPipelineLayout_, gsPrefixShader_, gsPrefixPipeline_);

        createPipe(
            binPath,
            {
                {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            },
            1u,
            sizeof(GsBinPushConstants),
            "gs-bin pipeline",
            gsBinLayout_, gsBinPool_, &gsBinSet_,
            gsBinPipelineLayout_, gsBinShader_, gsBinPipeline_);

        createPipe(
            rasterPath,
            {
                {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {6, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {8, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            },
            3u,
            sizeof(GsRasterPushConstants),
            "gs-raster pipeline",
            gsRasterLayout_, gsRasterPool_, gsRasterSets_.data(),
            gsRasterPipelineLayout_, gsRasterShader_, gsRasterPipeline_);

        gsReady_ = true;
    } catch (...) {
        cleanupGaussianSplat();
        gsReady_ = false;
        throw;
    }
}

void PathTracerEngine::cleanupGaussianSplat() {
    clearGaussians();
    auto destroyPipe = [&](VkPipeline& p, VkShaderModule& s, VkPipelineLayout& pl, VkDescriptorPool& dp, VkDescriptorSetLayout& dl) {
        if (p) { vkDestroyPipeline(device_, p, nullptr); p = VK_NULL_HANDLE; }
        if (s) { vkDestroyShaderModule(device_, s, nullptr); s = VK_NULL_HANDLE; }
        if (pl) { vkDestroyPipelineLayout(device_, pl, nullptr); pl = VK_NULL_HANDLE; }
        if (dp) { vkDestroyDescriptorPool(device_, dp, nullptr); dp = VK_NULL_HANDLE; }
        if (dl) { vkDestroyDescriptorSetLayout(device_, dl, nullptr); dl = VK_NULL_HANDLE; }
    };
    destroyPipe(gsRasterPipeline_, gsRasterShader_, gsRasterPipelineLayout_, gsRasterPool_, gsRasterLayout_);
    destroyPipe(gsBinPipeline_, gsBinShader_, gsBinPipelineLayout_, gsBinPool_, gsBinLayout_);
    destroyPipe(gsPrefixPipeline_, gsPrefixShader_, gsPrefixPipelineLayout_, gsPrefixPool_, gsPrefixLayout_);
    destroyPipe(gsProjectPipeline_, gsProjectShader_, gsProjectPipelineLayout_, gsProjectPool_, gsProjectLayout_);
    gsRasterSets_ = {};
    gsProjectSet_ = VK_NULL_HANDLE;
    gsPrefixSet_ = VK_NULL_HANDLE;
    gsBinSet_ = VK_NULL_HANDLE;
    gsReady_ = false;
}

void PathTracerEngine::clearGaussians() {
    freeBuffer(gsTileEntriesBuf_);
    freeBuffer(gsBlockSumsBuf_);
    freeBuffer(gsTileCursorsBuf_);
    freeBuffer(gsTileOffsetsBuf_);
    freeBuffer(gsTileCountsBuf_);
    freeBuffer(gsProjBuf_);
    freeBuffer(gsGroupXformsBuf_);
    freeBuffer(gsSh1Buf_);
    freeBuffer(gsDataBuf_);
    gaussianCount_ = 0u;
    gsGroupCount_ = 0u;
    gsHasSh1_ = false;
    gsAllocatedGaussians_ = 0u;
    gsAllocatedTiles_ = 0u;
    gsMaxEntries_ = 0u;
    stats_.gaussianCount = 0u;
    resetAccumulation(/*invalidateHistory=*/false);
}

bool PathTracerEngine::ensureGsTargets(uint32_t outW, uint32_t outH, uint32_t numGaussians) {
    if (numGaussians == 0u || outW == 0u || outH == 0u) return false;
    const uint32_t tilesX = (outW + 15u) / 16u;
    const uint32_t tilesY = (outH + 15u) / 16u;
    const uint32_t numTiles = tilesX * tilesY;
    const uint32_t numBlocks = (numTiles + 255u) / 256u;
    const uint32_t wantMaxEntries = std::clamp<uint32_t>(numGaussians * 24u, 262144u, 16777216u);

    auto makeDevSsbo = [&](VkDeviceSize bytes) {
        return makeBuffer(
            bytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            false,
            false);
    };

    bool reallocated = false;
    if (numGaussians > gsAllocatedGaussians_ || gsProjBuf_.buffer == VK_NULL_HANDLE) {
        freeBuffer(gsProjBuf_);
        gsProjBuf_ = makeDevSsbo(VkDeviceSize(numGaussians) * 48u);
        gsAllocatedGaussians_ = numGaussians;
        reallocated = true;
    }
    if (numTiles > gsAllocatedTiles_ || gsTileCountsBuf_.buffer == VK_NULL_HANDLE) {
        freeBuffer(gsTileCountsBuf_);
        freeBuffer(gsTileOffsetsBuf_);
        freeBuffer(gsTileCursorsBuf_);
        freeBuffer(gsBlockSumsBuf_);
        gsTileCountsBuf_ = makeDevSsbo(VkDeviceSize(numTiles) * sizeof(uint32_t));
        gsTileOffsetsBuf_ = makeDevSsbo(VkDeviceSize(numTiles + 1u) * sizeof(uint32_t));
        gsTileCursorsBuf_ = makeDevSsbo(VkDeviceSize(numTiles) * sizeof(uint32_t));
        gsBlockSumsBuf_ = makeDevSsbo(VkDeviceSize(std::max<uint32_t>(256u, numBlocks)) * sizeof(uint32_t));
        gsAllocatedTiles_ = numTiles;
        reallocated = true;
    }
    if (wantMaxEntries > gsMaxEntries_ || gsTileEntriesBuf_.buffer == VK_NULL_HANDLE) {
        freeBuffer(gsTileEntriesBuf_);
        gsTileEntriesBuf_ = makeDevSsbo(VkDeviceSize(wantMaxEntries) * 8u);
        gsMaxEntries_ = wantMaxEntries;
        reallocated = true;
    }
    return reallocated;
}

void PathTracerEngine::uploadGaussians(
    const std::vector<GpuGaussianData>& gaussians,
    const std::vector<float>& sh1Coeffs12) {
    if (gaussians.empty()) {
        clearGaussians();
        return;
    }

    const uint32_t count = static_cast<uint32_t>(gaussians.size());
    freeBuffer(gsDataBuf_);
    freeBuffer(gsSh1Buf_);

    gsDataBuf_ = makeUploadSsbo(gaussians.data(), VkDeviceSize(count) * sizeof(GpuGaussianData));
    if (sh1Coeffs12.size() >= size_t(count) * 12u) {
        gsSh1Buf_ = makeUploadSsbo(sh1Coeffs12.data(), VkDeviceSize(count) * 12u * sizeof(float));
        gsHasSh1_ = true;
    } else {
        const std::array<float, 12> dummy{};
        gsSh1Buf_ = makeUploadSsbo(dummy.data(), sizeof(dummy)); // 48B dummy buffer
        gsHasSh1_ = false;
    }

    gaussianCount_ = count;
    stats_.gaussianCount = count;
    if (gsGroupXformsBuf_.buffer == VK_NULL_HANDLE) {
        gsGroupXformsBuf_ = makeBuffer(
            sizeof(GpuGaussianGroupXform),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            true,
            false);
        GpuGaussianGroupXform id{};
        std::memcpy(gsGroupXformsBuf_.mapped, &id, sizeof(id));
        gsGroupCount_ = 1u;
    }
    if (outWidth_ > 0u && outHeight_ > 0u) {
        ensureGsTargets(outWidth_, outHeight_, gaussianCount_);
    }
    updateGsDescriptors();
    resetAccumulation(/*invalidateHistory=*/false);
}

bool PathTracerEngine::updateGaussianGroupTransforms(uint32_t groupCount, const float* posScale4Quat4) {
    if (groupCount == 0u) {
        gsGroupCount_ = 0u;
        return true;
    }
    if (!posScale4Quat4) return false;
    const VkDeviceSize needBytes = VkDeviceSize(groupCount) * sizeof(GpuGaussianGroupXform);
    bool reallocated = false;
    if (gsGroupXformsBuf_.buffer == VK_NULL_HANDLE || gsGroupXformsBuf_.size < needBytes) {
        freeBuffer(gsGroupXformsBuf_);
        gsGroupXformsBuf_ = makeBuffer(
            needBytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            true,
            false);
        reallocated = true;
    }
    std::memcpy(gsGroupXformsBuf_.mapped, posScale4Quat4, static_cast<size_t>(needBytes));
    gsGroupCount_ = groupCount;
    if (reallocated) {
        updateGsDescriptors();
    }
    return true;
}

void PathTracerEngine::setGaussianShadowCatcher(float shadowStrength, float aoStrength, float aoRadius) {
    gsShadowStrength_ = std::clamp(shadowStrength, 0.0f, 1.0f);
    gsAoStrength_ = std::clamp(aoStrength, 0.0f, 1.0f);
    gsAoRadius_ = std::max(aoRadius, 0.02f);
}

void PathTracerEngine::updateGsDescriptors() {
    if (!gsReady_ || gaussianCount_ == 0u) return;
    if (gsDataBuf_.buffer == VK_NULL_HANDLE || gsSh1Buf_.buffer == VK_NULL_HANDLE ||
        gsGroupXformsBuf_.buffer == VK_NULL_HANDLE ||
        gsProjBuf_.buffer == VK_NULL_HANDLE || gsTileCountsBuf_.buffer == VK_NULL_HANDLE ||
        gsTileOffsetsBuf_.buffer == VK_NULL_HANDLE || gsTileCursorsBuf_.buffer == VK_NULL_HANDLE ||
        gsBlockSumsBuf_.buffer == VK_NULL_HANDLE || gsTileEntriesBuf_.buffer == VK_NULL_HANDLE ||
        camUbo_.buffer == VK_NULL_HANDLE || viewCamerasBuf_.buffer == VK_NULL_HANDLE ||
        gbufNormalDepthBuf_.buffer == VK_NULL_HANDLE || outColorBuf_.buffer == VK_NULL_HANDLE) {
        return;
    }

    // 1. gs-project
    {
        std::array<VkDescriptorBufferInfo, 7> bis{{
            {camUbo_.buffer, 0, camUbo_.size},
            {gsDataBuf_.buffer, 0, gsDataBuf_.size},
            {gsSh1Buf_.buffer, 0, gsSh1Buf_.size},
            {gsProjBuf_.buffer, 0, gsProjBuf_.size},
            {gsTileCountsBuf_.buffer, 0, gsTileCountsBuf_.size},
            {viewCamerasBuf_.buffer, 0, viewCamerasBuf_.size},
            {gsGroupXformsBuf_.buffer, 0, gsGroupXformsBuf_.size},
        }};
        std::array<VkWriteDescriptorSet, 7> ws{};
        for (uint32_t b = 0u; b < 7u; ++b) {
            ws[b].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            ws[b].dstSet = gsProjectSet_;
            ws[b].dstBinding = b;
            ws[b].descriptorCount = 1;
            ws[b].descriptorType = (b == 0u)
                ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
                : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            ws[b].pBufferInfo = &bis[b];
        }
        vkUpdateDescriptorSets(device_, static_cast<uint32_t>(ws.size()), ws.data(), 0, nullptr);
    }

    // 2. gs-prefix
    {
        std::array<VkDescriptorBufferInfo, 4> bis{{
            {gsTileCountsBuf_.buffer, 0, gsTileCountsBuf_.size},
            {gsTileOffsetsBuf_.buffer, 0, gsTileOffsetsBuf_.size},
            {gsTileCursorsBuf_.buffer, 0, gsTileCursorsBuf_.size},
            {gsBlockSumsBuf_.buffer, 0, gsBlockSumsBuf_.size},
        }};
        std::array<VkWriteDescriptorSet, 4> ws{};
        for (uint32_t b = 0u; b < 4u; ++b) {
            ws[b].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            ws[b].dstSet = gsPrefixSet_;
            ws[b].dstBinding = b;
            ws[b].descriptorCount = 1;
            ws[b].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            ws[b].pBufferInfo = &bis[b];
        }
        vkUpdateDescriptorSets(device_, static_cast<uint32_t>(ws.size()), ws.data(), 0, nullptr);
    }

    // 3. gs-bin
    {
        std::array<VkDescriptorBufferInfo, 3> bis{{
            {gsProjBuf_.buffer, 0, gsProjBuf_.size},
            {gsTileCursorsBuf_.buffer, 0, gsTileCursorsBuf_.size},
            {gsTileEntriesBuf_.buffer, 0, gsTileEntriesBuf_.size},
        }};
        std::array<VkWriteDescriptorSet, 3> ws{};
        for (uint32_t b = 0u; b < 3u; ++b) {
            ws[b].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            ws[b].dstSet = gsBinSet_;
            ws[b].dstBinding = b;
            ws[b].descriptorCount = 1;
            ws[b].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            ws[b].pBufferInfo = &bis[b];
        }
        vkUpdateDescriptorSets(device_, static_cast<uint32_t>(ws.size()), ws.data(), 0, nullptr);
    }

    // 4. gs-raster (set 0 = trace gbufNormalDepthBuf_, set 1 = rrGbufNDBuf_[0], set 2 = rrGbufNDBuf_[1])
    for (uint32_t s = 0u; s < 3u; ++s) {
        const Buffer* depthBuf = &gbufNormalDepthBuf_;
        if (s == 1u && rrGbufNDBuf_[0].buffer != VK_NULL_HANDLE) depthBuf = &rrGbufNDBuf_[0];
        if (s == 2u && rrGbufNDBuf_[1].buffer != VK_NULL_HANDLE) depthBuf = &rrGbufNDBuf_[1];
        std::array<VkDescriptorBufferInfo, 8> bis{{
            {gsProjBuf_.buffer, 0, gsProjBuf_.size},
            {gsTileOffsetsBuf_.buffer, 0, gsTileOffsetsBuf_.size},
            {gsTileCursorsBuf_.buffer, 0, gsTileCursorsBuf_.size},
            {gsTileEntriesBuf_.buffer, 0, gsTileEntriesBuf_.size},
            {depthBuf->buffer, 0, depthBuf->size},
            {outColorBuf_.buffer, 0, outColorBuf_.size},
            {camUbo_.buffer, 0, camUbo_.size},
            {viewCamerasBuf_.buffer, 0, viewCamerasBuf_.size},
        }};
        std::array<VkWriteDescriptorSet, 9> ws{};
        for (uint32_t b = 0u; b < 8u; ++b) {
            ws[b].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            ws[b].dstSet = gsRasterSets_[s];
            ws[b].dstBinding = b;
            ws[b].descriptorCount = 1;
            ws[b].descriptorType = (b == 6u)
                ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
                : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            ws[b].pBufferInfo = &bis[b];
        }
        uint32_t writeCount = 8u;
        VkWriteDescriptorSetAccelerationStructureKHR asInfo{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR};
        if (tlas_.handle != VK_NULL_HANDLE) {
            asInfo.accelerationStructureCount = 1u;
            asInfo.pAccelerationStructures = &tlas_.handle;
            ws[8].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            ws[8].pNext = &asInfo;
            ws[8].dstSet = gsRasterSets_[s];
            ws[8].dstBinding = 8u;
            ws[8].descriptorCount = 1u;
            ws[8].descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
            writeCount = 9u;
        }
        vkUpdateDescriptorSets(device_, writeCount, ws.data(), 0, nullptr);
    }
}

void PathTracerEngine::recordGaussianSplatPass(
    uint32_t outW,
    uint32_t outH,
    uint32_t depthW,
    uint32_t depthH,
    float exposure,
    uint32_t depthSetIdx,
    const std::function<void(const char*, VkPipelineStageFlagBits)>& tsRecord) {
    if (!gsReady_ || gaussianCount_ == 0u || outW == 0u || outH == 0u ||
        gsProjBuf_.buffer == VK_NULL_HANDLE || gsTileCountsBuf_.buffer == VK_NULL_HANDLE) {
        return;
    }

    const bool multiView = (activeNumViews_ > 1u) && (activeTileW_ > 0u) && (activeTileH_ > 0u);
    const uint32_t numViews = multiView ? activeNumViews_ : 1u;
    const uint32_t viewW = multiView ? activeTileW_ : outW;
    const uint32_t viewH = multiView ? activeTileH_ : outH;
    const uint32_t tilesX = (viewW + 15u) / 16u;
    const uint32_t tilesY = (viewH + 15u) / 16u;
    const uint32_t numTiles = tilesX * tilesY;
    const uint32_t numBlocks = (numTiles + 255u) / 256u;
    const uint32_t splatGroups = (gaussianCount_ + 255u) / 256u;
    const uint32_t safeSetIdx = std::min<uint32_t>(depthSetIdx, 2u);

    auto computeBarrier = [&]() {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(
            cmd_,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0, 1, &mb, 0, nullptr, 0, nullptr);
    };

    for (uint32_t v = 0u; v < numViews; ++v) {
        const bool recordTs = (v == numViews - 1u);
        const uint32_t viewIdx = multiView ? v : 0xFFFFFFFFu;
        const uint32_t vpOffX = multiView ? ((v % activeTileCols_) * viewW) : 0u;
        const uint32_t vpOffY = multiView ? ((v / activeTileCols_) * viewH) : 0u;

        // Wait for upstream USD path-tracing / denoise / RR / TAAU / FXAA (or previous view) writes
        {
            VkMemoryBarrier fb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            fb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT;
            fb.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            vkCmdPipelineBarrier(
                cmd_,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                0, 1, &fb, 0, nullptr, 0, nullptr);
        }

        // Clear per-tile counts
        vkCmdFillBuffer(cmd_, gsTileCountsBuf_.buffer, 0, VkDeviceSize(numTiles) * sizeof(uint32_t), 0u);
        {
            VkMemoryBarrier tb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            tb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            tb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            vkCmdPipelineBarrier(
                cmd_,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0, 1, &tb, 0, nullptr, 0, nullptr);
        }

        // Pass 1: Project & count tile overlaps
        {
            GsProjectPushConstants pc{};
            pc.numGaussians = gaussianCount_;
            pc.outWidth = viewW;
            pc.outHeight = viewH;
            pc.tilesX = tilesX;
            pc.tilesY = tilesY;
            pc.maxRadiusPx = 256.0f;
            pc.hasSh1 = gsHasSh1_ ? 1u : 0u;
            pc.viewIdx = viewIdx;
            pc.numGroups = gsGroupCount_;
            vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, gsProjectPipeline_);
            vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, gsProjectPipelineLayout_, 0, 1, &gsProjectSet_, 0, nullptr);
            vkCmdPushConstants(cmd_, gsProjectPipelineLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(cmd_, splatGroups, 1u, 1u);
            if (recordTs) tsRecord("gs_project", VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        }

        // Pass 2: 2-level Blelloch exclusive prefix sum
        {
            GsPrefixPushConstants pc{};
            pc.numTiles = numTiles;
            pc.maxEntries = gsMaxEntries_;
            vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, gsPrefixPipeline_);
            vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, gsPrefixPipelineLayout_, 0, 1, &gsPrefixSet_, 0, nullptr);

            computeBarrier();
            pc.mode = 0u;
            vkCmdPushConstants(cmd_, gsPrefixPipelineLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(cmd_, numBlocks, 1u, 1u);

            computeBarrier();
            pc.mode = 1u;
            vkCmdPushConstants(cmd_, gsPrefixPipelineLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(cmd_, 1u, 1u, 1u);

            computeBarrier();
            pc.mode = 2u;
            vkCmdPushConstants(cmd_, gsPrefixPipelineLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(cmd_, numBlocks, 1u, 1u);
            if (recordTs) tsRecord("gs_prefix", VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        }

        // Pass 3: Bin (depthKey, splatIdx) into contiguous per-tile lists
        {
            computeBarrier();
            GsBinPushConstants pc{};
            pc.numGaussians = gaussianCount_;
            pc.tilesX = tilesX;
            pc.tilesY = tilesY;
            pc.maxEntries = gsMaxEntries_;
            vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, gsBinPipeline_);
            vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, gsBinPipelineLayout_, 0, 1, &gsBinSet_, 0, nullptr);
            vkCmdPushConstants(cmd_, gsBinPipelineLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(cmd_, splatGroups, 1u, 1u);
            if (recordTs) tsRecord("gs_bin", VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        }

        // Pass 4: Tile-based front-to-back EWA rasterize & hybrid linear-HDR composite
        {
            computeBarrier();
            GsRasterPushConstants pc{};
            pc.outWidth = viewW;
            pc.outHeight = viewH;
            pc.depthWidth = std::max<uint32_t>(depthW, 1u);
            pc.depthHeight = std::max<uint32_t>(depthH, 1u);
            pc.tilesX = tilesX;
            pc.exposure = exposure;
            pc.maxEntries = gsMaxEntries_;
            pc.flags = (tlas_.handle != VK_NULL_HANDLE) ? 1u : 0u;
            pc.atlasWidth = outW;
            pc.atlasHeight = outH;
            pc.vpOffX = vpOffX;
            pc.vpOffY = vpOffY;
            pc.viewIdx = viewIdx;
            pc.shadowStrength = gsShadowStrength_;
            pc.aoStrength = gsAoStrength_;
            pc.aoRadius = gsAoRadius_;
            float sx = 0.45f, sy = -0.35f, sz = 0.82f;
            for (const auto& lt : lastLights_) {
                if (lt.sizeParams[3] > 0.5f && lt.posDirType[3] == 0.0f) {
                    const float len = std::sqrt(
                        lt.posDirType[0] * lt.posDirType[0] +
                        lt.posDirType[1] * lt.posDirType[1] +
                        lt.posDirType[2] * lt.posDirType[2]);
                    if (len > 1e-4f) {
                        sx = lt.posDirType[0] / len;
                        sy = lt.posDirType[1] / len;
                        sz = lt.posDirType[2] / len;
                        break;
                    }
                }
            }
            const float slen = std::sqrt(sx * sx + sy * sy + sz * sz);
            pc.sunDirX = sx / slen;
            pc.sunDirY = sy / slen;
            pc.sunDirZ = sz / slen;
            pc.shadowBias = 0.025f;
            vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, gsRasterPipeline_);
            vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, gsRasterPipelineLayout_, 0, 1, &gsRasterSets_[safeSetIdx], 0, nullptr);
            vkCmdPushConstants(cmd_, gsRasterPipelineLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(cmd_, tilesX, tilesY, 1u);
            if (recordTs) tsRecord("gs_raster", VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        }
    }
}

} // namespace radeon_pt
