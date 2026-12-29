// Copyright 2026 isaac-radeon-bridge contributors
// SPDX-License-Identifier: Apache-2.0

#include "radeon_pathtracer_vk.hpp"

namespace radeon_pt {

void PathTracerEngine::ensureRenderTargets(uint32_t w, uint32_t h, uint32_t outW, uint32_t outH) {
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
    freeBuffer(neuralHistBuf_[0]);
    freeBuffer(neuralHistBuf_[1]);
    neuralHasPrev_ = false;
    freeBuffer(rrGbufNDBuf_[0]);
    freeBuffer(rrGbufNDBuf_[1]);
    freeBuffer(rrGbufAlbedoBuf_);
    freeBuffer(rrGbufSpecAlbBuf_);
    freeBuffer(rrGbufEmitBuf_);
    freeBuffer(rrMotionBuf_);
    freeBuffer(rrHistDiffBuf_[0]);
    freeBuffer(rrHistDiffBuf_[1]);
    freeBuffer(rrHistSpecBuf_[0]);
    freeBuffer(rrHistSpecBuf_[1]);
    rrOutWidth_ = 0u;
    rrOutHeight_ = 0u;
    rrHasPrev_ = false;
    rrParity_ = 0u;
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
    neuralHistBuf_[0] = makeDevSsbo(vec4Bytes);
    neuralHistBuf_[1] = makeDevSsbo(vec4Bytes);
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
        // 1.5x pixel capacity allows exact Split-Fresnel glass reflection+refraction without queue overflow
        const VkDeviceSize maxWfRays = pixels + (pixels >> 1u);
        wfRayBuf_[0] = makeDevSsbo(maxWfRays * 4u * 4u * sizeof(float));
        wfRayBuf_[1] = makeDevSsbo(maxWfRays * 4u * 4u * sizeof(float));
        wfHitBuf_ = makeDevSsbo(maxWfRays * 2u * 4u * sizeof(float));
        wfSortedHitBuf_ = makeDevSsbo(maxWfRays * sizeof(uint32_t));
        wfShadowBuf_ = makeDevSsbo(maxWfRays * 3u * 3u * 4u * sizeof(float));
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

void PathTracerEngine::updateDescriptors() {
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

    // Update 5 input-source descriptor sets for FXAA 3.11 edge AA (0=accum, 1=ping, 2=pong, 3=postOut, 4=rrOutHdr -> outColor)
    if (aaPipeline_ != VK_NULL_HANDLE) {
        const std::array<const Buffer*, 5> srcs{{&accumBuf_, &denoisePingBuf_, &denoisePongBuf_, &postOutBuf_, &taauHistBuf_[0]}};
        for (int s = 0; s < 5; ++s) {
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

    // Update Pass 2b Hybrid Neural WMMA/ALU v2 Denoiser descriptor sets (4 sets: parity x neuralParity):
    // Reads cascaded Split-NRD pre-filtered denoisePingBuf_/denoiseSpecPingBuf_ + motionVecs +
    // prevGbufNormalDepth + prevNeuralHist, writes reconstructed HDR to denoisePongBuf_ & curNeuralHist.
    if (neuralWmmaPipeline_ != VK_NULL_HANDLE || neuralAluPipeline_ != VK_NULL_HANDLE) {
        const bool hasPreFilter = (denoisePipeline_ != VK_NULL_HANDLE);
        for (uint32_t parity = 0; parity < 2u; ++parity) {
            const Buffer& curDiff = hasPreFilter ? denoisePingBuf_ : ((parity == 0u) ? diffAccumBuf_ : prevDiffAccumBuf_);
            const Buffer& curSpec = hasPreFilter ? denoiseSpecPingBuf_ : ((parity == 0u) ? specAccumBuf_ : prevSpecAccumBuf_);
            const Buffer& curMom = (parity == 0u) ? momentsBuf_ : prevMomentsBuf_;
            const Buffer& outHdr = hasPreFilter ? denoisePongBuf_ : denoisePingBuf_;
            for (uint32_t nPar = 0; nPar < 2u; ++nPar) {
                const Buffer& prevNeural = neuralHistBuf_[nPar ^ 1u];
                const Buffer& curNeural = neuralHistBuf_[nPar];
                std::array<VkDescriptorBufferInfo, 14> nbis{{
                    {curDiff.buffer, 0, curDiff.size},                                 // 0
                    {curSpec.buffer, 0, curSpec.size},                                 // 1
                    {gbufNormalDepthBuf_.buffer, 0, gbufNormalDepthBuf_.size},         // 2
                    {gbufAlbedoBuf_.buffer, 0, gbufAlbedoBuf_.size},                   // 3
                    {gbufSpecAlbedoBuf_.buffer, 0, gbufSpecAlbedoBuf_.size},           // 4
                    {emitGbufBuf_.buffer, 0, emitGbufBuf_.size},                       // 5
                    {curMom.buffer, 0, curMom.size},                                   // 6
                    {neuralWeightsBuf_.buffer, 0, neuralWeightsBuf_.size},             // 7
                    {outHdr.buffer, 0, outHdr.size},                                   // 8
                    {outColorBuf_.buffer, 0, outColorBuf_.size},                       // 9
                    {motionVecBuf_.buffer, 0, motionVecBuf_.size},                     // 10
                    {prevGbufNormalDepthBuf_.buffer, 0, prevGbufNormalDepthBuf_.size}, // 11
                    {prevNeural.buffer, 0, prevNeural.size},                           // 12
                    {curNeural.buffer, 0, curNeural.size},                             // 13
                }};
                std::array<VkWriteDescriptorSet, 14> nw{};
                for (uint32_t b = 0; b < 14u; ++b) {
                    nw[b].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                    nw[b].dstSet = neuralSets_[parity * 2u + nPar];
                    nw[b].dstBinding = b;
                    nw[b].descriptorCount = 1;
                    nw[b].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                    nw[b].pBufferInfo = &nbis[b];
                }
                vkUpdateDescriptorSets(device_, 14, nw.data(), 0, nullptr);
            }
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
        // 2. wfIntersectSets_[0..1] (0=TLAS, 1=UBO, 2..4=SSBO, 5=textures, 6..10=SSBO)
        for (uint32_t q = 0; q < 2u; ++q) {
            std::array<VkDescriptorBufferInfo, 11> bis{{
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
                {lightsBuf_.buffer, 0, lightsBuf_.size},
            }};
            std::array<VkWriteDescriptorSet, 11> ws{};
            ws[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            ws[0].pNext = &aw;
            ws[0].dstSet = wfIntersectSets_[q];
            ws[0].dstBinding = 0;
            ws[0].descriptorCount = 1;
            ws[0].descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
            for (uint32_t b = 1u; b < 11u; ++b) {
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
            vkUpdateDescriptorSets(device_, 11, ws.data(), 0, nullptr);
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
        // 5. wfShadowSet_ (0=TLAS, 1..6=SSBO: shadowQueue, counters, pixQ, instances, materials, triMaterials)
        {
            std::array<VkDescriptorBufferInfo, 6> bis{{
                {wfShadowBuf_.buffer, 0, wfShadowBuf_.size},
                {wfCountersBuf_.buffer, 0, wfCountersBuf_.size},
                {wfPixQBuf_.buffer, 0, wfPixQBuf_.size},
                {instancesBuf_.buffer, 0, instancesBuf_.size},
                {materialsBuf_.buffer, 0, materialsBuf_.size},
                {triMaterialsBuf_.buffer, 0, triMaterialsBuf_.size},
            }};
            std::array<VkWriteDescriptorSet, 7> ws{};
            ws[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            ws[0].pNext = &aw;
            ws[0].dstSet = wfShadowSet_;
            ws[0].dstBinding = 0;
            ws[0].descriptorCount = 1;
            ws[0].descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
            for (uint32_t b = 0; b < 6u; ++b) {
                ws[b + 1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                ws[b + 1].dstSet = wfShadowSet_;
                ws[b + 1].dstBinding = b + 1u;
                ws[b + 1].descriptorCount = 1;
                ws[b + 1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                ws[b + 1].pBufferInfo = &bis[b];
            }
            vkUpdateDescriptorSets(device_, 7, ws.data(), 0, nullptr);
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

    updateRrDescriptors();
    updateGsDescriptors();
}

void PathTracerEngine::initDenoiser(const std::string& denoiseSpvPath) {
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

void PathTracerEngine::initFxaa(const std::string& aaSpvPath) {
    std::array<VkDescriptorSetLayoutBinding, 2> bindings{};
    for (uint32_t i = 0; i < 2; ++i) {
        bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    }
    VkDescriptorSetLayoutCreateInfo dl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dl.bindingCount = 2;
    dl.pBindings = bindings.data();
    check(vkCreateDescriptorSetLayout(device_, &dl, nullptr, &aaLayout_), "aa layout");

    VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 10};
    VkDescriptorPoolCreateInfo dp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dp.maxSets = 5;
    dp.poolSizeCount = 1;
    dp.pPoolSizes = &dps;
    check(vkCreateDescriptorPool(device_, &dp, nullptr, &aaPool_), "aa pool");

    std::array<VkDescriptorSetLayout, 5> layouts{aaLayout_, aaLayout_, aaLayout_, aaLayout_, aaLayout_};
    VkDescriptorSetAllocateInfo da{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    da.descriptorPool = aaPool_;
    da.descriptorSetCount = 5;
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

void PathTracerEngine::initRestirGiSpatial(const std::string& restirGiSpvPath) {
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

void PathTracerEngine::initRcResolve(const std::string& rcSpvPath) {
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

void PathTracerEngine::initPost(const std::string& postSpvPath) {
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

void PathTracerEngine::initTaau(const std::string& taauSpvPath) {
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

void PathTracerEngine::initRestirSpec(const std::string& specSpvPath) {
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

void PathTracerEngine::initNeuralDenoiser(const std::string& wmmaSpvPath, const std::string& aluSpvPath) {
    std::array<VkDescriptorSetLayoutBinding, 14> bindings{};
    for (uint32_t i = 0; i < 14u; ++i) {
        bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    }
    VkDescriptorSetLayoutCreateInfo dl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dl.bindingCount = 14u;
    dl.pBindings = bindings.data();
    check(vkCreateDescriptorSetLayout(device_, &dl, nullptr, &neuralLayout_), "neural layout");

    VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 56u};
    VkDescriptorPoolCreateInfo dp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dp.maxSets = 4u;
    dp.poolSizeCount = 1;
    dp.pPoolSizes = &dps;
    check(vkCreateDescriptorPool(device_, &dp, nullptr, &neuralPool_), "neural pool");

    std::array<VkDescriptorSetLayout, 4> layouts{neuralLayout_, neuralLayout_, neuralLayout_, neuralLayout_};
    VkDescriptorSetAllocateInfo da{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    da.descriptorPool = neuralPool_;
    da.descriptorSetCount = 4u;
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

void PathTracerEngine::ensureRrTargets(uint32_t outW, uint32_t outH) {
    if (outW == rrOutWidth_ && outH == rrOutHeight_ && rrGbufNDBuf_[0].buffer != VK_NULL_HANDLE) return;
    vkDeviceWaitIdle(device_);
    freeBuffer(rrGbufNDBuf_[0]);
    freeBuffer(rrGbufNDBuf_[1]);
    freeBuffer(rrGbufAlbedoBuf_);
    freeBuffer(rrGbufSpecAlbBuf_);
    freeBuffer(rrGbufEmitBuf_);
    freeBuffer(rrMotionBuf_);
    freeBuffer(rrHistDiffBuf_[0]);
    freeBuffer(rrHistDiffBuf_[1]);
    freeBuffer(rrHistSpecBuf_[0]);
    freeBuffer(rrHistSpecBuf_[1]);

    const VkDeviceSize outPixels = VkDeviceSize(outW) * VkDeviceSize(outH);
    const VkDeviceSize vec4Bytes = outPixels * 4u * sizeof(float);
    const VkDeviceSize vec2Bytes = outPixels * 2u * sizeof(float);
    const VkDeviceSize fp16RgbaBytes = outPixels * 2u * sizeof(uint32_t);
    auto makeDevSsbo = [&](VkDeviceSize bytes) {
        return makeBuffer(
            bytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            false, false);
    };
    rrGbufNDBuf_[0] = makeDevSsbo(vec4Bytes);
    rrGbufNDBuf_[1] = makeDevSsbo(vec4Bytes);
    rrGbufAlbedoBuf_ = makeDevSsbo(vec4Bytes);
    rrGbufSpecAlbBuf_ = makeDevSsbo(vec4Bytes);
    rrGbufEmitBuf_ = makeDevSsbo(vec4Bytes);
    rrMotionBuf_ = makeDevSsbo(vec2Bytes);
    rrHistDiffBuf_[0] = makeDevSsbo(fp16RgbaBytes);
    rrHistDiffBuf_[1] = makeDevSsbo(fp16RgbaBytes);
    rrHistSpecBuf_[0] = makeDevSsbo(fp16RgbaBytes);
    rrHistSpecBuf_[1] = makeDevSsbo(fp16RgbaBytes);

    rrOutWidth_ = outW;
    rrOutHeight_ = outH;
    rrHasPrev_ = false;
    rrParity_ = 0u;
    updateRrDescriptors();
}

void PathTracerEngine::updateRrDescriptors() {
    if (!sceneReady_ || !accumBuf_.buffer || rrGbufNDBuf_[0].buffer == VK_NULL_HANDLE) return;

    if (rrGbufPipeline_ != VK_NULL_HANDLE) {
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

        for (uint32_t rrPar = 0u; rrPar < 2u; ++rrPar) {
            std::array<VkDescriptorBufferInfo, 19> bis{{
                {VK_NULL_HANDLE, 0, 0},                                       // 0: TLAS
                {camUbo_.buffer, 0, camUbo_.size},                            // 1: UBO
                {verticesBuf_.buffer, 0, verticesBuf_.size},                  // 2
                {normalsBuf_.buffer, 0, normalsBuf_.size},                    // 3
                {indicesBuf_.buffer, 0, indicesBuf_.size},                    // 4
                {instancesBuf_.buffer, 0, instancesBuf_.size},                // 5
                {materialsBuf_.buffer, 0, materialsBuf_.size},                // 6
                {triMaterialsBuf_.buffer, 0, triMaterialsBuf_.size},          // 7
                {displayColorsBuf_.buffer, 0, displayColorsBuf_.size},        // 8
                {texMetaBuf_.buffer, 0, texMetaBuf_.size},                    // 9
                {VK_NULL_HANDLE, 0, 0},                                       // 10: uTextures[1024]
                {lightsBuf_.buffer, 0, lightsBuf_.size},                      // 11
                {rrGbufNDBuf_[rrPar].buffer, 0, rrGbufNDBuf_[rrPar].size},    // 12
                {rrGbufAlbedoBuf_.buffer, 0, rrGbufAlbedoBuf_.size},          // 13
                {rrGbufSpecAlbBuf_.buffer, 0, rrGbufSpecAlbBuf_.size},        // 14
                {rrGbufEmitBuf_.buffer, 0, rrGbufEmitBuf_.size},              // 15
                {rrMotionBuf_.buffer, 0, rrMotionBuf_.size},                  // 16
                {uv1Buf_.buffer, 0, uv1Buf_.size},                            // 17: secondary UV set
                {udimTableBuf_.buffer, 0, udimTableBuf_.size},                // 18: UDIM tile LUT
            }};
            std::array<VkWriteDescriptorSet, 19> ws{};
            ws[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            ws[0].pNext = &aw;
            ws[0].dstSet = rrGbufSets_[rrPar];
            ws[0].dstBinding = 0;
            ws[0].descriptorCount = 1;
            ws[0].descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
            for (uint32_t b = 1u; b < 19u; ++b) {
                ws[b].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                ws[b].dstSet = rrGbufSets_[rrPar];
                ws[b].dstBinding = b;
                if (b == 10u) {
                    ws[b].descriptorCount = kMaxTextures;
                    ws[b].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                    ws[b].pImageInfo = imgInfos.data();
                } else {
                    ws[b].descriptorCount = 1;
                    ws[b].descriptorType = (b == 1u)
                        ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
                        : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                    ws[b].pBufferInfo = &bis[b];
                }
            }
            vkUpdateDescriptorSets(device_, static_cast<uint32_t>(ws.size()), ws.data(), 0, nullptr);
        }
    }

    if (rrWmmaPipeline_ != VK_NULL_HANDLE || rrAluPipeline_ != VK_NULL_HANDLE) {
        const bool hasPreFilter = (denoisePipeline_ != VK_NULL_HANDLE);
        for (uint32_t parity = 0u; parity < 2u; ++parity) {
            const Buffer& inDiff = hasPreFilter
                ? denoisePongBuf_
                : ((parity == 0u) ? diffAccumBuf_ : prevDiffAccumBuf_);
            const Buffer& inSpec = hasPreFilter
                ? denoiseSpecPongBuf_
                : ((parity == 0u) ? specAccumBuf_ : prevSpecAccumBuf_);
            for (uint32_t rrPar = 0u; rrPar < 2u; ++rrPar) {
                const uint32_t prevRrPar = rrPar ^ 1u;
                std::array<VkDescriptorBufferInfo, 17> rbis{{
                    {inDiff.buffer, 0, inDiff.size},                                           // 0: inHalfDiff
                    {inSpec.buffer, 0, inSpec.size},                                           // 1: inHalfSpec
                    {gbufNormalDepthBuf_.buffer, 0, gbufNormalDepthBuf_.size},                 // 2: halfND
                    {gbufSpecAlbedoBuf_.buffer, 0, gbufSpecAlbedoBuf_.size},                   // 3: halfSpecAlb
                    {rrGbufNDBuf_[rrPar].buffer, 0, rrGbufNDBuf_[rrPar].size},                 // 4: fullND
                    {rrGbufAlbedoBuf_.buffer, 0, rrGbufAlbedoBuf_.size},                       // 5: fullAlbedo
                    {rrGbufSpecAlbBuf_.buffer, 0, rrGbufSpecAlbBuf_.size},                     // 6: fullSpecAlb
                    {rrGbufEmitBuf_.buffer, 0, rrGbufEmitBuf_.size},                           // 7: fullEmit
                    {rrMotionBuf_.buffer, 0, rrMotionBuf_.size},                               // 8: fullMotion
                    {rrGbufNDBuf_[prevRrPar].buffer, 0, rrGbufNDBuf_[prevRrPar].size},         // 9: prevFullND
                    {rrHistDiffBuf_[prevRrPar].buffer, 0, rrHistDiffBuf_[prevRrPar].size},     // 10: prevHistDiff
                    {rrHistSpecBuf_[prevRrPar].buffer, 0, rrHistSpecBuf_[prevRrPar].size},     // 11: prevHistSpec
                    {rrHistDiffBuf_[rrPar].buffer, 0, rrHistDiffBuf_[rrPar].size},             // 12: curHistDiff
                    {rrHistSpecBuf_[rrPar].buffer, 0, rrHistSpecBuf_[rrPar].size},             // 13: curHistSpec
                    {rrWeightsBuf_.buffer, 0, rrWeightsBuf_.size},                             // 14: rrWeights
                    {outColorBuf_.buffer, 0, outColorBuf_.size},                               // 15: outHalfRgba4
                    {taauHistBuf_[0].buffer, 0, taauHistBuf_[0].size},                         // 16: outLinearHdr (1x FXAA handoff)
                }};
                std::array<VkWriteDescriptorSet, 17> rw{};
                for (uint32_t b = 0u; b < 17u; ++b) {
                    rw[b].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                    rw[b].dstSet = rrDenoiseSets_[parity * 2u + rrPar];
                    rw[b].dstBinding = b;
                    rw[b].descriptorCount = 1;
                    rw[b].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                    rw[b].pBufferInfo = &rbis[b];
                }
                vkUpdateDescriptorSets(device_, static_cast<uint32_t>(rw.size()), rw.data(), 0, nullptr);
            }
        }
    }
    updateGsDescriptors();
}

void PathTracerEngine::initRayRecon(
    const std::string& gbufSpvPath,
    const std::string& wmmaRrSpvPath,
    const std::string& aluRrSpvPath) {
    // 1. Full-resolution primary G-buffer pipeline (19 bindings: 0=TLAS, 1=UBO, 2..9=SSBO, 10=textures[1024], 11..18=SSBO)
    {
        std::array<VkDescriptorSetLayoutBinding, 19> bds{};
        std::array<VkDescriptorBindingFlags, 19> bflags{};
        bds[0] = {0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        bds[1] = {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        for (uint32_t i = 2u; i < 19u; ++i) {
            if (i == 10u) {
                bds[i] = {i, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kMaxTextures, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
                bflags[i] = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT;
            } else {
                bds[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
            }
        }
        VkDescriptorSetLayoutBindingFlagsCreateInfo bfci{
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO};
        bfci.bindingCount = static_cast<uint32_t>(bflags.size());
        bfci.pBindingFlags = bflags.data();
        VkDescriptorSetLayoutCreateInfo dl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dl.pNext = &bfci;
        dl.bindingCount = static_cast<uint32_t>(bds.size());
        dl.pBindings = bds.data();
        check(vkCreateDescriptorSetLayout(device_, &dl, nullptr, &rrGbufLayout_), "rr-gbuf layout");

        std::array<VkDescriptorPoolSize, 4> pss{{
            {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 2},
            {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 2},
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kMaxTextures * 2},
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 32},
        }};
        VkDescriptorPoolCreateInfo dp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dp.maxSets = 2;
        dp.poolSizeCount = static_cast<uint32_t>(pss.size());
        dp.pPoolSizes = pss.data();
        check(vkCreateDescriptorPool(device_, &dp, nullptr, &rrGbufPool_), "rr-gbuf pool");

        std::array<VkDescriptorSetLayout, 2> lays{rrGbufLayout_, rrGbufLayout_};
        VkDescriptorSetAllocateInfo da{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        da.descriptorPool = rrGbufPool_;
        da.descriptorSetCount = 2;
        da.pSetLayouts = lays.data();
        check(vkAllocateDescriptorSets(device_, &da, rrGbufSets_.data()), "rr-gbuf sets");

        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(RrGbufPushConstants)};
        VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pl.setLayoutCount = 1;
        pl.pSetLayouts = &rrGbufLayout_;
        pl.pushConstantRangeCount = 1;
        pl.pPushConstantRanges = &pcr;
        check(vkCreatePipelineLayout(device_, &pl, nullptr, &rrGbufPipelineLayout_), "rr-gbuf pipeline layout");

        auto words = readSpv(gbufSpvPath);
        VkShaderModuleCreateInfo sm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        sm.codeSize = words.size() * 4;
        sm.pCode = words.data();
        check(vkCreateShaderModule(device_, &sm, nullptr, &rrGbufShader_), "rr-gbuf shader");
        VkPipelineShaderStageCreateInfo st{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        st.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        st.module = rrGbufShader_;
        st.pName = "main";
        VkComputePipelineCreateInfo pi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        pi.stage = st;
        pi.layout = rrGbufPipelineLayout_;
        check(vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &pi, nullptr, &rrGbufPipeline_), "rr-gbuf pipeline");
    }

    // 2. 1-Pass WMMA / ALU Ray Reconstruction pipeline (17 SSBO bindings, 32B push constants)
    {
        std::array<VkDescriptorSetLayoutBinding, 17> bindings{};
        for (uint32_t i = 0u; i < 17u; ++i) {
            bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        }
        VkDescriptorSetLayoutCreateInfo dl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dl.bindingCount = 17u;
        dl.pBindings = bindings.data();
        check(vkCreateDescriptorSetLayout(device_, &dl, nullptr, &rrDenoiseLayout_), "rr-denoise layout");

        VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 68u};
        VkDescriptorPoolCreateInfo dp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dp.maxSets = 4u;
        dp.poolSizeCount = 1;
        dp.pPoolSizes = &dps;
        check(vkCreateDescriptorPool(device_, &dp, nullptr, &rrDenoisePool_), "rr-denoise pool");

        std::array<VkDescriptorSetLayout, 4> lays{rrDenoiseLayout_, rrDenoiseLayout_, rrDenoiseLayout_, rrDenoiseLayout_};
        VkDescriptorSetAllocateInfo da{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        da.descriptorPool = rrDenoisePool_;
        da.descriptorSetCount = 4u;
        da.pSetLayouts = lays.data();
        check(vkAllocateDescriptorSets(device_, &da, rrDenoiseSets_.data()), "rr-denoise sets");

        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(RrDenoisePushConstants)};
        VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pl.setLayoutCount = 1;
        pl.pSetLayouts = &rrDenoiseLayout_;
        pl.pushConstantRangeCount = 1;
        pl.pPushConstantRanges = &pcr;
        check(vkCreatePipelineLayout(device_, &pl, nullptr, &rrDenoisePipelineLayout_), "rr-denoise pipeline layout");

        auto buildRrPipe = [&](const std::string& path, VkShaderModule& mod, VkPipeline& pipe, const char* tag) {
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
            pi.layout = rrDenoisePipelineLayout_;
            check(vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &pi, nullptr, &pipe), tag);
        };
        buildRrPipe(wmmaRrSpvPath, rrWmmaShader_, rrWmmaPipeline_, "wmma-rr");
        buildRrPipe(aluRrSpvPath, rrAluShader_, rrAluPipeline_, "alu-rr");
    }
}

void PathTracerEngine::initWavefront(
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
    // 2. wf-intersect (0=TLAS, 1=UBO, 2..4=SSBO, 5=textures, 6..10=SSBO)
    {
        std::vector<VkDescriptorSetLayoutBinding> b(11);
        std::vector<VkDescriptorBindingFlags> fl(11, 0);
        b[0] = {0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[1] = {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        for (uint32_t i = 2; i < 11; ++i) {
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
    // 5. wf-shadow (0=TLAS, 1..6=SSBO)
    {
        std::vector<VkDescriptorSetLayoutBinding> b(7);
        b[0] = {0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        for (uint32_t i = 1; i < 7; ++i) b[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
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

} // namespace radeon_pt
