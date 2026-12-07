#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <vector>

// P19 is a same-device consumer layered on the proven P18 backend.  The P18
// translation unit owns the Vulkan device, scene AS, ray-query pipeline, frame
// slots, and raw RayResult buffers.  P19 deliberately does not create a second
// Vulkan device and does not read RayResult[] back to the host.
#include "p18-vulkan-ray-backend.cpp"

namespace {

constexpr uint32_t kP19PointStride = 32u;

struct P19PointRecord {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float range = 0.0f;
    uint32_t instanceId = 0;
    uint32_t rayIndex = 0;
    float intensity = 0.0f;
    uint32_t flags = 0;
};
static_assert(sizeof(P19PointRecord) == kP19PointStride);

struct P19Meta {
    uint32_t hitCount = 0;
    uint32_t rayCount = 0;
    uint32_t dropped = 0;
    uint32_t reserved = 0;
};
static_assert(sizeof(P19Meta) == 16);

struct P19Slot {
    Buffer points;
    Buffer validMask;
    Buffer meta;
    VkDescriptorSet descriptorSet = VK_NULL_HANDLE;
    VkCommandBuffer command = VK_NULL_HANDLE;
    uint64_t sourceSequence = 0;
    uint64_t sequence = 0;
    uint32_t rayCount = 0;
    bool loaned = false;
};

struct P19Counters {
    uint64_t submissions = 0;
    uint64_t nonblockingSubmissions = 0;
    uint64_t gpuDispatches = 0;
    uint64_t metaReadbackBytes = 0;
    uint64_t pointReadbackFrames = 0;
    uint64_t pointReadbackBytes = 0;
    uint64_t releaseBeforeReady = 0;
    uint32_t peakLoans = 0;
};

struct P19State {
    P18Backend* backend = nullptr;
    VkSemaphore timeline = VK_NULL_HANDLE;
    uint64_t nextSequence = 0;

    VkDescriptorSetLayout descriptorLayout19 = VK_NULL_HANDLE;
    VkDescriptorPool descriptorPool19 = VK_NULL_HANDLE;
    VkPipelineLayout pipelineLayout19 = VK_NULL_HANDLE;
    VkShaderModule shader19 = VK_NULL_HANDLE;
    VkPipeline pipeline19 = VK_NULL_HANDLE;

    std::vector<P19Slot> slots;
    VkCommandBuffer readbackCommand = VK_NULL_HANDLE;
    VkFence readbackFence = VK_NULL_HANDLE;
    Buffer readbackScratch;
    P19Counters counters;

    explicit P19State(P18Backend* b, const char* pointSpv) : backend(b) {
        if (!backend) throw std::runtime_error("P19 backend is null");
        try {
            init(pointSpv);
        } catch (...) {
            cleanup();
            throw;
        }
    }

    ~P19State() { cleanup(); }

    uint32_t activeLoans() const {
        uint32_t count = 0;
        for (const auto& slot : slots) count += slot.loaned ? 1u : 0u;
        return count;
    }

    uint64_t completedValue() const {
        uint64_t value = 0;
        check(vkGetSemaphoreCounterValue(backend->device, timeline, &value),
              "vkGetSemaphoreCounterValue(P19)");
        return value;
    }

    VkDeviceSize maskBytes() const {
        return VkDeviceSize((backend->maxRays + 31u) / 32u) * sizeof(uint32_t);
    }

    void init(const char* pointSpv) {
        if (!pointSpv || !*pointSpv) throw std::runtime_error("P19 point SPIR-V path is empty");

        VkSemaphoreTypeCreateInfo timelineType{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
        timelineType.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        timelineType.initialValue = 0;
        VkSemaphoreCreateInfo semaphoreInfo{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        semaphoreInfo.pNext = &timelineType;
        check(vkCreateSemaphore(backend->device, &semaphoreInfo, nullptr, &timeline),
              "vkCreateSemaphore(P19 timeline)");

        std::array<VkDescriptorSetLayoutBinding, 5> bindings{};
        for (uint32_t i = 0; i < bindings.size(); ++i) {
            bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                           VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        }
        VkDescriptorSetLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        layoutInfo.bindingCount = uint32_t(bindings.size());
        layoutInfo.pBindings = bindings.data();
        check(vkCreateDescriptorSetLayout(backend->device, &layoutInfo, nullptr,
                                          &descriptorLayout19),
              "vkCreateDescriptorSetLayout(P19)");

        VkPushConstantRange push{};
        push.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        push.size = sizeof(uint32_t);
        VkPipelineLayoutCreateInfo pipelineLayoutInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pipelineLayoutInfo.setLayoutCount = 1;
        pipelineLayoutInfo.pSetLayouts = &descriptorLayout19;
        pipelineLayoutInfo.pushConstantRangeCount = 1;
        pipelineLayoutInfo.pPushConstantRanges = &push;
        check(vkCreatePipelineLayout(backend->device, &pipelineLayoutInfo, nullptr,
                                     &pipelineLayout19),
              "vkCreatePipelineLayout(P19)");

        auto words = backend->readSpv(pointSpv);
        VkShaderModuleCreateInfo shaderInfo{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        shaderInfo.codeSize = words.size() * sizeof(uint32_t);
        shaderInfo.pCode = words.data();
        check(vkCreateShaderModule(backend->device, &shaderInfo, nullptr, &shader19),
              "vkCreateShaderModule(P19)");
        VkPipelineShaderStageCreateInfo stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        stage.module = shader19;
        stage.pName = "main";
        VkComputePipelineCreateInfo compute{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        compute.stage = stage;
        compute.layout = pipelineLayout19;
        check(vkCreateComputePipelines(backend->device, VK_NULL_HANDLE, 1, &compute,
                                       nullptr, &pipeline19),
              "vkCreateComputePipelines(P19)");

        VkDescriptorPoolSize poolSize{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                      backend->slotCount * uint32_t(bindings.size())};
        VkDescriptorPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        poolInfo.maxSets = backend->slotCount;
        poolInfo.poolSizeCount = 1;
        poolInfo.pPoolSizes = &poolSize;
        check(vkCreateDescriptorPool(backend->device, &poolInfo, nullptr, &descriptorPool19),
              "vkCreateDescriptorPool(P19)");

        std::vector<VkDescriptorSetLayout> layouts(backend->slotCount, descriptorLayout19);
        std::vector<VkDescriptorSet> sets(backend->slotCount);
        VkDescriptorSetAllocateInfo allocInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        allocInfo.descriptorPool = descriptorPool19;
        allocInfo.descriptorSetCount = backend->slotCount;
        allocInfo.pSetLayouts = layouts.data();
        check(vkAllocateDescriptorSets(backend->device, &allocInfo, sets.data()),
              "vkAllocateDescriptorSets(P19)");

        std::vector<VkCommandBuffer> commands(backend->slotCount + 1u);
        VkCommandBufferAllocateInfo commandAlloc{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        commandAlloc.commandPool = backend->commandPool;
        commandAlloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        commandAlloc.commandBufferCount = uint32_t(commands.size());
        check(vkAllocateCommandBuffers(backend->device, &commandAlloc, commands.data()),
              "vkAllocateCommandBuffers(P19)");
        readbackCommand = commands.back();

        const VkDeviceSize pointBytes = VkDeviceSize(backend->maxRays) * sizeof(P19PointRecord);
        slots.resize(backend->slotCount);
        for (uint32_t i = 0; i < backend->slotCount; ++i) {
            auto& slot = slots[i];
            slot.command = commands[i];
            slot.descriptorSet = sets[i];
            slot.points = backend->makeBuffer(
                pointBytes,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                    VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                false, true);
            slot.validMask = backend->makeBuffer(
                maskBytes(),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                    VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                false, true);
            slot.meta = backend->makeBuffer(
                sizeof(P19Meta),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                true, false);

            VkDescriptorBufferInfo infos[5] = {
                {backend->slots[i].result.buffer, 0, backend->slots[i].result.size},
                {backend->slots[i].control.buffer, 0, backend->slots[i].control.size},
                {slot.points.buffer, 0, slot.points.size},
                {slot.validMask.buffer, 0, slot.validMask.size},
                {slot.meta.buffer, 0, slot.meta.size},
            };
            std::array<VkWriteDescriptorSet, 5> writes{};
            for (uint32_t binding = 0; binding < writes.size(); ++binding) {
                writes[binding].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                writes[binding].dstSet = slot.descriptorSet;
                writes[binding].dstBinding = binding;
                writes[binding].descriptorCount = 1;
                writes[binding].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                writes[binding].pBufferInfo = &infos[binding];
            }
            vkUpdateDescriptorSets(backend->device, uint32_t(writes.size()), writes.data(),
                                   0, nullptr);
        }

        readbackScratch = backend->makeBuffer(
            pointBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
            true, false);
        VkFenceCreateInfo fenceInfo{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        check(vkCreateFence(backend->device, &fenceInfo, nullptr, &readbackFence),
              "vkCreateFence(P19 readback)");
    }

    void cleanup() {
        if (!backend || !backend->device) return;
        vkDeviceWaitIdle(backend->device);
        if (readbackFence) vkDestroyFence(backend->device, readbackFence, nullptr);
        readbackFence = VK_NULL_HANDLE;
        backend->freeBuffer(readbackScratch);
        for (auto& slot : slots) {
            backend->freeBuffer(slot.meta);
            backend->freeBuffer(slot.validMask);
            backend->freeBuffer(slot.points);
        }
        slots.clear();
        if (pipeline19) vkDestroyPipeline(backend->device, pipeline19, nullptr);
        if (shader19) vkDestroyShaderModule(backend->device, shader19, nullptr);
        if (pipelineLayout19) vkDestroyPipelineLayout(backend->device, pipelineLayout19, nullptr);
        if (descriptorPool19) vkDestroyDescriptorPool(backend->device, descriptorPool19, nullptr);
        if (descriptorLayout19) vkDestroyDescriptorSetLayout(backend->device, descriptorLayout19, nullptr);
        pipeline19 = VK_NULL_HANDLE;
        shader19 = VK_NULL_HANDLE;
        pipelineLayout19 = VK_NULL_HANDLE;
        descriptorPool19 = VK_NULL_HANDLE;
        descriptorLayout19 = VK_NULL_HANDLE;
        if (timeline) vkDestroySemaphore(backend->device, timeline, nullptr);
        timeline = VK_NULL_HANDLE;
    }

    P19Slot& frame(uint32_t slotIndex, uint64_t sequence, bool requireLoan = true) {
        if (slotIndex >= slots.size()) throw std::runtime_error("P19 frame slot out of range");
        auto& slot = slots[slotIndex];
        if (!sequence || slot.sequence != sequence)
            throw std::runtime_error("stale P19 point frame sequence");
        if (requireLoan && !slot.loaned)
            throw std::runtime_error("P19 point frame already released");
        return slot;
    }

    uint64_t submit(uint32_t slotIndex, uint64_t sourceSequence) {
        if (slotIndex >= slots.size()) throw std::runtime_error("P19 source slot out of range");
        auto& source = backend->frame(slotIndex, sourceSequence);
        auto& slot = slots[slotIndex];
        if (slot.loaned) throw std::runtime_error("P19 point slot still loaned");
        if (slot.sequence && completedValue() < slot.sequence)
            throw std::runtime_error("P19 point slot still executing");

        P19Meta initial{};
        initial.rayCount = source.rayCount;
        check(vkResetCommandBuffer(slot.command, 0), "vkResetCommandBuffer(P19 slot)");
        VkCommandBufferBeginInfo beginInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        check(vkBeginCommandBuffer(slot.command, &beginInfo), "vkBeginCommandBuffer(P19 slot)");
        vkCmdUpdateBuffer(slot.command, slot.meta.buffer, 0, sizeof(initial), &initial);
        vkCmdFillBuffer(slot.command, slot.validMask.buffer, 0, VK_WHOLE_SIZE, 0u);

        VkMemoryBarrier transferBarrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        transferBarrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        transferBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(slot.command, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &transferBarrier, 0, nullptr, 0, nullptr);

        vkCmdBindPipeline(slot.command, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline19);
        vkCmdBindDescriptorSets(slot.command, VK_PIPELINE_BIND_POINT_COMPUTE,
                                pipelineLayout19, 0, 1, &slot.descriptorSet, 0, nullptr);
        vkCmdPushConstants(slot.command, pipelineLayout19, VK_SHADER_STAGE_COMPUTE_BIT,
                           0, sizeof(source.rayCount), &source.rayCount);
        vkCmdDispatch(slot.command, (source.rayCount + kLocalSize - 1u) / kLocalSize, 1, 1);

        VkMemoryBarrier hostMeta{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        hostMeta.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        hostMeta.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(slot.command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_HOST_BIT,
                             0, 1, &hostMeta, 0, nullptr, 0, nullptr);
        check(vkEndCommandBuffer(slot.command), "vkEndCommandBuffer(P19 slot)");

        const uint64_t sequence = ++nextSequence;
        VkTimelineSemaphoreSubmitInfo timelineInfo{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
        timelineInfo.waitSemaphoreValueCount = 1;
        timelineInfo.pWaitSemaphoreValues = &sourceSequence;
        timelineInfo.signalSemaphoreValueCount = 1;
        timelineInfo.pSignalSemaphoreValues = &sequence;
        VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        VkSubmitInfo submitInfo{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submitInfo.pNext = &timelineInfo;
        submitInfo.waitSemaphoreCount = 1;
        submitInfo.pWaitSemaphores = &backend->timeline;
        submitInfo.pWaitDstStageMask = &waitStage;
        submitInfo.commandBufferCount = 1;
        submitInfo.pCommandBuffers = &slot.command;
        submitInfo.signalSemaphoreCount = 1;
        submitInfo.pSignalSemaphores = &timeline;
        check(vkQueueSubmit(backend->queue, 1, &submitInfo, VK_NULL_HANDLE),
              "vkQueueSubmit(P19 point consumer)");

        slot.sourceSequence = sourceSequence;
        slot.sequence = sequence;
        slot.rayCount = source.rayCount;
        slot.loaned = true;
        ++counters.submissions;
        ++counters.nonblockingSubmissions;
        ++counters.gpuDispatches;
        counters.peakLoans = std::max(counters.peakLoans, activeLoans());
        return sequence;
    }

    // Single-command-buffer chained submission:
    // Records P18 ray-query + P18 summary + P19 point-cloud compaction into one
    // primary command buffer and submits once, signaling both the P18 and P19
    // timeline semaphores atomically while preserving existing slot/loan ownership.
    uint64_t submitChained(const float* origin3, uint32_t azimuthSamples,
                           const float* verticalAnglesRad, uint32_t verticalCount,
                           float yawOffsetRad, float maxDistance, float tmin,
                           uint32_t* slotIndexOut, uint64_t* sourceSequenceOut) {
        if (!backend->sceneReady) throw std::runtime_error("P18 scene not initialized");
        if (!origin3 || !verticalAnglesRad || !azimuthSamples || !verticalCount ||
            verticalCount > kP18MaxVertical || !(maxDistance > 0.0f) || !(tmin >= 0.0f))
            throw std::runtime_error("invalid P18/P19 chained LiDAR configuration");
        const uint64_t rayCount64 = uint64_t(azimuthSamples) * uint64_t(verticalCount);
        if (!rayCount64 || rayCount64 > backend->maxRays || rayCount64 >= uint64_t(kP17LidarMode))
            throw std::runtime_error("P18/P19 chained LiDAR ray count exceeds frame capacity");
        const uint32_t rayCount = uint32_t(rayCount64);

        const uint64_t p18Done = backend->completedValue();
        const uint64_t p19Done = completedValue();
        uint32_t slotIndex = 0;
        bool found = false;
        for (uint32_t i = 0; i < uint32_t(backend->slots.size()); ++i) {
            const auto& bSlot = backend->slots[i];
            const auto& pSlot = slots[i];
            if (!bSlot.loaned && (bSlot.sequence == 0 || p18Done >= bSlot.sequence) &&
                !pSlot.loaned && (pSlot.sequence == 0 || p19Done >= pSlot.sequence)) {
                slotIndex = i;
                found = true;
                break;
            }
        }
        if (!found) return 0;

        P18Slot& bSlot = backend->slots[slotIndex];
        P19Slot& pSlot = slots[slotIndex];

        const bool samePattern = bSlot.patternValid &&
            bSlot.azimuthSamples == azimuthSamples &&
            bSlot.yawOffset == yawOffsetRad && bSlot.maxDistance == maxDistance &&
            bSlot.tmin == tmin && bSlot.verticalAngles.size() == verticalCount &&
            std::equal(bSlot.verticalAngles.begin(), bSlot.verticalAngles.end(), verticalAnglesRad);
        if (!samePattern) {
            std::vector<uint32_t> words(8u + verticalCount, 0u);
            words[0] = P18Backend::bits(origin3[0]);
            words[1] = P18Backend::bits(origin3[1]);
            words[2] = P18Backend::bits(origin3[2]);
            words[3] = azimuthSamples;
            words[4] = verticalCount;
            words[5] = P18Backend::bits(yawOffsetRad);
            words[6] = P18Backend::bits(maxDistance);
            words[7] = P18Backend::bits(tmin);
            for (uint32_t i = 0; i < verticalCount; ++i)
                words[8u + i] = P18Backend::bits(verticalAnglesRad[i]);
            const VkDeviceSize bytesToWrite = VkDeviceSize(words.size() * sizeof(uint32_t));
            std::memcpy(bSlot.control.mapped, words.data(), size_t(bytesToWrite));
            backend->p18.controlUploadBytes += uint64_t(bytesToWrite);
            bSlot.azimuthSamples = azimuthSamples;
            bSlot.yawOffset = yawOffsetRad;
            bSlot.maxDistance = maxDistance;
            bSlot.tmin = tmin;
            bSlot.verticalAngles.assign(verticalAnglesRad, verticalAnglesRad + verticalCount);
            bSlot.patternValid = true;
        } else {
            std::memcpy(bSlot.control.mapped, origin3, 3u * sizeof(float));
            backend->p18.controlUploadBytes += 3u * sizeof(float);
        }
        backend->flush(bSlot.control);
        backend->updateSlotDescriptors(bSlot);

        check(vkResetCommandBuffer(pSlot.command, 0), "vkResetCommandBuffer(P19 chained)");
        VkCommandBufferBeginInfo beginInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        check(vkBeginCommandBuffer(pSlot.command, &beginInfo), "vkBeginCommandBuffer(P19 chained)");

        P18Summary init18{};
        init18.hitCount = 0;
        init18.minTBits = 0x7f800000u;
        init18.checksum = 0;
        init18.rayCount = rayCount;
        vkCmdUpdateBuffer(pSlot.command, bSlot.summary.buffer, 0, sizeof(init18), &init18);

        P19Meta init19{};
        init19.rayCount = rayCount;
        vkCmdUpdateBuffer(pSlot.command, pSlot.meta.buffer, 0, sizeof(init19), &init19);
        vkCmdFillBuffer(pSlot.command, pSlot.validMask.buffer, 0, VK_WHOLE_SIZE, 0u);

        VkMemoryBarrier prepBarrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        prepBarrier.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        prepBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(pSlot.command,
                             VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &prepBarrier, 0, nullptr, 0, nullptr);

        // Stage 1: P18 Vulkan ray-query LiDAR pass
        vkCmdBindPipeline(pSlot.command, VK_PIPELINE_BIND_POINT_COMPUTE, backend->pipeline);
        vkCmdBindDescriptorSets(pSlot.command, VK_PIPELINE_BIND_POINT_COMPUTE,
                                backend->pipelineLayout, 0, 1, &bSlot.raySet, 0, nullptr);
        const uint32_t encoded = rayCount | kP17LidarMode;
        vkCmdPushConstants(pSlot.command, backend->pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                           0, sizeof(encoded), &encoded);
        vkCmdDispatch(pSlot.command, (rayCount + kLocalSize - 1u) / kLocalSize, 1, 1);

        VkMemoryBarrier rayToConsume{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        rayToConsume.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        rayToConsume.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(pSlot.command,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &rayToConsume, 0, nullptr, 0, nullptr);

        // Stage 2: P18 summary consumer + Stage 3: P19 point-cloud compaction
        vkCmdBindPipeline(pSlot.command, VK_PIPELINE_BIND_POINT_COMPUTE, backend->summaryPipeline);
        vkCmdBindDescriptorSets(pSlot.command, VK_PIPELINE_BIND_POINT_COMPUTE,
                                backend->summaryPipelineLayout, 0, 1, &bSlot.summarySet, 0, nullptr);
        vkCmdPushConstants(pSlot.command, backend->summaryPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                           0, sizeof(rayCount), &rayCount);
        vkCmdDispatch(pSlot.command, (rayCount + kLocalSize - 1u) / kLocalSize, 1, 1);

        vkCmdBindPipeline(pSlot.command, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline19);
        vkCmdBindDescriptorSets(pSlot.command, VK_PIPELINE_BIND_POINT_COMPUTE,
                                pipelineLayout19, 0, 1, &pSlot.descriptorSet, 0, nullptr);
        vkCmdPushConstants(pSlot.command, pipelineLayout19, VK_SHADER_STAGE_COMPUTE_BIT,
                           0, sizeof(rayCount), &rayCount);
        vkCmdDispatch(pSlot.command, (rayCount + kLocalSize - 1u) / kLocalSize, 1, 1);

        VkMemoryBarrier hostRead{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        hostRead.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        hostRead.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(pSlot.command,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_HOST_BIT,
                             0, 1, &hostRead, 0, nullptr, 0, nullptr);
        check(vkEndCommandBuffer(pSlot.command), "vkEndCommandBuffer(P19 chained)");

        const uint64_t p18Seq = ++backend->nextSequence;
        const uint64_t p19Seq = ++nextSequence;
        const uint64_t signalValues[2] = {p18Seq, p19Seq};
        const VkSemaphore signalSemaphores[2] = {backend->timeline, timeline};

        VkTimelineSemaphoreSubmitInfo timelineInfo{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
        timelineInfo.signalSemaphoreValueCount = 2;
        timelineInfo.pSignalSemaphoreValues = signalValues;

        VkSubmitInfo submitInfo{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submitInfo.pNext = &timelineInfo;
        submitInfo.commandBufferCount = 1;
        submitInfo.pCommandBuffers = &pSlot.command;
        submitInfo.signalSemaphoreCount = 2;
        submitInfo.pSignalSemaphores = signalSemaphores;
        check(vkQueueSubmit(backend->queue, 1, &submitInfo, VK_NULL_HANDLE),
              "vkQueueSubmit(P18+P19 chained)");

        bSlot.sequence = p18Seq;
        bSlot.rayCount = rayCount;
        bSlot.loaned = true;
        ++backend->p18.submissions;
        ++backend->p18.nonblockingSubmissions;
        ++backend->p18.gpuConsumerDispatches;
        backend->p18.peakLoans = std::max(backend->p18.peakLoans, backend->activeLoans());

        pSlot.sourceSequence = p18Seq;
        pSlot.sequence = p19Seq;
        pSlot.rayCount = rayCount;
        pSlot.loaned = true;
        ++counters.submissions;
        ++counters.nonblockingSubmissions;
        ++counters.gpuDispatches;
        counters.peakLoans = std::max(counters.peakLoans, activeLoans());

        if (slotIndexOut) *slotIndexOut = slotIndex;
        if (sourceSequenceOut) *sourceSequenceOut = p18Seq;
        return p19Seq;
    }

    bool poll(uint32_t slotIndex, uint64_t sequence) {
        (void)frame(slotIndex, sequence);
        return completedValue() >= sequence;
    }

    bool wait(uint32_t slotIndex, uint64_t sequence, uint64_t timeoutNs) {
        (void)frame(slotIndex, sequence);
        VkSemaphoreWaitInfo waitInfo{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
        waitInfo.semaphoreCount = 1;
        waitInfo.pSemaphores = &timeline;
        waitInfo.pValues = &sequence;
        const VkResult rc = vkWaitSemaphores(backend->device, &waitInfo, timeoutNs);
        if (rc == VK_TIMEOUT) return false;
        check(rc, "vkWaitSemaphores(P19 point frame)");
        return true;
    }

    P19Meta meta(uint32_t slotIndex, uint64_t sequence) {
        auto& slot = frame(slotIndex, sequence);
        if (completedValue() < sequence) throw std::runtime_error("P19 point frame not ready");
        backend->invalidate(slot.meta);
        P19Meta out{};
        std::memcpy(&out, slot.meta.mapped, sizeof(out));
        counters.metaReadbackBytes += sizeof(out);
        return out;
    }

    void readback(uint32_t slotIndex, uint64_t sequence,
                  P19PointRecord* out, uint32_t capacity, uint32_t* outCount) {
        auto& slot = frame(slotIndex, sequence);
        if (!outCount) throw std::runtime_error("null P19 point readback count");
        const P19Meta m = meta(slotIndex, sequence);
        *outCount = m.hitCount;
        if (!out) throw std::runtime_error("null P19 point readback output");
        if (capacity < m.hitCount) throw std::runtime_error("P19 point readback capacity too small");
        if (!m.hitCount) return;

        const VkDeviceSize bytesToCopy = VkDeviceSize(m.hitCount) * sizeof(P19PointRecord);
        check(vkResetCommandBuffer(readbackCommand, 0), "vkResetCommandBuffer(P19 readback)");
        VkCommandBufferBeginInfo beginInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        check(vkBeginCommandBuffer(readbackCommand, &beginInfo),
              "vkBeginCommandBuffer(P19 readback)");
        VkBufferCopy region{0, 0, bytesToCopy};
        vkCmdCopyBuffer(readbackCommand, slot.points.buffer, readbackScratch.buffer, 1, &region);
        VkMemoryBarrier hostRead{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        hostRead.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        hostRead.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(readbackCommand, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_HOST_BIT,
                             0, 1, &hostRead, 0, nullptr, 0, nullptr);
        check(vkEndCommandBuffer(readbackCommand), "vkEndCommandBuffer(P19 readback)");
        check(vkResetFences(backend->device, 1, &readbackFence),
              "vkResetFences(P19 readback)");

        VkTimelineSemaphoreSubmitInfo timelineInfo{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
        timelineInfo.waitSemaphoreValueCount = 1;
        timelineInfo.pWaitSemaphoreValues = &sequence;
        VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_TRANSFER_BIT;
        VkSubmitInfo submitInfo{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submitInfo.pNext = &timelineInfo;
        submitInfo.waitSemaphoreCount = 1;
        submitInfo.pWaitSemaphores = &timeline;
        submitInfo.pWaitDstStageMask = &waitStage;
        submitInfo.commandBufferCount = 1;
        submitInfo.pCommandBuffers = &readbackCommand;
        check(vkQueueSubmit(backend->queue, 1, &submitInfo, readbackFence),
              "vkQueueSubmit(P19 readback)");
        check(vkWaitForFences(backend->device, 1, &readbackFence, VK_TRUE, UINT64_MAX),
              "vkWaitForFences(P19 readback)");
        backend->invalidate(readbackScratch);
        std::memcpy(out, readbackScratch.mapped, size_t(bytesToCopy));
        ++counters.pointReadbackFrames;
        counters.pointReadbackBytes += uint64_t(bytesToCopy);
    }

    void release(uint32_t slotIndex, uint64_t sequence) {
        auto& slot = frame(slotIndex, sequence);
        if (completedValue() < sequence) {
            ++counters.releaseBeforeReady;
            throw std::runtime_error("P19 point frame must be ready before release");
        }
        slot.loaned = false;
    }

    uint64_t pointAddress(uint32_t slotIndex, uint64_t sequence) {
        auto& slot = frame(slotIndex, sequence);
        return uint64_t(backend->address(slot.points.buffer));
    }

    uint64_t maskAddress(uint32_t slotIndex, uint64_t sequence) {
        auto& slot = frame(slotIndex, sequence);
        return uint64_t(backend->address(slot.validMask.buffer));
    }

    uint64_t allocatedBytes() const {
        uint64_t total = uint64_t(readbackScratch.size);
        for (const auto& slot : slots) {
            total += uint64_t(slot.points.size) + uint64_t(slot.validMask.size) +
                     uint64_t(slot.meta.size);
        }
        return total;
    }
};

std::map<void*, std::unique_ptr<P19State>> gP19States;

P19State& p19State(void* handle) {
    auto it = gP19States.find(handle);
    if (it == gP19States.end()) throw std::runtime_error("P19 consumer not initialized");
    return *it->second;
}

} // namespace

extern "C" {

struct Irv19Frame {
    uint64_t source_sequence;
    uint64_t sequence;
    uint32_t slot;
    uint32_t ray_count;
    uint64_t ready_timeline_value;
    uint64_t point_device_address;
    uint64_t point_capacity;
    uint32_t point_stride;
    uint32_t reserved0;
    uint64_t valid_mask_device_address;
    uint64_t valid_mask_bytes;
};

struct Irv19Meta {
    uint32_t hit_count;
    uint32_t ray_count;
    uint32_t dropped;
    uint32_t reserved;
};

struct Irv19Point {
    float x, y, z, range;
    uint32_t instance_id;
    uint32_t ray_index;
    float intensity;
    uint32_t flags;
};

struct Irv19Stats {
    uint32_t slot_count;
    uint32_t max_rays;
    uint32_t active_loans;
    uint32_t peak_loans;
    uint64_t submitted_sequence;
    uint64_t completed_sequence;
    uint64_t submissions;
    uint64_t nonblocking_submissions;
    uint64_t gpu_dispatches;
    uint64_t meta_readback_bytes;
    uint64_t point_readback_frames;
    uint64_t point_readback_bytes;
    uint64_t release_before_ready;
    uint64_t point_pool_allocated_bytes;
};

int irv19_init(void* handle, const char* point_spv_path) {
    try {
        gLastError.clear();
        if (!handle) throw std::runtime_error("null P19 init backend");
        if (gP19States.count(handle)) throw std::runtime_error("P19 consumer already initialized");
        auto* backend = static_cast<P18Backend*>(handle);
        gP19States.emplace(handle, std::make_unique<P19State>(backend, point_spv_path));
        return 0;
    } catch (const std::exception& e) { gLastError = e.what(); return -1; }
}

int irv19_cleanup(void* handle) {
    try {
        gLastError.clear();
        if (!handle) throw std::runtime_error("null P19 cleanup backend");
        auto it = gP19States.find(handle);
        if (it != gP19States.end()) gP19States.erase(it);
        return 0;
    } catch (const std::exception& e) { gLastError = e.what(); return -1; }
}

int irv19_submit_pointcloud(void* handle, uint32_t slot, uint64_t source_sequence,
                            Irv19Frame* out) {
    try {
        gLastError.clear();
        if (!handle || !out) throw std::runtime_error("null P19 submit argument");
        P19State& state = p19State(handle);
        const uint64_t sequence = state.submit(slot, source_sequence);
        auto& frame = state.frame(slot, sequence);
        *out = {
            source_sequence,
            sequence,
            slot,
            frame.rayCount,
            sequence,
            state.pointAddress(slot, sequence),
            uint64_t(frame.rayCount),
            kP19PointStride,
            0u,
            state.maskAddress(slot, sequence),
            uint64_t(state.maskBytes()),
        };
        return 0;
    } catch (const std::exception& e) { gLastError = e.what(); return -1; }
}

int irv19_submit_chained_lidar_pointcloud(
    void* handle,
    const float* origin3,
    uint32_t azimuth_samples,
    const float* vertical_angles_rad,
    uint32_t vertical_count,
    float yaw_offset_rad,
    float max_distance,
    float tmin,
    Irv19Frame* out) {
    try {
        gLastError.clear();
        if (!handle || !out) throw std::runtime_error("null P19 chained submit argument");
        P19State& state = p19State(handle);
        uint32_t slot = 0;
        uint64_t source_sequence = 0;
        const uint64_t sequence = state.submitChained(
            origin3, azimuth_samples, vertical_angles_rad, vertical_count,
            yaw_offset_rad, max_distance, tmin, &slot, &source_sequence);
        if (sequence == 0) {
            *out = {};
            return 1; // pool saturated (no free paired P18+P19 slot)
        }
        auto& frame = state.frame(slot, sequence);
        *out = {
            source_sequence,
            sequence,
            slot,
            frame.rayCount,
            sequence,
            state.pointAddress(slot, sequence),
            uint64_t(frame.rayCount),
            kP19PointStride,
            0u,
            state.maskAddress(slot, sequence),
            uint64_t(state.maskBytes()),
        };
        return 0;
    } catch (const std::exception& e) { gLastError = e.what(); return -1; }
}

int irv19_poll(void* handle, uint32_t slot, uint64_t sequence, uint32_t* ready) {
    try {
        gLastError.clear();
        if (!handle || !ready) throw std::runtime_error("null P19 poll argument");
        *ready = p19State(handle).poll(slot, sequence) ? 1u : 0u;
        return 0;
    } catch (const std::exception& e) { gLastError = e.what(); return -1; }
}

int irv19_wait(void* handle, uint32_t slot, uint64_t sequence, uint64_t timeout_ns,
               uint32_t* ready) {
    try {
        gLastError.clear();
        if (!handle || !ready) throw std::runtime_error("null P19 wait argument");
        *ready = p19State(handle).wait(slot, sequence, timeout_ns) ? 1u : 0u;
        return 0;
    } catch (const std::exception& e) { gLastError = e.what(); return -1; }
}

int irv19_get_meta(void* handle, uint32_t slot, uint64_t sequence, Irv19Meta* out) {
    try {
        gLastError.clear();
        if (!handle || !out) throw std::runtime_error("null P19 meta argument");
        const P19Meta meta = p19State(handle).meta(slot, sequence);
        *out = {meta.hitCount, meta.rayCount, meta.dropped, meta.reserved};
        return 0;
    } catch (const std::exception& e) { gLastError = e.what(); return -1; }
}

int irv19_readback_points(void* handle, uint32_t slot, uint64_t sequence,
                          Irv19Point* out, uint32_t capacity, uint32_t* out_count) {
    try {
        gLastError.clear();
        if (!handle) throw std::runtime_error("null P19 readback backend");
        p19State(handle).readback(slot, sequence,
                                 reinterpret_cast<P19PointRecord*>(out),
                                 capacity, out_count);
        return 0;
    } catch (const std::exception& e) { gLastError = e.what(); return -1; }
}

int irv19_release(void* handle, uint32_t slot, uint64_t sequence) {
    try {
        gLastError.clear();
        if (!handle) throw std::runtime_error("null P19 release backend");
        p19State(handle).release(slot, sequence);
        return 0;
    } catch (const std::exception& e) { gLastError = e.what(); return -1; }
}

int irv19_get_stats(void* handle, Irv19Stats* out) {
    try {
        gLastError.clear();
        if (!handle || !out) throw std::runtime_error("null P19 stats argument");
        P19State& state = p19State(handle);
        *out = {
            uint32_t(state.slots.size()),
            state.backend->maxRays,
            state.activeLoans(),
            state.counters.peakLoans,
            state.nextSequence,
            state.completedValue(),
            state.counters.submissions,
            state.counters.nonblockingSubmissions,
            state.counters.gpuDispatches,
            state.counters.metaReadbackBytes,
            state.counters.pointReadbackFrames,
            state.counters.pointReadbackBytes,
            state.counters.releaseBeforeReady,
            state.allocatedBytes(),
        };
        return 0;
    } catch (const std::exception& e) { gLastError = e.what(); return -1; }
}

} // extern "C"
