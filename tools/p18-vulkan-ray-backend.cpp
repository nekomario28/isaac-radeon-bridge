#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

// P18 is intentionally layered on top of the proven P17 translation unit.
// Only this build enables the Vulkan 1.2 timeline-semaphore device feature.
static VkResult irv18_vkCreateDevice(VkPhysicalDevice physical,
                                     const VkDeviceCreateInfo* createInfo,
                                     const VkAllocationCallbacks* allocator,
                                     VkDevice* device) {
    VkPhysicalDeviceTimelineSemaphoreFeatures supported{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES};
    VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    features.pNext = &supported;
    vkGetPhysicalDeviceFeatures2(physical, &features);
    if (!supported.timelineSemaphore) return VK_ERROR_FEATURE_NOT_PRESENT;

    VkPhysicalDeviceTimelineSemaphoreFeatures enabled{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES};
    enabled.timelineSemaphore = VK_TRUE;
    enabled.pNext = const_cast<void*>(createInfo->pNext);
    VkDeviceCreateInfo patched = *createInfo;
    patched.pNext = &enabled;
    return vkCreateDevice(physical, &patched, allocator, device);
}

#define vkCreateDevice irv18_vkCreateDevice
#define irv17_create irv17_create_p17_base
#define irv17_destroy irv17_destroy_p17_base
#include "p17-vulkan-ray-backend-entry.cpp"
#undef irv17_destroy
#undef irv17_create
#undef vkCreateDevice

namespace {
constexpr uint32_t kP18DefaultSlots = 3;
constexpr uint32_t kP18DefaultMaxRays = 4096;
constexpr uint32_t kP18MinSlots = 2;
constexpr uint32_t kP18MaxSlots = 8;
constexpr uint32_t kP18MaxVertical = 256;
constexpr VkDeviceSize kP18ControlBytes = (8u + kP18MaxVertical) * sizeof(uint32_t);

struct P18Summary {
    uint32_t hitCount = 0;
    uint32_t minTBits = 0x7f800000u;
    uint32_t checksum = 0;
    uint32_t rayCount = 0;
};
static_assert(sizeof(P18Summary) == 16);

struct P18Slot {
    Buffer control;
    Buffer result;
    Buffer summary;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkDescriptorSet raySet = VK_NULL_HANDLE;
    VkDescriptorSet summarySet = VK_NULL_HANDLE;
    uint64_t sequence = 0;
    uint32_t rayCount = 0;
    bool loaned = false;
    bool patternValid = false;
    uint32_t azimuthSamples = 0;
    float yawOffset = 0.0f;
    float maxDistance = 0.0f;
    float tmin = 0.0f;
    std::vector<float> verticalAngles;
};

struct P18Counters {
    uint64_t submissions = 0;
    uint64_t nonblockingSubmissions = 0;
    uint64_t poolFull = 0;
    uint64_t timelineWaitCalls = 0;
    uint64_t sceneDrainWaitCalls = 0;
    uint64_t summaryReadbackBytes = 0;
    uint64_t fullReadbackFrames = 0;
    uint64_t fullReadbackBytes = 0;
    uint64_t readbackFenceWaitCalls = 0;
    uint64_t controlUploadBytes = 0;
    uint64_t gpuConsumerDispatches = 0;
    uint32_t peakLoans = 0;
};

uint32_t envU32(const char* name, uint32_t fallback) {
    const char* raw = std::getenv(name);
    if (!raw || !*raw) return fallback;
    char* end = nullptr;
    unsigned long value = std::strtoul(raw, &end, 10);
    if (!end || *end || value > std::numeric_limits<uint32_t>::max()) return fallback;
    return uint32_t(value);
}

const char* requireEnv(const char* name) {
    const char* value = std::getenv(name);
    if (!value || !*value) throw std::runtime_error(std::string("missing environment: ") + name);
    return value;
}

struct P18Backend : P17Backend {
    uint32_t slotCount = 0;
    uint32_t maxRays = 0;
    std::vector<P18Slot> slots;
    uint32_t nextSlotHint = 0;
    VkSemaphore timeline = VK_NULL_HANDLE;
    uint64_t nextSequence = 0;
    VkDescriptorPool pool18 = VK_NULL_HANDLE;
    VkDescriptorSetLayout summaryLayout = VK_NULL_HANDLE;
    VkPipelineLayout summaryPipelineLayout = VK_NULL_HANDLE;
    VkShaderModule summaryShader = VK_NULL_HANDLE;
    VkPipeline summaryPipeline = VK_NULL_HANDLE;
    VkFence readbackFence = VK_NULL_HANDLE;
    VkCommandBuffer readbackCmd = VK_NULL_HANDLE;
    Buffer readbackScratch;
    P18Counters p18;

    P18Backend(const char* raySpv, const char* summarySpv,
               uint32_t requestedSlots, uint32_t requestedMaxRays)
        : P17Backend(raySpv) {
        slotCount = std::clamp(requestedSlots, kP18MinSlots, kP18MaxSlots);
        maxRays = std::max<uint32_t>(1u, requestedMaxRays);
        init18(summarySpv);
    }

    ~P18Backend() {
        if (device) vkDeviceWaitIdle(device);
        cleanup18();
    }

    void init18(const char* summarySpv) {
        if (!summarySpv || !*summarySpv) throw std::runtime_error("P18 summary SPIR-V path is empty");

        VkSemaphoreTypeCreateInfo timelineType{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
        timelineType.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        timelineType.initialValue = 0;
        VkSemaphoreCreateInfo semaphoreInfo{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        semaphoreInfo.pNext = &timelineType;
        check(vkCreateSemaphore(device, &semaphoreInfo, nullptr, &timeline),
              "vkCreateSemaphore(P18 timeline)");

        std::array<VkDescriptorSetLayoutBinding, 2> bindings{};
        bindings[0] = {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        bindings[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        layoutInfo.bindingCount = uint32_t(bindings.size());
        layoutInfo.pBindings = bindings.data();
        check(vkCreateDescriptorSetLayout(device, &layoutInfo, nullptr, &summaryLayout),
              "vkCreateDescriptorSetLayout(P18 summary)");

        VkPushConstantRange push{};
        push.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        push.size = sizeof(uint32_t);
        VkPipelineLayoutCreateInfo pipelineLayoutInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pipelineLayoutInfo.setLayoutCount = 1;
        pipelineLayoutInfo.pSetLayouts = &summaryLayout;
        pipelineLayoutInfo.pushConstantRangeCount = 1;
        pipelineLayoutInfo.pPushConstantRanges = &push;
        check(vkCreatePipelineLayout(device, &pipelineLayoutInfo, nullptr, &summaryPipelineLayout),
              "vkCreatePipelineLayout(P18 summary)");

        auto words = readSpv(summarySpv);
        VkShaderModuleCreateInfo shaderInfo{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        shaderInfo.codeSize = words.size() * sizeof(uint32_t);
        shaderInfo.pCode = words.data();
        check(vkCreateShaderModule(device, &shaderInfo, nullptr, &summaryShader),
              "vkCreateShaderModule(P18 summary)");
        VkPipelineShaderStageCreateInfo stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        stage.module = summaryShader;
        stage.pName = "main";
        VkComputePipelineCreateInfo compute{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        compute.stage = stage;
        compute.layout = summaryPipelineLayout;
        check(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &compute, nullptr, &summaryPipeline),
              "vkCreateComputePipelines(P18 summary)");

        std::array<VkDescriptorPoolSize, 2> sizes{{
            {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, slotCount},
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, slotCount * 4u},
        }};
        VkDescriptorPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        poolInfo.maxSets = slotCount * 2u;
        poolInfo.poolSizeCount = uint32_t(sizes.size());
        poolInfo.pPoolSizes = sizes.data();
        check(vkCreateDescriptorPool(device, &poolInfo, nullptr, &pool18),
              "vkCreateDescriptorPool(P18)");

        slots.resize(slotCount);
        std::vector<VkDescriptorSetLayout> layouts;
        layouts.reserve(slotCount * 2u);
        for (uint32_t i = 0; i < slotCount; ++i) layouts.push_back(descriptorLayout);
        for (uint32_t i = 0; i < slotCount; ++i) layouts.push_back(summaryLayout);
        std::vector<VkDescriptorSet> sets(layouts.size());
        VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        alloc.descriptorPool = pool18;
        alloc.descriptorSetCount = uint32_t(layouts.size());
        alloc.pSetLayouts = layouts.data();
        check(vkAllocateDescriptorSets(device, &alloc, sets.data()), "vkAllocateDescriptorSets(P18)");

        std::vector<VkCommandBuffer> commands(slotCount + 1u);
        VkCommandBufferAllocateInfo commandAlloc{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        commandAlloc.commandPool = commandPool;
        commandAlloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        commandAlloc.commandBufferCount = uint32_t(commands.size());
        check(vkAllocateCommandBuffers(device, &commandAlloc, commands.data()),
              "vkAllocateCommandBuffers(P18)");
        readbackCmd = commands.back();

        const VkDeviceSize resultBytes = VkDeviceSize(maxRays) * sizeof(RayResult);
        for (uint32_t i = 0; i < slotCount; ++i) {
            auto& slot = slots[i];
            slot.cmd = commands[i];
            slot.raySet = sets[i];
            slot.summarySet = sets[slotCount + i];
            slot.control = makeBuffer(
                kP18ControlBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                true, false);
            slot.result = makeBuffer(
                resultBytes,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                    VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                false, true);
            slot.summary = makeBuffer(
                sizeof(P18Summary),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                true, false);
        }
        readbackScratch = makeBuffer(
            resultBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
            true, false);
        VkFenceCreateInfo fenceInfo{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        check(vkCreateFence(device, &fenceInfo, nullptr, &readbackFence),
              "vkCreateFence(P18 readback)");
    }

    void cleanup18() {
        if (!device) return;
        if (readbackFence) vkDestroyFence(device, readbackFence, nullptr);
        readbackFence = VK_NULL_HANDLE;
        freeBuffer(readbackScratch);
        for (auto& slot : slots) {
            freeBuffer(slot.summary);
            freeBuffer(slot.result);
            freeBuffer(slot.control);
        }
        slots.clear();
        if (summaryPipeline) vkDestroyPipeline(device, summaryPipeline, nullptr);
        if (summaryShader) vkDestroyShaderModule(device, summaryShader, nullptr);
        if (summaryPipelineLayout) vkDestroyPipelineLayout(device, summaryPipelineLayout, nullptr);
        if (summaryLayout) vkDestroyDescriptorSetLayout(device, summaryLayout, nullptr);
        if (pool18) vkDestroyDescriptorPool(device, pool18, nullptr);
        summaryPipeline = VK_NULL_HANDLE;
        summaryShader = VK_NULL_HANDLE;
        summaryPipelineLayout = VK_NULL_HANDLE;
        summaryLayout = VK_NULL_HANDLE;
        pool18 = VK_NULL_HANDLE;
        if (timeline) vkDestroySemaphore(device, timeline, nullptr);
        timeline = VK_NULL_HANDLE;
    }

    uint64_t completedValue() const {
        uint64_t value = 0;
        check(vkGetSemaphoreCounterValue(device, timeline, &value),
              "vkGetSemaphoreCounterValue(P18)");
        return value;
    }

    uint32_t activeLoans() const {
        uint32_t count = 0;
        for (const auto& slot : slots) count += slot.loaned ? 1u : 0u;
        return count;
    }

    P18Slot* claimSlot(uint32_t* slotIndex) {
        const uint64_t completed = completedValue();
        for (uint32_t offset = 0; offset < slotCount; ++offset) {
            const uint32_t index = (nextSlotHint + offset) % slotCount;
            auto& slot = slots[index];
            if (slot.loaned) continue;
            if (slot.sequence != 0 && completed < slot.sequence) continue;
            nextSlotHint = (index + 1u) % slotCount;
            if (slotIndex) *slotIndex = index;
            return &slot;
        }
        ++p18.poolFull;
        return nullptr;
    }

    void updateSlotDescriptors(P18Slot& slot) {
        if (!sceneReady || !tlas.handle) throw std::runtime_error("P18 scene not committed");
        VkWriteDescriptorSetAccelerationStructureKHR asWrite{
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR};
        asWrite.accelerationStructureCount = 1;
        asWrite.pAccelerationStructures = &tlas.handle;
        VkDescriptorBufferInfo controlInfo{slot.control.buffer, 0, slot.control.size};
        VkDescriptorBufferInfo resultInfo{slot.result.buffer, 0, slot.result.size};
        std::array<VkWriteDescriptorSet, 3> rayWrites{};
        rayWrites[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        rayWrites[0].pNext = &asWrite;
        rayWrites[0].dstSet = slot.raySet;
        rayWrites[0].dstBinding = 0;
        rayWrites[0].descriptorCount = 1;
        rayWrites[0].descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
        rayWrites[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        rayWrites[1].dstSet = slot.raySet;
        rayWrites[1].dstBinding = 1;
        rayWrites[1].descriptorCount = 1;
        rayWrites[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        rayWrites[1].pBufferInfo = &controlInfo;
        rayWrites[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        rayWrites[2].dstSet = slot.raySet;
        rayWrites[2].dstBinding = 2;
        rayWrites[2].descriptorCount = 1;
        rayWrites[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        rayWrites[2].pBufferInfo = &resultInfo;
        vkUpdateDescriptorSets(device, uint32_t(rayWrites.size()), rayWrites.data(), 0, nullptr);

        VkDescriptorBufferInfo summaryResult{slot.result.buffer, 0, slot.result.size};
        VkDescriptorBufferInfo summaryInfo{slot.summary.buffer, 0, slot.summary.size};
        std::array<VkWriteDescriptorSet, 2> summaryWrites{};
        summaryWrites[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        summaryWrites[0].dstSet = slot.summarySet;
        summaryWrites[0].dstBinding = 0;
        summaryWrites[0].descriptorCount = 1;
        summaryWrites[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        summaryWrites[0].pBufferInfo = &summaryResult;
        summaryWrites[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        summaryWrites[1].dstSet = slot.summarySet;
        summaryWrites[1].dstBinding = 1;
        summaryWrites[1].descriptorCount = 1;
        summaryWrites[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        summaryWrites[1].pBufferInfo = &summaryInfo;
        vkUpdateDescriptorSets(device, uint32_t(summaryWrites.size()), summaryWrites.data(), 0, nullptr);
    }

    static uint32_t bits(float value) {
        uint32_t out = 0;
        std::memcpy(&out, &value, sizeof(out));
        return out;
    }

    uint64_t submitLidar(const float* origin3, uint32_t azimuthSamples,
                         const float* verticalAnglesRad, uint32_t verticalCount,
                         float yawOffsetRad, float maxDistance, float tmin,
                         uint32_t* slotIndexOut) {
        if (!sceneReady) throw std::runtime_error("P18 scene not initialized");
        if (!origin3 || !verticalAnglesRad || !azimuthSamples || !verticalCount ||
            verticalCount > kP18MaxVertical || !(maxDistance > 0.0f) || !(tmin >= 0.0f))
            throw std::runtime_error("invalid P18 LiDAR configuration");
        const uint64_t rayCount64 = uint64_t(azimuthSamples) * uint64_t(verticalCount);
        if (!rayCount64 || rayCount64 > maxRays || rayCount64 >= uint64_t(kP17LidarMode))
            throw std::runtime_error("P18 LiDAR ray count exceeds frame capacity");
        const uint32_t rayCount = uint32_t(rayCount64);

        uint32_t slotIndex = 0;
        P18Slot* slot = claimSlot(&slotIndex);
        if (!slot) return 0;

        const bool samePattern = slot->patternValid &&
            slot->azimuthSamples == azimuthSamples &&
            slot->yawOffset == yawOffsetRad && slot->maxDistance == maxDistance &&
            slot->tmin == tmin && slot->verticalAngles.size() == verticalCount &&
            std::equal(slot->verticalAngles.begin(), slot->verticalAngles.end(), verticalAnglesRad);
        if (!samePattern) {
            std::vector<uint32_t> words(8u + verticalCount, 0u);
            words[0] = bits(origin3[0]);
            words[1] = bits(origin3[1]);
            words[2] = bits(origin3[2]);
            words[3] = azimuthSamples;
            words[4] = verticalCount;
            words[5] = bits(yawOffsetRad);
            words[6] = bits(maxDistance);
            words[7] = bits(tmin);
            for (uint32_t i = 0; i < verticalCount; ++i) words[8u + i] = bits(verticalAnglesRad[i]);
            const VkDeviceSize bytesToWrite = VkDeviceSize(words.size() * sizeof(uint32_t));
            std::memcpy(slot->control.mapped, words.data(), size_t(bytesToWrite));
            p18.controlUploadBytes += uint64_t(bytesToWrite);
            slot->azimuthSamples = azimuthSamples;
            slot->yawOffset = yawOffsetRad;
            slot->maxDistance = maxDistance;
            slot->tmin = tmin;
            slot->verticalAngles.assign(verticalAnglesRad, verticalAnglesRad + verticalCount);
            slot->patternValid = true;
        } else {
            std::memcpy(slot->control.mapped, origin3, 3u * sizeof(float));
            p18.controlUploadBytes += 3u * sizeof(float);
        }
        flush(slot->control);
        updateSlotDescriptors(*slot);

        check(vkResetCommandBuffer(slot->cmd, 0), "vkResetCommandBuffer(P18 slot)");
        VkCommandBufferBeginInfo beginInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        check(vkBeginCommandBuffer(slot->cmd, &beginInfo), "vkBeginCommandBuffer(P18 slot)");

        P18Summary initial{};
        initial.hitCount = 0;
        initial.minTBits = 0x7f800000u;
        initial.checksum = 0;
        initial.rayCount = rayCount;
        vkCmdUpdateBuffer(slot->cmd, slot->summary.buffer, 0, sizeof(initial), &initial);

        VkMemoryBarrier hostBarrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        hostBarrier.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        hostBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(slot->cmd,
                             VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &hostBarrier, 0, nullptr, 0, nullptr);

        vkCmdBindPipeline(slot->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdBindDescriptorSets(slot->cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                pipelineLayout, 0, 1, &slot->raySet, 0, nullptr);
        const uint32_t encoded = rayCount | kP17LidarMode;
        vkCmdPushConstants(slot->cmd, pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                           0, sizeof(encoded), &encoded);
        vkCmdDispatch(slot->cmd, (rayCount + kLocalSize - 1u) / kLocalSize, 1, 1);

        VkMemoryBarrier consumeBarrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        consumeBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        consumeBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(slot->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &consumeBarrier, 0, nullptr, 0, nullptr);

        vkCmdBindPipeline(slot->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, summaryPipeline);
        vkCmdBindDescriptorSets(slot->cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                summaryPipelineLayout, 0, 1, &slot->summarySet, 0, nullptr);
        vkCmdPushConstants(slot->cmd, summaryPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                           0, sizeof(rayCount), &rayCount);
        vkCmdDispatch(slot->cmd, (rayCount + kLocalSize - 1u) / kLocalSize, 1, 1);

        VkMemoryBarrier hostRead{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        hostRead.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        hostRead.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(slot->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_HOST_BIT,
                             0, 1, &hostRead, 0, nullptr, 0, nullptr);
        check(vkEndCommandBuffer(slot->cmd), "vkEndCommandBuffer(P18 slot)");

        const uint64_t sequence = ++nextSequence;
        VkTimelineSemaphoreSubmitInfo timelineInfo{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
        timelineInfo.signalSemaphoreValueCount = 1;
        timelineInfo.pSignalSemaphoreValues = &sequence;
        VkSubmitInfo submitInfo{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submitInfo.pNext = &timelineInfo;
        submitInfo.commandBufferCount = 1;
        submitInfo.pCommandBuffers = &slot->cmd;
        submitInfo.signalSemaphoreCount = 1;
        submitInfo.pSignalSemaphores = &timeline;
        check(vkQueueSubmit(queue, 1, &submitInfo, VK_NULL_HANDLE), "vkQueueSubmit(P18 async)");

        slot->sequence = sequence;
        slot->rayCount = rayCount;
        slot->loaned = true;
        ++p18.submissions;
        ++p18.nonblockingSubmissions;
        ++p18.gpuConsumerDispatches;
        p18.peakLoans = std::max(p18.peakLoans, activeLoans());
        if (slotIndexOut) *slotIndexOut = slotIndex;
        return sequence;
    }

    P18Slot& frame(uint32_t slotIndex, uint64_t sequence, bool requireLoan = true) {
        if (slotIndex >= slots.size()) throw std::runtime_error("P18 frame slot out of range");
        auto& slot = slots[slotIndex];
        if (slot.sequence != sequence || sequence == 0)
            throw std::runtime_error("stale P18 frame sequence");
        if (requireLoan && !slot.loaned) throw std::runtime_error("P18 frame already released");
        return slot;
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
        ++p18.timelineWaitCalls;
        const VkResult rc = vkWaitSemaphores(device, &waitInfo, timeoutNs);
        if (rc == VK_TIMEOUT) return false;
        check(rc, "vkWaitSemaphores(P18 frame)");
        return true;
    }

    bool waitLatest(uint64_t timeoutNs) {
        if (!nextSequence) return true;
        VkSemaphoreWaitInfo waitInfo{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
        waitInfo.semaphoreCount = 1;
        waitInfo.pSemaphores = &timeline;
        waitInfo.pValues = &nextSequence;
        ++p18.sceneDrainWaitCalls;
        const VkResult rc = vkWaitSemaphores(device, &waitInfo, timeoutNs);
        if (rc == VK_TIMEOUT) return false;
        check(rc, "vkWaitSemaphores(P18 latest)");
        return true;
    }

    P18Summary summary(uint32_t slotIndex, uint64_t sequence) {
        auto& slot = frame(slotIndex, sequence);
        if (completedValue() < sequence) throw std::runtime_error("P18 frame not ready");
        invalidate(slot.summary);
        P18Summary out{};
        std::memcpy(&out, slot.summary.mapped, sizeof(out));
        p18.summaryReadbackBytes += sizeof(out);
        return out;
    }

    void readback(uint32_t slotIndex, uint64_t sequence,
                  float* distances, uint32_t* hits, uint32_t* ids) {
        auto& slot = frame(slotIndex, sequence);
        if (!distances || !hits || !ids) throw std::runtime_error("null P18 readback output");
        if (completedValue() < sequence) throw std::runtime_error("P18 frame not ready");
        const VkDeviceSize bytesToCopy = VkDeviceSize(slot.rayCount) * sizeof(RayResult);
        check(vkResetCommandBuffer(readbackCmd, 0), "vkResetCommandBuffer(P18 readback)");
        VkCommandBufferBeginInfo beginInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        check(vkBeginCommandBuffer(readbackCmd, &beginInfo), "vkBeginCommandBuffer(P18 readback)");
        VkBufferCopy region{0, 0, bytesToCopy};
        vkCmdCopyBuffer(readbackCmd, slot.result.buffer, readbackScratch.buffer, 1, &region);
        VkMemoryBarrier hostRead{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        hostRead.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        hostRead.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(readbackCmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_HOST_BIT,
                             0, 1, &hostRead, 0, nullptr, 0, nullptr);
        check(vkEndCommandBuffer(readbackCmd), "vkEndCommandBuffer(P18 readback)");
        check(vkResetFences(device, 1, &readbackFence), "vkResetFences(P18 readback)");
        VkSubmitInfo submitInfo{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submitInfo.commandBufferCount = 1;
        submitInfo.pCommandBuffers = &readbackCmd;
        check(vkQueueSubmit(queue, 1, &submitInfo, readbackFence), "vkQueueSubmit(P18 readback)");
        ++p18.readbackFenceWaitCalls;
        check(vkWaitForFences(device, 1, &readbackFence, VK_TRUE, UINT64_MAX),
              "vkWaitForFences(P18 readback)");
        invalidate(readbackScratch);
        const auto* rr = static_cast<const RayResult*>(readbackScratch.mapped);
        for (uint32_t i = 0; i < slot.rayCount; ++i) {
            hits[i] = rr[i].hit;
            ids[i] = rr[i].hit ? rr[i].instanceId : 0;
            float distance = std::numeric_limits<float>::infinity();
            if (rr[i].hit) std::memcpy(&distance, &rr[i].tBits, sizeof(float));
            distances[i] = distance;
        }
        ++p18.fullReadbackFrames;
        p18.fullReadbackBytes += uint64_t(bytesToCopy);
    }

    void release(uint32_t slotIndex, uint64_t sequence) {
        auto& slot = frame(slotIndex, sequence);
        slot.loaned = false;
    }

    uint64_t slotDeviceAddress(uint32_t slotIndex, uint64_t sequence) {
        auto& slot = frame(slotIndex, sequence);
        return uint64_t(address(slot.result.buffer));
    }

    uint64_t allocatedBytes18() const {
        uint64_t total = uint64_t(readbackScratch.size);
        for (const auto& slot : slots)
            total += uint64_t(slot.control.size) + uint64_t(slot.result.size) + uint64_t(slot.summary.size);
        return total;
    }
};
} // namespace

extern "C" {

struct Irv18Frame {
    uint64_t sequence;
    uint32_t slot;
    uint32_t ray_count;
    uint64_t ready_timeline_value;
    uint64_t result_device_address;
    uint64_t result_bytes;
};

struct Irv18Summary {
    uint32_t hit_count;
    uint32_t min_t_bits;
    uint32_t checksum;
    uint32_t ray_count;
};

struct Irv18Stats {
    uint32_t slot_count;
    uint32_t max_rays;
    uint32_t active_loans;
    uint32_t peak_loans;
    uint64_t submitted_sequence;
    uint64_t completed_sequence;
    uint64_t submissions;
    uint64_t nonblocking_submissions;
    uint64_t pool_full_events;
    uint64_t timeline_wait_calls;
    uint64_t scene_drain_wait_calls;
    uint64_t summary_readback_bytes;
    uint64_t full_readback_frames;
    uint64_t full_readback_bytes;
    uint64_t readback_fence_wait_calls;
    uint64_t control_upload_bytes;
    uint64_t gpu_consumer_dispatches;
    uint64_t frame_pool_allocated_bytes;
};

void* irv17_create(const char* ray_spv_path) {
    try {
        gLastError.clear();
        const char* summary = requireEnv("ISAAC_RADEON_P18_SUMMARY_SPV");
        const uint32_t slots = envU32("ISAAC_RADEON_P18_SLOTS", kP18DefaultSlots);
        const uint32_t maxRays = envU32("ISAAC_RADEON_P18_MAX_RAYS", kP18DefaultMaxRays);
        return new P18Backend(ray_spv_path, summary, slots, maxRays);
    } catch (const std::exception& e) {
        gLastError = e.what();
        return nullptr;
    }
}

void irv17_destroy(void* handle) {
    delete static_cast<P18Backend*>(handle);
}

int irv18_submit_lidar(void* handle, const float* origin3, uint32_t azimuth_samples,
                       const float* vertical_angles_rad, uint32_t vertical_count,
                       float yaw_offset_rad, float max_distance, float tmin,
                       Irv18Frame* out) {
    try {
        gLastError.clear();
        if (!handle || !out) throw std::runtime_error("null P18 submit argument");
        auto* b = static_cast<P18Backend*>(handle);
        uint32_t slot = 0;
        const uint64_t seq = b->submitLidar(origin3, azimuth_samples, vertical_angles_rad,
                                            vertical_count, yaw_offset_rad, max_distance,
                                            tmin, &slot);
        if (!seq) {
            gLastError = "P18 frame pool full or GPU slot still busy";
            return -2;
        }
        auto& s = b->frame(slot, seq);
        *out = {seq, slot, s.rayCount, seq, b->slotDeviceAddress(slot, seq),
                uint64_t(s.rayCount) * sizeof(RayResult)};
        return 0;
    } catch (const std::exception& e) { gLastError = e.what(); return -1; }
}

int irv18_poll(void* handle, uint32_t slot, uint64_t sequence, uint32_t* ready) {
    try {
        gLastError.clear();
        if (!handle || !ready) throw std::runtime_error("null P18 poll argument");
        *ready = static_cast<P18Backend*>(handle)->poll(slot, sequence) ? 1u : 0u;
        return 0;
    } catch (const std::exception& e) { gLastError = e.what(); return -1; }
}

int irv18_wait(void* handle, uint32_t slot, uint64_t sequence, uint64_t timeout_ns,
               uint32_t* ready) {
    try {
        gLastError.clear();
        if (!handle || !ready) throw std::runtime_error("null P18 wait argument");
        *ready = static_cast<P18Backend*>(handle)->wait(slot, sequence, timeout_ns) ? 1u : 0u;
        return 0;
    } catch (const std::exception& e) { gLastError = e.what(); return -1; }
}

int irv18_wait_latest(void* handle, uint64_t timeout_ns, uint32_t* ready) {
    try {
        gLastError.clear();
        if (!handle || !ready) throw std::runtime_error("null P18 wait-latest argument");
        *ready = static_cast<P18Backend*>(handle)->waitLatest(timeout_ns) ? 1u : 0u;
        return 0;
    } catch (const std::exception& e) { gLastError = e.what(); return -1; }
}

int irv18_get_summary(void* handle, uint32_t slot, uint64_t sequence, Irv18Summary* out) {
    try {
        gLastError.clear();
        if (!handle || !out) throw std::runtime_error("null P18 summary argument");
        const P18Summary summary = static_cast<P18Backend*>(handle)->summary(slot, sequence);
        *out = {summary.hitCount, summary.minTBits, summary.checksum, summary.rayCount};
        return 0;
    } catch (const std::exception& e) { gLastError = e.what(); return -1; }
}

int irv18_readback(void* handle, uint32_t slot, uint64_t sequence,
                   float* distances, uint32_t* hits, uint32_t* instance_ids) {
    try {
        gLastError.clear();
        if (!handle) throw std::runtime_error("null P18 readback backend");
        static_cast<P18Backend*>(handle)->readback(slot, sequence, distances, hits, instance_ids);
        return 0;
    } catch (const std::exception& e) { gLastError = e.what(); return -1; }
}

int irv18_release(void* handle, uint32_t slot, uint64_t sequence) {
    try {
        gLastError.clear();
        if (!handle) throw std::runtime_error("null P18 release backend");
        static_cast<P18Backend*>(handle)->release(slot, sequence);
        return 0;
    } catch (const std::exception& e) { gLastError = e.what(); return -1; }
}

int irv18_get_stats(void* handle, Irv18Stats* out) {
    try {
        gLastError.clear();
        if (!handle || !out) throw std::runtime_error("null P18 stats argument");
        auto* b = static_cast<P18Backend*>(handle);
        *out = {
            b->slotCount,
            b->maxRays,
            b->activeLoans(),
            b->p18.peakLoans,
            b->nextSequence,
            b->completedValue(),
            b->p18.submissions,
            b->p18.nonblockingSubmissions,
            b->p18.poolFull,
            b->p18.timelineWaitCalls,
            b->p18.sceneDrainWaitCalls,
            b->p18.summaryReadbackBytes,
            b->p18.fullReadbackFrames,
            b->p18.fullReadbackBytes,
            b->p18.readbackFenceWaitCalls,
            b->p18.controlUploadBytes,
            b->p18.gpuConsumerDispatches,
            b->allocatedBytes18(),
        };
        return 0;
    } catch (const std::exception& e) { gLastError = e.what(); return -1; }
}

} // extern "C"
