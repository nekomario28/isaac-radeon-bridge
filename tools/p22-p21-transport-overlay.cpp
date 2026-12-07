#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include <unistd.h>

// Build the exact canonical P21 implementation in this translation unit, then
// add transport-only P22 entry points. P21 remains the sole owner of slot,
// generation, completion, reacquire, retirement, and collection state.
#include "p21-vulkan-retirement-final.cpp"

extern "C" void irv22_set_dma_import_mode(uint32_t enabled);

namespace {

struct CaptureBuffer22 {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    VkMemoryPropertyFlags properties = 0;
    void * mapped = nullptr;
};

struct Capture22 {
    std::vector<uint8_t> points;
    std::vector<uint8_t> meta;
};

uint32_t chooseMemoryType22(VkPhysicalDevice physical, uint32_t bits,
                            VkMemoryPropertyFlags required,
                            VkMemoryPropertyFlags preferred = 0)
{
    VkPhysicalDeviceMemoryProperties props{};
    vkGetPhysicalDeviceMemoryProperties(physical, &props);
    uint32_t fallback = UINT32_MAX;
    for (uint32_t i = 0; i < props.memoryTypeCount; ++i) {
        if ((bits & (1u << i)) == 0) continue;
        const auto flags = props.memoryTypes[i].propertyFlags;
        if ((flags & required) != required) continue;
        if (fallback == UINT32_MAX) fallback = i;
        if ((flags & preferred) == preferred) return i;
    }
    if (fallback == UINT32_MAX) throw std::runtime_error("P22 no compatible memory type");
    return fallback;
}

class CaptureImporter22 {
public:
    explicit CaptureImporter22(P18Backend * producer)
        : producer_(producer), physical_(producer ? producer->physical : VK_NULL_HANDLE),
          queueFamily_(producer ? producer->queueFamily : UINT32_MAX)
    {
        if (!producer_) throw std::runtime_error("P22 capture producer is null");
        init();
    }

    ~CaptureImporter22() { cleanup(); }

    Capture22 capture(int pointFd, int metaFd, int semaphoreFd,
                      const Irv21Export & desc,
                      VkExternalMemoryHandleTypeFlagBits memoryHandle,
                      uint64_t waitValue, uint64_t signalValue)
    {
        CaptureBuffer22 points = importBuffer(
            pointFd, desc.point_buffer_bytes, desc.point_allocation_bytes,
            desc.point_memory_type_index, memoryHandle);
        CaptureBuffer22 meta = importBuffer(
            metaFd, desc.meta_buffer_bytes, desc.meta_allocation_bytes,
            desc.meta_memory_type_index, memoryHandle);
        CaptureBuffer22 pointReadback = makeReadback(desc.point_buffer_bytes);
        CaptureBuffer22 metaReadback = makeReadback(desc.meta_buffer_bytes);
        VkSemaphore timeline = importTimeline(semaphoreFd);

        try {
            check(vkResetCommandBuffer(command_, 0), "vkResetCommandBuffer(P22 capture)");
            VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            check(vkBeginCommandBuffer(command_, &begin), "vkBeginCommandBuffer(P22 capture)");

            std::array<VkBufferMemoryBarrier, 2> acquire{};
            acquire[0].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
            acquire[0].srcAccessMask = 0;
            acquire[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            acquire[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL;
            acquire[0].dstQueueFamilyIndex = queueFamily_;
            acquire[0].buffer = points.buffer;
            acquire[0].offset = 0;
            acquire[0].size = points.size;
            acquire[1] = acquire[0];
            acquire[1].buffer = meta.buffer;
            acquire[1].size = meta.size;
            vkCmdPipelineBarrier(command_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                                 0, nullptr, uint32_t(acquire.size()), acquire.data(), 0, nullptr);

            VkBufferCopy pointCopy{0, 0, points.size};
            VkBufferCopy metaCopy{0, 0, meta.size};
            vkCmdCopyBuffer(command_, points.buffer, pointReadback.buffer, 1, &pointCopy);
            vkCmdCopyBuffer(command_, meta.buffer, metaReadback.buffer, 1, &metaCopy);

            std::array<VkBufferMemoryBarrier, 2> release{};
            release[0].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
            release[0].srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            release[0].dstAccessMask = 0;
            release[0].srcQueueFamilyIndex = queueFamily_;
            release[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL;
            release[0].buffer = points.buffer;
            release[0].offset = 0;
            release[0].size = points.size;
            release[1] = release[0];
            release[1].buffer = meta.buffer;
            release[1].size = meta.size;
            vkCmdPipelineBarrier(command_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0,
                                 0, nullptr, uint32_t(release.size()), release.data(), 0, nullptr);

            VkMemoryBarrier host{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            host.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            host.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
            vkCmdPipelineBarrier(command_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_HOST_BIT, 0,
                                 1, &host, 0, nullptr, 0, nullptr);
            check(vkEndCommandBuffer(command_), "vkEndCommandBuffer(P22 capture)");

            uint64_t waitValues[] = {waitValue};
            uint64_t signalValues[] = {signalValue};
            VkTimelineSemaphoreSubmitInfo timelineInfo{
                VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
            timelineInfo.waitSemaphoreValueCount = 1;
            timelineInfo.pWaitSemaphoreValues = waitValues;
            timelineInfo.signalSemaphoreValueCount = 1;
            timelineInfo.pSignalSemaphoreValues = signalValues;
            VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
            VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            submit.pNext = &timelineInfo;
            submit.waitSemaphoreCount = 1;
            submit.pWaitSemaphores = &timeline;
            submit.pWaitDstStageMask = &waitStage;
            submit.commandBufferCount = 1;
            submit.pCommandBuffers = &command_;
            submit.signalSemaphoreCount = 1;
            submit.pSignalSemaphores = &timeline;
            check(vkResetFences(device_, 1, &fence_), "vkResetFences(P22 capture)");
            check(vkQueueSubmit(queue_, 1, &submit, fence_), "vkQueueSubmit(P22 capture)");
            check(vkWaitForFences(device_, 1, &fence_, VK_TRUE, UINT64_MAX),
                  "vkWaitForFences(P22 capture)");

            invalidate(pointReadback);
            invalidate(metaReadback);
            Capture22 out;
            out.points.resize(size_t(pointReadback.size));
            out.meta.resize(size_t(metaReadback.size));
            std::memcpy(out.points.data(), pointReadback.mapped, out.points.size());
            std::memcpy(out.meta.data(), metaReadback.mapped, out.meta.size());

            destroyBuffer(metaReadback);
            destroyBuffer(pointReadback);
            destroyBuffer(meta);
            destroyBuffer(points);
            vkDestroySemaphore(device_, timeline, nullptr);
            return out;
        } catch (...) {
            if (timeline) vkDestroySemaphore(device_, timeline, nullptr);
            destroyBuffer(metaReadback);
            destroyBuffer(pointReadback);
            destroyBuffer(meta);
            destroyBuffer(points);
            throw;
        }
    }

private:
    P18Backend * producer_ = nullptr;
    VkPhysicalDevice physical_ = VK_NULL_HANDLE;
    uint32_t queueFamily_ = UINT32_MAX;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    VkCommandPool pool_ = VK_NULL_HANDLE;
    VkCommandBuffer command_ = VK_NULL_HANDLE;
    VkFence fence_ = VK_NULL_HANDLE;

    void init()
    {
        const char * extensions[] = {
            VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,
            VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME,
            VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME,
        };
        float priority = 1.0f;
        VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        q.queueFamilyIndex = queueFamily_;
        q.queueCount = 1;
        q.pQueuePriorities = &priority;
        VkPhysicalDeviceTimelineSemaphoreFeatures timeline{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES};
        timeline.timelineSemaphore = VK_TRUE;
        VkDeviceCreateInfo d{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        d.pNext = &timeline;
        d.queueCreateInfoCount = 1;
        d.pQueueCreateInfos = &q;
        d.enabledExtensionCount = uint32_t(std::size(extensions));
        d.ppEnabledExtensionNames = extensions;
        check(vkCreateDevice(physical_, &d, nullptr, &device_), "vkCreateDevice(P22 capture)");
        vkGetDeviceQueue(device_, queueFamily_, 0, &queue_);
        VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        pci.queueFamilyIndex = queueFamily_;
        check(vkCreateCommandPool(device_, &pci, nullptr, &pool_),
              "vkCreateCommandPool(P22 capture)");
        VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cai.commandPool = pool_;
        cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cai.commandBufferCount = 1;
        check(vkAllocateCommandBuffers(device_, &cai, &command_),
              "vkAllocateCommandBuffers(P22 capture)");
        VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        check(vkCreateFence(device_, &fi, nullptr, &fence_), "vkCreateFence(P22 capture)");
    }

    CaptureBuffer22 importBuffer(int sourceFd, VkDeviceSize bufferBytes,
                                 VkDeviceSize allocationBytes, uint32_t memoryTypeIndex,
                                 VkExternalMemoryHandleTypeFlagBits handleType)
    {
        int fd = ::dup(sourceFd);
        if (fd < 0) throw std::runtime_error("dup(P22 import memory fd) failed");
        CaptureBuffer22 out;
        out.size = bufferBytes;
        VkExternalMemoryBufferCreateInfo external{
            VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
        external.handleTypes = handleType;
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.pNext = &external;
        bi.size = bufferBytes;
        bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VkResult rc = vkCreateBuffer(device_, &bi, nullptr, &out.buffer);
        if (rc != VK_SUCCESS) {
            ::close(fd);
            check(rc, "vkCreateBuffer(P22 import)");
        }
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device_, out.buffer, &req);
        uint32_t bits = req.memoryTypeBits;
        if (handleType == VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT) {
            auto getProps = reinterpret_cast<PFN_vkGetMemoryFdPropertiesKHR>(
                vkGetDeviceProcAddr(device_, "vkGetMemoryFdPropertiesKHR"));
            if (!getProps) {
                ::close(fd);
                throw std::runtime_error("missing vkGetMemoryFdPropertiesKHR(P22)");
            }
            VkMemoryFdPropertiesKHR props{VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR};
            check(getProps(device_, handleType, sourceFd, &props),
                  "vkGetMemoryFdPropertiesKHR(P22 DMA_BUF)");
            bits &= props.memoryTypeBits;
        }
        if ((bits & (1u << memoryTypeIndex)) == 0) {
            ::close(fd);
            throw std::runtime_error("P22 source memory type incompatible with import view");
        }
        VkImportMemoryFdInfoKHR importInfo{VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR};
        importInfo.handleType = handleType;
        importInfo.fd = fd;
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.pNext = &importInfo;
        ai.allocationSize = allocationBytes;
        ai.memoryTypeIndex = memoryTypeIndex;
        rc = vkAllocateMemory(device_, &ai, nullptr, &out.memory);
        if (rc != VK_SUCCESS) {
            ::close(fd);
            vkDestroyBuffer(device_, out.buffer, nullptr);
            out.buffer = VK_NULL_HANDLE;
            check(rc, "vkAllocateMemory(P22 import)");
        }
        check(vkBindBufferMemory(device_, out.buffer, out.memory, 0),
              "vkBindBufferMemory(P22 import)");
        return out;
    }

    CaptureBuffer22 makeReadback(VkDeviceSize bytes)
    {
        CaptureBuffer22 out;
        out.size = bytes;
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.size = bytes;
        bi.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        check(vkCreateBuffer(device_, &bi, nullptr, &out.buffer),
              "vkCreateBuffer(P22 readback)");
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device_, out.buffer, &req);
        const uint32_t mt = chooseMemoryType22(
            physical_, req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
        VkPhysicalDeviceMemoryProperties props{};
        vkGetPhysicalDeviceMemoryProperties(physical_, &props);
        out.properties = props.memoryTypes[mt].propertyFlags;
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = mt;
        check(vkAllocateMemory(device_, &ai, nullptr, &out.memory),
              "vkAllocateMemory(P22 readback)");
        check(vkBindBufferMemory(device_, out.buffer, out.memory, 0),
              "vkBindBufferMemory(P22 readback)");
        check(vkMapMemory(device_, out.memory, 0, VK_WHOLE_SIZE, 0, &out.mapped),
              "vkMapMemory(P22 readback)");
        return out;
    }

    VkSemaphore importTimeline(int sourceFd)
    {
        int fd = ::dup(sourceFd);
        if (fd < 0) throw std::runtime_error("dup(P22 timeline fd) failed");
        VkSemaphoreTypeCreateInfo type{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
        type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        VkSemaphoreCreateInfo ci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        ci.pNext = &type;
        VkSemaphore sem = VK_NULL_HANDLE;
        VkResult rc = vkCreateSemaphore(device_, &ci, nullptr, &sem);
        if (rc != VK_SUCCESS) {
            ::close(fd);
            check(rc, "vkCreateSemaphore(P22 timeline import)");
        }
        auto importFd = reinterpret_cast<PFN_vkImportSemaphoreFdKHR>(
            vkGetDeviceProcAddr(device_, "vkImportSemaphoreFdKHR"));
        if (!importFd) {
            ::close(fd);
            vkDestroySemaphore(device_, sem, nullptr);
            throw std::runtime_error("missing vkImportSemaphoreFdKHR(P22)");
        }
        VkImportSemaphoreFdInfoKHR ii{VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR};
        ii.semaphore = sem;
        ii.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
        ii.fd = fd;
        rc = importFd(device_, &ii);
        if (rc != VK_SUCCESS) {
            ::close(fd);
            vkDestroySemaphore(device_, sem, nullptr);
            check(rc, "vkImportSemaphoreFdKHR(P22)");
        }
        return sem;
    }

    void invalidate(CaptureBuffer22 & buffer)
    {
        if ((buffer.properties & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0) return;
        VkMappedMemoryRange range{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
        range.memory = buffer.memory;
        range.size = VK_WHOLE_SIZE;
        check(vkInvalidateMappedMemoryRanges(device_, 1, &range),
              "vkInvalidateMappedMemoryRanges(P22)");
    }

    void destroyBuffer(CaptureBuffer22 & buffer)
    {
        if (buffer.mapped) vkUnmapMemory(device_, buffer.memory);
        if (buffer.buffer) vkDestroyBuffer(device_, buffer.buffer, nullptr);
        if (buffer.memory) vkFreeMemory(device_, buffer.memory, nullptr);
        buffer = {};
    }

    void cleanup()
    {
        if (!device_) return;
        if (fence_) vkDestroyFence(device_, fence_, nullptr);
        if (pool_) vkDestroyCommandPool(device_, pool_, nullptr);
        vkDestroyDevice(device_, nullptr);
        device_ = VK_NULL_HANDLE;
    }
};

struct DmaImportMode22 {
    DmaImportMode22() { irv22_set_dma_import_mode(1); }
    ~DmaImportMode22() { irv22_set_dma_import_mode(0); }
};

int exportDmaBuf22(P18Backend * backend, VkDeviceMemory memory)
{
    auto getFd = reinterpret_cast<PFN_vkGetMemoryFdKHR>(
        vkGetDeviceProcAddr(backend->device, "vkGetMemoryFdKHR"));
    if (!getFd) throw std::runtime_error("missing vkGetMemoryFdKHR(P22)");
    VkMemoryGetFdInfoKHR info{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR};
    info.memory = memory;
    info.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    int fd = -1;
    check(getFd(backend->device, &info, &fd), "vkGetMemoryFdKHR(P22 DMA_BUF)");
    if (fd < 0) throw std::runtime_error("P22 DMA_BUF export returned invalid fd");
    return fd;
}

bool failAfterStage22(const char * stage)
{
    const char * value = std::getenv("ISAAC_RADEON_P22_FAIL_AFTER_STAGE");
    return value && std::string(value) == stage;
}

void recoverAdvancedTimeline22(void * handle, Irv21Export * desc,
                               const LeaseKey21 & key, uint64_t completedValue)
{
    if (!completedValue) return;
    auto & state = retirement21(handle);
    auto it = state.leases.find(key);
    if (it == state.leases.end() || it->second.sequence != desc->sequence)
        throw std::runtime_error("P22 recovery lost canonical P21 lease");
    if (key.slot >= state.slots.size())
        throw std::runtime_error("P22 recovery slot out of range");

    auto & clock = state.slots[key.slot];
    clock.nextExternalValue = std::max(clock.nextExternalValue, completedValue);
    it->second.completionValue = completedValue;
    desc->completion_timeline_value = completedValue;

    if (!it->second.reacquireScheduled) {
        if (!it->second.consumed && !it->second.cancelled) {
            it->second.cancelled = true;
            ++state.stats.cancellations;
        }
        state.scheduleProducerReacquire(key, completedValue);
    }
}

}  // namespace

extern "C" {

struct Irv22ParitySummary {
    uint32_t count;
    uint32_t min_range_bits;
    uint32_t checksum;
    uint32_t source_ray_count;
    uint64_t retire_value;
    uint64_t point_bytes_compared;
    uint64_t meta_bytes_compared;
    uint64_t consumer_evidence_readback_bytes;
    uint32_t point_exact;
    uint32_t meta_exact;
    uint32_t same_allocation_dual_export;
    uint32_t dma_summary_ok;
};

int irv22_consume_compare_same_allocation(
    void * handle, Irv21Export * desc, const char * importer_spv_path,
    Irv22ParitySummary * out)
{
    int pointDmaFd = -1;
    int metaDmaFd = -1;
    uint64_t lastCompletedValue = 0;
    LeaseKey21 recoveryKey{};
    bool recoveryKeyValid = false;
    try {
        gLastError.clear();
        if (!handle || !desc || !out)
            throw std::runtime_error("null P22 Phase 2 argument");
        if (desc->point_fd < 0 || desc->meta_fd < 0 || desc->semaphore_fd < 0)
            throw std::runtime_error("P22 descriptor contains closed fd");

        LeaseKey21 key{desc->slot, desc->generation};
        recoveryKey = key;
        recoveryKeyValid = true;
        auto & state = retirement21(handle);
        auto it = state.leases.find(key);
        if (it == state.leases.end() || it->second.sequence != desc->sequence)
            throw std::runtime_error("stale P22/P21 external generation");
        if (it->second.consumed || it->second.cancelled || it->second.reacquireScheduled)
            throw std::runtime_error("P22/P21 generation already completed");
        auto & p19 = p19State(handle);
        auto & frame = p19.frame(desc->slot, desc->sequence);
        auto * backend = static_cast<P18Backend *>(handle);

        // Fail before any transport submission if the canonical P21 retirement
        // ledger cannot accept the eventual reacquire record. This keeps the
        // irreversible external timeline work behind the P21 capacity check.
        state.ensureCapacity(it->second.bytes);

        pointDmaFd = exportDmaBuf22(backend, frame.points.memory);
        metaDmaFd = exportDmaBuf22(backend, frame.meta.memory);

        auto & clock = state.slots[desc->slot];
        const uint64_t opaqueComplete = desc->completion_timeline_value;
        if (clock.nextExternalValue != opaqueComplete)
            throw std::runtime_error("P22 expected fresh P21 completion point");
        if (opaqueComplete > std::numeric_limits<uint64_t>::max() - 2u)
            throw std::runtime_error("P22 per-slot timeline exhausted");
        const uint64_t dmaCaptureComplete = opaqueComplete + 1u;
        const uint64_t dmaSummaryComplete = opaqueComplete + 2u;

        // The +1/+2 values are local candidates until GPU work actually
        // reaches them. Do not mutate the canonical P21 clock/lease first.
        CaptureImporter22 opaqueCapture(backend);
        const Capture22 opaque = opaqueCapture.capture(
            desc->point_fd, desc->meta_fd, desc->semaphore_fd, *desc,
            VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
            desc->ready_timeline_value, opaqueComplete);
        lastCompletedValue = opaqueComplete;
        if (failAfterStage22("opaque"))
            throw std::runtime_error("P22 injected failure after OPAQUE capture");

        CaptureImporter22 dmaCapture(backend);
        const Capture22 dma = dmaCapture.capture(
            pointDmaFd, metaDmaFd, desc->semaphore_fd, *desc,
            VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
            opaqueComplete, dmaCaptureComplete);
        lastCompletedValue = dmaCaptureComplete;
        if (failAfterStage22("dma"))
            throw std::runtime_error("P22 injected failure after DMA_BUF capture");

        const bool pointExact = opaque.points == dma.points;
        const bool metaExact = opaque.meta == dma.meta;
        if (!pointExact || !metaExact)
            throw std::runtime_error("P22 OPAQUE_FD vs DMA_BUF payload mismatch");

        Irv20Export dmaBase = baseExport21(
            pointDmaFd, metaDmaFd, desc->semaphore_fd,
            desc->slot, desc->sequence, dmaCaptureComplete,
            desc->point_buffer_bytes, desc->point_allocation_bytes,
            desc->point_memory_type_index, desc->point_stride,
            desc->meta_buffer_bytes, desc->meta_allocation_bytes,
            desc->meta_memory_type_index, desc->ray_count);
        Importer20 importer(backend, importer_spv_path);
        P20Summary summary{};
        {
            DmaImportMode22 dmaMode;
            summary = consumeExternal21(importer, dmaBase, dmaSummaryComplete);
        }
        lastCompletedValue = dmaSummaryComplete;
        cleanupCompletedImporter21(importer);

        // Commit Phase-2 transport progress to P21 only after exact parity and
        // the real DMA summary consumer have completed. P21 remains the only
        // lifecycle/retirement authority.
        clock.nextExternalValue = dmaSummaryComplete;
        it->second.completionValue = dmaSummaryComplete;
        desc->completion_timeline_value = dmaSummaryComplete;
        const uint64_t retireValue = state.scheduleProducerReacquire(
            key, dmaSummaryComplete);
        it->second.consumed = true;
        ++state.stats.consumes;

        *out = {};
        out->count = summary.count;
        out->min_range_bits = summary.minRangeBits;
        out->checksum = summary.checksum;
        out->source_ray_count = summary.sourceRayCount;
        out->retire_value = retireValue;
        out->point_bytes_compared = opaque.points.size();
        out->meta_bytes_compared = opaque.meta.size();
        out->consumer_evidence_readback_bytes =
            2u * uint64_t(opaque.points.size() + opaque.meta.size()) + sizeof(P20Summary);
        out->point_exact = pointExact ? 1u : 0u;
        out->meta_exact = metaExact ? 1u : 0u;
        out->same_allocation_dual_export = 1u;
        out->dma_summary_ok = 1u;

        ::close(pointDmaFd);
        ::close(metaDmaFd);
        return 0;
    } catch (const std::exception & e) {
        if (pointDmaFd >= 0) ::close(pointDmaFd);
        if (metaDmaFd >= 0) ::close(metaDmaFd);
        irv22_set_dma_import_mode(0);
        std::string error = e.what();
        if (handle && desc && recoveryKeyValid && lastCompletedValue) {
            try {
                // A completed capture has already acquired and released the
                // buffers back to EXTERNAL. Hand the exact reached timeline
                // value to canonical P21 cancellation/reacquire rather than
                // pretending the transport never advanced.
                recoverAdvancedTimeline22(
                    handle, desc, recoveryKey, lastCompletedValue);
            } catch (const std::exception & recoveryError) {
                error += std::string("; P22 recovery failed: ") + recoveryError.what();
            }
        }
        gLastError = error;
        return -1;
    }
}

}  // extern "C"
