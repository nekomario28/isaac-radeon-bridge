#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>
#include <unistd.h>

// P21 final safety overlay.
//
// Keep the implementation / ABI from p21-vulkan-retirement.cpp, but hide its
// original close-export entry point. That base entry point can reacquire an
// EXTERNAL-owned buffer directly when an export is cancelled before any
// consumer acquires it. The public entry point below performs a real external
// acquire -> release round-trip on a distinct logical device first.
#define irv21_close_export irv21_close_export_unsafe_base21
#include "p21-vulkan-retirement.cpp"
#undef irv21_close_export

namespace {

struct OwnershipBridge21 {
    P18Backend * producer = nullptr;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    uint32_t queueFamily = UINT32_MAX;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool commandPool = VK_NULL_HANDLE;
    VkCommandBuffer command = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    ImportBuffer points{};
    ImportBuffer meta{};
    VkSemaphore importedTimeline = VK_NULL_HANDLE;

    explicit OwnershipBridge21(P18Backend * p) : producer(p)
    {
        if (!producer) throw std::runtime_error("P21 ownership bridge producer is null");
        physical = producer->physical;
        queueFamily = producer->queueFamily;
        try {
            init();
        } catch (...) {
            cleanup(true);
            throw;
        }
    }

    ~OwnershipBridge21() { cleanup(true); }

    void init()
    {
        const char * extensions[] = {
            VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,
            VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME,
        };
        for (const char * ext : extensions)
            if (!p20shim::hasDeviceExtension(physical, ext))
                throw std::runtime_error(std::string("P21 ownership bridge missing extension: ") + ext);

        float priority = 1.0f;
        VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        q.queueFamilyIndex = queueFamily;
        q.queueCount = 1;
        q.pQueuePriorities = &priority;
        VkDeviceCreateInfo d{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        d.queueCreateInfoCount = 1;
        d.pQueueCreateInfos = &q;
        d.enabledExtensionCount = 2;
        d.ppEnabledExtensionNames = extensions;
        check(::vkCreateDevice(physical, &d, nullptr, &device),
              "vkCreateDevice(P21 ownership bridge)");
        ::vkGetDeviceQueue(device, queueFamily, 0, &queue);

        VkCommandPoolCreateInfo pool{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pool.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        pool.queueFamilyIndex = queueFamily;
        check(::vkCreateCommandPool(device, &pool, nullptr, &commandPool),
              "vkCreateCommandPool(P21 ownership bridge)");
        VkCommandBufferAllocateInfo ca{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ca.commandPool = commandPool;
        ca.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ca.commandBufferCount = 1;
        check(::vkAllocateCommandBuffers(device, &ca, &command),
              "vkAllocateCommandBuffers(P21 ownership bridge)");
        VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        check(::vkCreateFence(device, &fi, nullptr, &fence),
              "vkCreateFence(P21 ownership bridge)");
    }

    ImportBuffer importBuffer(int sourceFd, VkDeviceSize bufferBytes,
                              VkDeviceSize allocationBytes, uint32_t memoryTypeIndex)
    {
        int fd = ::dup(sourceFd);
        if (fd < 0) throw std::runtime_error("dup(P21 ownership memory fd) failed");
        ImportBuffer out{};
        VkExternalMemoryBufferCreateInfo external{
            VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
        external.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.pNext = &external;
        bi.size = bufferBytes;
        bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VkResult rc = ::vkCreateBuffer(device, &bi, nullptr, &out.buffer);
        if (rc != VK_SUCCESS) {
            ::close(fd);
            check(rc, "vkCreateBuffer(P21 ownership import)");
        }

        VkMemoryRequirements req{};
        ::vkGetBufferMemoryRequirements(device, out.buffer, &req);
        if ((req.memoryTypeBits & (1u << memoryTypeIndex)) == 0) {
            ::close(fd);
            ::vkDestroyBuffer(device, out.buffer, nullptr);
            throw std::runtime_error("P21 ownership OPAQUE_FD memory type incompatible");
        }
        VkImportMemoryFdInfoKHR importInfo{VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR};
        importInfo.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
        importInfo.fd = fd;
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.pNext = &importInfo;
        ai.allocationSize = allocationBytes;
        ai.memoryTypeIndex = memoryTypeIndex;
        rc = ::vkAllocateMemory(device, &ai, nullptr, &out.memory);
        if (rc != VK_SUCCESS) {
            ::close(fd);
            ::vkDestroyBuffer(device, out.buffer, nullptr);
            check(rc, "vkAllocateMemory(P21 ownership import)");
        }
        // Successful OPAQUE_FD import transfers ownership of the duplicated fd.
        rc = ::vkBindBufferMemory(device, out.buffer, out.memory, 0);
        if (rc != VK_SUCCESS) {
            ::vkDestroyBuffer(device, out.buffer, nullptr);
            ::vkFreeMemory(device, out.memory, nullptr);
            check(rc, "vkBindBufferMemory(P21 ownership import)");
        }
        return out;
    }

    VkSemaphore importTimeline(int sourceFd)
    {
        int fd = ::dup(sourceFd);
        if (fd < 0) throw std::runtime_error("dup(P21 ownership semaphore fd) failed");
        VkSemaphoreTypeCreateInfo type{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
        type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        type.initialValue = 0;
        VkSemaphoreCreateInfo ci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        ci.pNext = &type;
        VkSemaphore semaphore = VK_NULL_HANDLE;
        VkResult rc = ::vkCreateSemaphore(device, &ci, nullptr, &semaphore);
        if (rc != VK_SUCCESS) {
            ::close(fd);
            check(rc, "vkCreateSemaphore(P21 ownership import)");
        }
        auto importFd = reinterpret_cast<PFN_vkImportSemaphoreFdKHR>(
            ::vkGetDeviceProcAddr(device, "vkImportSemaphoreFdKHR"));
        if (!importFd) {
            ::close(fd);
            ::vkDestroySemaphore(device, semaphore, nullptr);
            throw std::runtime_error("missing vkImportSemaphoreFdKHR(P21 ownership)");
        }
        VkImportSemaphoreFdInfoKHR ii{VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR};
        ii.semaphore = semaphore;
        ii.flags = 0;
        ii.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
        ii.fd = fd;
        rc = importFd(device, &ii);
        if (rc != VK_SUCCESS) {
            ::close(fd);
            ::vkDestroySemaphore(device, semaphore, nullptr);
            check(rc, "vkImportSemaphoreFdKHR(P21 ownership)");
        }
        return semaphore;
    }

    static std::array<VkBufferMemoryBarrier, 2> barriers(
        VkBuffer pointBuffer, VkDeviceSize pointBytes,
        VkBuffer metaBuffer, VkDeviceSize metaBytes,
        uint32_t srcFamily, uint32_t dstFamily)
    {
        std::array<VkBufferMemoryBarrier, 2> out{};
        out[0].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        out[0].srcAccessMask = 0;
        out[0].dstAccessMask = 0;
        out[0].srcQueueFamilyIndex = srcFamily;
        out[0].dstQueueFamilyIndex = dstFamily;
        out[0].buffer = pointBuffer;
        out[0].offset = 0;
        out[0].size = pointBytes;
        out[1] = out[0];
        out[1].buffer = metaBuffer;
        out[1].size = metaBytes;
        return out;
    }

    void handBack(const Irv21Export & desc)
    {
        points = importBuffer(desc.point_fd, desc.point_buffer_bytes,
                              desc.point_allocation_bytes,
                              desc.point_memory_type_index);
        meta = importBuffer(desc.meta_fd, desc.meta_buffer_bytes,
                            desc.meta_allocation_bytes,
                            desc.meta_memory_type_index);
        importedTimeline = importTimeline(desc.semaphore_fd);

        check(::vkResetCommandBuffer(command, 0),
              "vkResetCommandBuffer(P21 ownership bridge)");
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        check(::vkBeginCommandBuffer(command, &begin),
              "vkBeginCommandBuffer(P21 ownership bridge)");
        auto acquire = barriers(
            points.buffer, desc.point_buffer_bytes,
            meta.buffer, desc.meta_buffer_bytes,
            VK_QUEUE_FAMILY_EXTERNAL, queueFamily);
        ::vkCmdPipelineBarrier(command,
                               VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                               VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                               0, 0, nullptr,
                               uint32_t(acquire.size()), acquire.data(), 0, nullptr);
        auto release = barriers(
            points.buffer, desc.point_buffer_bytes,
            meta.buffer, desc.meta_buffer_bytes,
            queueFamily, VK_QUEUE_FAMILY_EXTERNAL);
        ::vkCmdPipelineBarrier(command,
                               VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                               VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                               0, 0, nullptr,
                               uint32_t(release.size()), release.data(), 0, nullptr);
        check(::vkEndCommandBuffer(command),
              "vkEndCommandBuffer(P21 ownership bridge)");

        uint64_t waitValues[] = {desc.ready_timeline_value};
        uint64_t signalValues[] = {desc.completion_timeline_value};
        VkTimelineSemaphoreSubmitInfo timeline{
            VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
        timeline.waitSemaphoreValueCount = 1;
        timeline.pWaitSemaphoreValues = waitValues;
        timeline.signalSemaphoreValueCount = 1;
        timeline.pSignalSemaphoreValues = signalValues;
        VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.pNext = &timeline;
        submit.waitSemaphoreCount = 1;
        submit.pWaitSemaphores = &importedTimeline;
        submit.pWaitDstStageMask = &waitStage;
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &command;
        submit.signalSemaphoreCount = 1;
        submit.pSignalSemaphores = &importedTimeline;
        check(::vkResetFences(device, 1, &fence),
              "vkResetFences(P21 ownership bridge)");
        check(::vkQueueSubmit(queue, 1, &submit, fence),
              "vkQueueSubmit(P21 external cancel acquire/release)");
        check(::vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX),
              "vkWaitForFences(P21 ownership bridge)");

        // Fence completion proves this temporary importer has no in-flight use;
        // exact destruction avoids a steady-state vkDeviceWaitIdle.
        cleanup(false);
    }

    void cleanupBuffer(ImportBuffer & b)
    {
        if (!device) { b = {}; return; }
        if (b.buffer) ::vkDestroyBuffer(device, b.buffer, nullptr);
        if (b.memory) ::vkFreeMemory(device, b.memory, nullptr);
        b = {};
    }

    void cleanup(bool wait)
    {
        if (!device) return;
        if (wait) {
            // Failure / teardown fallback only. Successful cancellation calls
            // cleanup(false) after its fence has completed.
            (void)::vkDeviceWaitIdle(device);
        }
        cleanupBuffer(meta);
        cleanupBuffer(points);
        if (importedTimeline) ::vkDestroySemaphore(device, importedTimeline, nullptr);
        importedTimeline = VK_NULL_HANDLE;
        if (fence) ::vkDestroyFence(device, fence, nullptr);
        fence = VK_NULL_HANDLE;
        if (commandPool) ::vkDestroyCommandPool(device, commandPool, nullptr);
        commandPool = VK_NULL_HANDLE;
        command = VK_NULL_HANDLE;
        ::vkDestroyDevice(device, nullptr);
        device = VK_NULL_HANDLE;
        queue = VK_NULL_HANDLE;
    }
};

void preflightFinalGeometryRemoval21(P18Backend & backend,
                                     RetirementState21 & retirement,
                                     uint32_t geometryId)
{
    auto meshIt = backend.meshes.find(geometryId);
    if (meshIt == backend.meshes.end())
        throw std::runtime_error("P21 checked removal geometry missing");
    const uint64_t oldBytes = meshBytes21(meshIt->second);
    const uint64_t sceneBytes = asBytes21(backend.tlas) +
                                bufferBytes21(backend.instances) +
                                bufferBytes21(backend.tlasScratch);
    retirement.collect();
    const uint64_t alreadyRequired = retirement.pendingRetireBytes +
                                     retirement.stagedMeshBytes;
    const bool bytesOverflowBound =
        alreadyRequired > retirement.maxRetireBytes ||
        oldBytes > retirement.maxRetireBytes - std::min(
            retirement.maxRetireBytes, alreadyRequired) ||
        sceneBytes > retirement.maxRetireBytes - std::min(
            retirement.maxRetireBytes, alreadyRequired + std::min(
                oldBytes, retirement.maxRetireBytes -
                    std::min(retirement.maxRetireBytes, alreadyRequired)));
    if (uint64_t(retirement.retireQueue.size()) + 1u > retirement.maxRetireRecords ||
        bytesOverflowBound) {
        ++retirement.stats.backpressureEvents;
        throw std::runtime_error("P21 checked geometry removal retirement bound reached");
    }
    // Reserve any host-side storage that could allocate before mutating the
    // native instance table. Capacity covers both the retiring BLAS and the
    // current published TLAS/instance/scratch record that the same commit will
    // retire after the removal.
    retirement.stagedMeshes.reserve(retirement.stagedMeshes.size() + 1u);
}

} // namespace

extern "C" {

int irv21_close_export(void * handle, Irv21Export * desc, uint64_t * retire_value)
{
    try {
        gLastError.clear();
        if (!handle || !desc) throw std::runtime_error("null P21 close argument");
        LeaseKey21 key{desc->slot, desc->generation};
        auto & state = retirement21(handle);
        auto it = state.leases.find(key);
        if (it == state.leases.end() || it->second.sequence != desc->sequence)
            throw std::runtime_error("stale P21 close generation");

        if (!it->second.reacquireScheduled) {
            if (!it->second.consumed && !it->second.cancelled) {
                // A producer -> EXTERNAL release cannot be undone by a producer
                // acquire alone. Make a distinct logical device acquire and
                // release the two imported buffers, signaling the same per-slot
                // timeline completion value used by a real consumer.
                OwnershipBridge21 bridge(static_cast<P18Backend *>(handle));
                bridge.handBack(*desc);
                it->second.cancelled = true;
                ++state.stats.cancellations;
            }
            state.scheduleProducerReacquire(key, desc->completion_timeline_value);
        }

        if (retire_value) *retire_value = it->second.retireValue;
        if (desc->point_fd >= 0) ::close(desc->point_fd);
        if (desc->meta_fd >= 0) ::close(desc->meta_fd);
        if (desc->semaphore_fd >= 0) ::close(desc->semaphore_fd);
        desc->point_fd = desc->meta_fd = desc->semaphore_fd = -1;
        return 0;
    } catch (const std::exception & e) {
        gLastError = e.what();
        return -1;
    }
}

int irv21_remove_path_checked(void * handle, uint32_t object_id,
                              uint32_t geometry_id, uint32_t final_geometry_ref)
{
    try {
        gLastError.clear();
        if (!handle) throw std::runtime_error("null P21 checked-remove backend");
        auto * backend = static_cast<P18Backend *>(handle);
        auto instanceIt = backend->p17Instances.find(object_id);
        if (instanceIt == backend->p17Instances.end())
            throw std::runtime_error("P21 checked-remove instance missing");
        if (instanceIt->second.geometryId != geometry_id)
            throw std::runtime_error("P21 checked-remove geometry mismatch");

        auto & retirement = retirement21(handle);
        uint64_t oldBytes = 0;
        if (final_geometry_ref) {
            uint32_t nativeRefs = 0;
            for (const auto & item : backend->p17Instances)
                nativeRefs += item.second.geometryId == geometry_id ? 1u : 0u;
            if (nativeRefs != 1u)
                throw std::runtime_error("P21 final-reference removal disagrees with native refs");
            auto meshIt = backend->meshes.find(geometry_id);
            if (meshIt == backend->meshes.end())
                throw std::runtime_error("P21 checked-remove mesh missing");
            oldBytes = meshBytes21(meshIt->second);
            preflightFinalGeometryRemoval21(*backend, retirement, geometry_id);
        }

        // Capacity and host allocation are proven before this first mutation.
        const int removeRc = irv17_remove_instance(handle, object_id);
        if (removeRc != 0) return removeRc;

        if (final_geometry_ref) {
            auto meshIt = backend->meshes.find(geometry_id);
            if (meshIt == backend->meshes.end())
                throw std::runtime_error("P21 checked-remove mesh disappeared");
            P16Mesh old = std::move(meshIt->second);
            backend->meshes.erase(meshIt);
            retirement.stagedMeshBytes += oldBytes;
            retirement.stagedLastReader = std::max(
                retirement.stagedLastReader, backend->nextSequence);
            retirement.stagedMeshes.push_back(std::move(old));
            ++retirement.stats.blasReplacementRetires;
            ++backend->p16stats.removals;
            backend->p16stats.meshCount = uint32_t(backend->meshes.size());
            backend->p16TlasDirty = true;
            backend->p16TlasNeedsRebuild = true;
            backend->sceneReady = false;
        }
        return 0;
    } catch (const std::exception & e) {
        gLastError = e.what();
        return -1;
    }
}

} // extern "C"
