#include <vulkan/vulkan.h>

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <stdexcept>
#include <utility>
#include <unistd.h>

// Reuse the first P20 implementation, but rename its public C entry points so
// this overlay can add the queue-family ownership handshake required by Vulkan
// external memory without duplicating P18/P19 allocation/export plumbing.
#define irv20_init irv20_init_base
#define irv20_cleanup irv20_cleanup_base
#define irv20_get_caps irv20_get_caps_base
#define irv20_export_frame irv20_export_frame_base
#define irv20_consume_exported irv20_consume_exported_base
#define irv20_close_export irv20_close_export_base
#include "p20-vulkan-zero-copy-interop.cpp"
#undef irv20_close_export
#undef irv20_consume_exported
#undef irv20_export_frame
#undef irv20_get_caps
#undef irv20_cleanup
#undef irv20_init

namespace {

struct ExportKey20 {
    void * handle = nullptr;
    uint32_t slot = 0;
    uint64_t sequence = 0;

    bool operator<(const ExportKey20 & other) const
    {
        if (handle != other.handle) return handle < other.handle;
        if (slot != other.slot) return slot < other.slot;
        return sequence < other.sequence;
    }
};

struct OwnershipExport20 {
    uint64_t handoffValue = 0;
    bool releasedToExternal = false;
    bool consumed = false;
};

struct OwnershipState20 {
    P18Backend * backend = nullptr;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer releaseCmd = VK_NULL_HANDLE;
    VkCommandBuffer acquireCmd = VK_NULL_HANDLE;
    VkFence releaseFence = VK_NULL_HANDLE;
    VkFence acquireFence = VK_NULL_HANDLE;
    VkSemaphore exportTimeline = VK_NULL_HANDLE;
    uint64_t nextHandoff = 0;

    explicit OwnershipState20(P18Backend * b) : backend(b)
    {
        if (!backend || !backend->device) throw std::runtime_error("P20 ownership producer unavailable");
        try {
            VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
            pi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
            pi.queueFamilyIndex = backend->queueFamily;
            check(vkCreateCommandPool(backend->device, &pi, nullptr, &pool),
                  "vkCreateCommandPool(P20 ownership)");
            std::array<VkCommandBuffer, 2> cmds{};
            VkCommandBufferAllocateInfo ca{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
            ca.commandPool = pool;
            ca.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            ca.commandBufferCount = uint32_t(cmds.size());
            check(vkAllocateCommandBuffers(backend->device, &ca, cmds.data()),
                  "vkAllocateCommandBuffers(P20 ownership)");
            releaseCmd = cmds[0];
            acquireCmd = cmds[1];
            VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
            check(vkCreateFence(backend->device, &fi, nullptr, &releaseFence),
                  "vkCreateFence(P20 external release)");
            check(vkCreateFence(backend->device, &fi, nullptr, &acquireFence),
                  "vkCreateFence(P20 producer reacquire)");

            VkSemaphoreTypeCreateInfo type{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
            type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
            type.initialValue = 0;
            VkExportSemaphoreCreateInfo exportInfo{
                VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO};
            exportInfo.handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
            exportInfo.pNext = &type;
            VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
            si.pNext = &exportInfo;
            check(vkCreateSemaphore(backend->device, &si, nullptr, &exportTimeline),
                  "vkCreateSemaphore(P20 export-ready timeline)");
        } catch (...) {
            cleanup();
            throw;
        }
    }

    ~OwnershipState20() { cleanup(); }

    void cleanup()
    {
        if (!backend || !backend->device) return;
        vkDeviceWaitIdle(backend->device);
        if (exportTimeline) vkDestroySemaphore(backend->device, exportTimeline, nullptr);
        if (releaseFence) vkDestroyFence(backend->device, releaseFence, nullptr);
        if (acquireFence) vkDestroyFence(backend->device, acquireFence, nullptr);
        if (pool) vkDestroyCommandPool(backend->device, pool, nullptr);
        exportTimeline = VK_NULL_HANDLE;
        releaseFence = VK_NULL_HANDLE;
        acquireFence = VK_NULL_HANDLE;
        releaseCmd = VK_NULL_HANDLE;
        acquireCmd = VK_NULL_HANDLE;
        pool = VK_NULL_HANDLE;
    }

    std::array<VkBufferMemoryBarrier, 2> barriers(
        const P19Slot & slot, uint32_t srcFamily, uint32_t dstFamily,
        VkAccessFlags srcAccess, VkAccessFlags dstAccess) const
    {
        std::array<VkBufferMemoryBarrier, 2> out{};
        out[0].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        out[0].srcAccessMask = srcAccess;
        out[0].dstAccessMask = dstAccess;
        out[0].srcQueueFamilyIndex = srcFamily;
        out[0].dstQueueFamilyIndex = dstFamily;
        out[0].buffer = slot.points.buffer;
        out[0].offset = 0;
        out[0].size = slot.points.size;
        out[1] = out[0];
        out[1].buffer = slot.meta.buffer;
        out[1].size = slot.meta.size;
        return out;
    }

    uint64_t releaseToExternal(P19State & p19, P19Slot & slot)
    {
        check(vkResetCommandBuffer(releaseCmd, 0), "vkResetCommandBuffer(P20 external release)");
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        check(vkBeginCommandBuffer(releaseCmd, &begin), "vkBeginCommandBuffer(P20 external release)");
        auto release = barriers(
            slot, backend->queueFamily, VK_QUEUE_FAMILY_EXTERNAL,
            VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, 0);
        vkCmdPipelineBarrier(
            releaseCmd,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
            0, 0, nullptr, uint32_t(release.size()), release.data(), 0, nullptr);
        check(vkEndCommandBuffer(releaseCmd), "vkEndCommandBuffer(P20 external release)");

        const uint64_t sourceValue = slot.sequence;
        const uint64_t handoffValue = ++nextHandoff;
        uint64_t waitValues[] = {sourceValue};
        uint64_t signalValues[] = {handoffValue};
        VkTimelineSemaphoreSubmitInfo ti{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
        ti.waitSemaphoreValueCount = 1;
        ti.pWaitSemaphoreValues = waitValues;
        ti.signalSemaphoreValueCount = 1;
        ti.pSignalSemaphoreValues = signalValues;
        VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        VkSemaphore waitSemaphore = p19.timeline;
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.pNext = &ti;
        submit.waitSemaphoreCount = 1;
        submit.pWaitSemaphores = &waitSemaphore;
        submit.pWaitDstStageMask = &waitStage;
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &releaseCmd;
        submit.signalSemaphoreCount = 1;
        submit.pSignalSemaphores = &exportTimeline;
        check(vkResetFences(backend->device, 1, &releaseFence),
              "vkResetFences(P20 external release)");
        check(vkQueueSubmit(backend->queue, 1, &submit, releaseFence),
              "vkQueueSubmit(P20 external release)");
        // No host wait here: the exported timeline is the hand-off token.
        return handoffValue;
    }

    void reacquireProducer(P19Slot & slot, uint64_t handoffValue, bool waitForRelease)
    {
        if (waitForRelease) {
            VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
            wi.semaphoreCount = 1;
            wi.pSemaphores = &exportTimeline;
            wi.pValues = &handoffValue;
            check(vkWaitSemaphores(backend->device, &wi, UINT64_MAX),
                  "vkWaitSemaphores(P20 cancelled export)");
        }

        check(vkResetCommandBuffer(acquireCmd, 0), "vkResetCommandBuffer(P20 producer acquire)");
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        check(vkBeginCommandBuffer(acquireCmd, &begin), "vkBeginCommandBuffer(P20 producer acquire)");
        auto acquire = barriers(
            slot, VK_QUEUE_FAMILY_EXTERNAL, backend->queueFamily,
            0, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
        vkCmdPipelineBarrier(
            acquireCmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            0, 0, nullptr, uint32_t(acquire.size()), acquire.data(), 0, nullptr);
        check(vkEndCommandBuffer(acquireCmd), "vkEndCommandBuffer(P20 producer acquire)");
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &acquireCmd;
        check(vkResetFences(backend->device, 1, &acquireFence),
              "vkResetFences(P20 producer acquire)");
        check(vkQueueSubmit(backend->queue, 1, &submit, acquireFence),
              "vkQueueSubmit(P20 producer acquire)");
        check(vkWaitForFences(backend->device, 1, &acquireFence, VK_TRUE, UINT64_MAX),
              "vkWaitForFences(P20 producer acquire)");
    }
};

std::map<void *, std::unique_ptr<OwnershipState20>> gOwnership20;
std::map<ExportKey20, OwnershipExport20> gExports20;

OwnershipState20 & ownership20(void * handle)
{
    auto it = gOwnership20.find(handle);
    if (it == gOwnership20.end()) throw std::runtime_error("P20 ownership state not initialized");
    return *it->second;
}

ExportKey20 exportKey20(void * handle, const Irv20Export & desc)
{
    return {handle, desc.slot, desc.sequence};
}

int exportSemaphoreFd20(P18Backend * backend, VkSemaphore semaphore, int * fd)
{
    auto getFd = reinterpret_cast<PFN_vkGetSemaphoreFdKHR>(
        vkGetDeviceProcAddr(backend->device, "vkGetSemaphoreFdKHR"));
    if (!getFd) throw std::runtime_error("missing vkGetSemaphoreFdKHR(P20 handoff)");
    VkSemaphoreGetFdInfoKHR si{VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR};
    si.semaphore = semaphore;
    si.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
    return int(getFd(backend->device, &si, fd));
}

P20Summary consumeOwned20(Importer20 & importer, const Irv20Export & desc)
{
    importer.points = importer.importBuffer(
        desc.point_fd, desc.point_buffer_bytes, desc.point_allocation_bytes,
        desc.point_memory_type_index);
    importer.meta = importer.importBuffer(
        desc.meta_fd, desc.meta_buffer_bytes, desc.meta_allocation_bytes,
        desc.meta_memory_type_index);
    importer.importedTimeline = importer.importTimeline(desc.semaphore_fd);

    VkDescriptorBufferInfo infos[3] = {
        {importer.points.buffer, 0, desc.point_buffer_bytes},
        {importer.meta.buffer, 0, desc.meta_buffer_bytes},
        {importer.summary.buffer, 0, importer.summary.size},
    };
    std::array<VkWriteDescriptorSet, 3> writes{};
    for (uint32_t i = 0; i < writes.size(); ++i) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = importer.descriptorSet;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &infos[i];
    }
    vkUpdateDescriptorSets(importer.device, uint32_t(writes.size()), writes.data(), 0, nullptr);

    P20Summary initial{};
    check(vkResetCommandBuffer(importer.command, 0), "vkResetCommandBuffer(P20 owned importer)");
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    check(vkBeginCommandBuffer(importer.command, &begin), "vkBeginCommandBuffer(P20 owned importer)");
    vkCmdUpdateBuffer(importer.command, importer.summary.buffer, 0, sizeof(initial), &initial);

    VkMemoryBarrier summaryBarrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    summaryBarrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    summaryBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(
        importer.command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0, 1, &summaryBarrier, 0, nullptr, 0, nullptr);

    std::array<VkBufferMemoryBarrier, 2> acquire{};
    acquire[0].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    acquire[0].srcAccessMask = 0;
    acquire[0].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    acquire[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL;
    acquire[0].dstQueueFamilyIndex = importer.queueFamily;
    acquire[0].buffer = importer.points.buffer;
    acquire[0].offset = 0;
    acquire[0].size = desc.point_buffer_bytes;
    acquire[1] = acquire[0];
    acquire[1].buffer = importer.meta.buffer;
    acquire[1].size = desc.meta_buffer_bytes;
    vkCmdPipelineBarrier(
        importer.command, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0, 0, nullptr, uint32_t(acquire.size()), acquire.data(), 0, nullptr);

    vkCmdBindPipeline(importer.command, VK_PIPELINE_BIND_POINT_COMPUTE, importer.pipeline);
    vkCmdBindDescriptorSets(importer.command, VK_PIPELINE_BIND_POINT_COMPUTE,
                            importer.pipelineLayout, 0, 1, &importer.descriptorSet, 0, nullptr);
    vkCmdDispatch(importer.command, (desc.ray_count + 255u) / 256u, 1, 1);

    std::array<VkBufferMemoryBarrier, 2> release{};
    release[0].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    release[0].srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
    release[0].dstAccessMask = 0;
    release[0].srcQueueFamilyIndex = importer.queueFamily;
    release[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL;
    release[0].buffer = importer.points.buffer;
    release[0].offset = 0;
    release[0].size = desc.point_buffer_bytes;
    release[1] = release[0];
    release[1].buffer = importer.meta.buffer;
    release[1].size = desc.meta_buffer_bytes;
    vkCmdPipelineBarrier(
        importer.command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
        0, 0, nullptr, uint32_t(release.size()), release.data(), 0, nullptr);

    VkMemoryBarrier host{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    host.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    host.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(
        importer.command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
        0, 1, &host, 0, nullptr, 0, nullptr);
    check(vkEndCommandBuffer(importer.command), "vkEndCommandBuffer(P20 owned importer)");

    VkTimelineSemaphoreSubmitInfo ti{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
    ti.waitSemaphoreValueCount = 1;
    ti.pWaitSemaphoreValues = &desc.ready_timeline_value;
    VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.pNext = &ti;
    submit.waitSemaphoreCount = 1;
    submit.pWaitSemaphores = &importer.importedTimeline;
    submit.pWaitDstStageMask = &waitStage;
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &importer.command;
    check(vkResetFences(importer.device, 1, &importer.fence),
          "vkResetFences(P20 owned importer)");
    check(vkQueueSubmit(importer.queue, 1, &submit, importer.fence),
          "vkQueueSubmit(P20 external acquire/consume/release)");
    check(vkWaitForFences(importer.device, 1, &importer.fence, VK_TRUE, UINT64_MAX),
          "vkWaitForFences(P20 owned importer)");

    if ((importer.summary.properties & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) == 0) {
        VkMappedMemoryRange range{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
        range.memory = importer.summary.memory;
        range.size = VK_WHOLE_SIZE;
        check(vkInvalidateMappedMemoryRanges(importer.device, 1, &range),
              "vkInvalidateMappedMemoryRanges(P20 owned importer)");
    }
    P20Summary result{};
    std::memcpy(&result, importer.summary.mapped, sizeof(result));
    return result;
}

void reacquireIfNeeded20(void * handle, const Irv20Export & desc, bool consumed)
{
    auto key = exportKey20(handle, desc);
    auto it = gExports20.find(key);
    if (it == gExports20.end() || !it->second.releasedToExternal) return;
    auto & p19 = p19State(handle);
    auto & slot = p19.frame(desc.slot, desc.sequence);
    ownership20(handle).reacquireProducer(slot, it->second.handoffValue, !consumed);
    it->second.releasedToExternal = false;
}

}  // namespace

extern "C" {

int irv20_init(void * handle, const char * point_spv_path)
{
    int rc = irv20_init_base(handle, point_spv_path);
    if (rc != 0) return rc;
    try {
        auto * backend = static_cast<P18Backend *>(handle);
        gOwnership20.emplace(handle, std::make_unique<OwnershipState20>(backend));
        return 0;
    } catch (const std::exception & e) {
        gLastError = e.what();
        irv20_cleanup_base(handle);
        return -1;
    }
}

int irv20_cleanup(void * handle)
{
    try {
        gLastError.clear();
        if (handle) {
            std::vector<ExportKey20> keys;
            for (const auto & item : gExports20)
                if (item.first.handle == handle) keys.push_back(item.first);
            for (const auto & key : keys) {
                auto & p19 = p19State(handle);
                auto & slot = p19.frame(key.slot, key.sequence);
                auto & record = gExports20.at(key);
                if (record.releasedToExternal)
                    ownership20(handle).reacquireProducer(
                        slot, record.handoffValue, !record.consumed);
                gExports20.erase(key);
            }
            gOwnership20.erase(handle);
        }
        return irv20_cleanup_base(handle);
    } catch (const std::exception & e) { gLastError = e.what(); return -1; }
}

int irv20_get_caps(void * handle, Irv20Caps * out)
{
    return irv20_get_caps_base(handle, out);
}

int irv20_export_frame(void * handle, uint32_t slotIndex, uint64_t sequence,
                       Irv20Export * out)
{
    try {
        gLastError.clear();
        if (!handle || !out) throw std::runtime_error("null P20 owned export argument");
        auto & p19 = p19State(handle);
        auto & slot = p19.frame(slotIndex, sequence);
        Irv20Export desc{};
        desc.point_fd = desc.meta_fd = desc.semaphore_fd = -1;
        int rc = irv20_export_frame_base(handle, slotIndex, sequence, &desc);
        if (rc != 0) return rc;

        if (desc.semaphore_fd >= 0) {
            ::close(desc.semaphore_fd);
            desc.semaphore_fd = -1;
        }
        auto & own = ownership20(handle);
        const uint64_t handoff = own.releaseToExternal(p19, slot);
        int handoffFd = -1;
        const int vkrc = exportSemaphoreFd20(
            static_cast<P18Backend *>(handle), own.exportTimeline, &handoffFd);
        if (vkrc != int(VK_SUCCESS)) {
            irv20_close_export_base(&desc);
            check(VkResult(vkrc), "vkGetSemaphoreFdKHR(P20 export-ready)");
        }
        desc.semaphore_fd = handoffFd;
        desc.ready_timeline_value = handoff;
        auto key = exportKey20(handle, desc);
        gExports20[key] = {handoff, true, false};
        *out = desc;
        return 0;
    } catch (const std::exception & e) { gLastError = e.what(); return -1; }
}

int irv20_consume_exported(void * handle, const Irv20Export * desc,
                           const char * importer_spv_path, Irv20Summary * out)
{
    try {
        gLastError.clear();
        if (!handle || !desc || !out) throw std::runtime_error("null P20 owned consume argument");
        auto key = exportKey20(handle, *desc);
        auto it = gExports20.find(key);
        if (it == gExports20.end() || !it->second.releasedToExternal)
            throw std::runtime_error("stale or non-exported P20 ownership descriptor");
        (void)p19State(handle).frame(desc->slot, desc->sequence);

        auto * backend = static_cast<P18Backend *>(handle);
        Importer20 importer(backend, importer_spv_path);
        P20Summary result = consumeOwned20(importer, *desc);
        it->second.consumed = true;
        ownership20(handle).reacquireProducer(
            p19State(handle).frame(desc->slot, desc->sequence),
            it->second.handoffValue, false);
        it->second.releasedToExternal = false;

        out->count = result.count;
        out->min_range_bits = result.minRangeBits;
        out->checksum = result.checksum;
        out->source_ray_count = result.sourceRayCount;
        return 0;
    } catch (const std::exception & e) { gLastError = e.what(); return -1; }
}

int irv20_close_export(Irv20Export * desc)
{
    // C ABI has no producer handle here, so normal ownership reacquire happens
    // in consume. Python prevents releasing the source frame while a live,
    // unconsumed export exists. A cancelled export is recovered during backend
    // cleanup; P21 will generalize cancellation into asynchronous lease expiry.
    return irv20_close_export_base(desc);
}

}  // extern "C"
