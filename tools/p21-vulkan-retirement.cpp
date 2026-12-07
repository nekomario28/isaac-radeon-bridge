#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>
#include <unistd.h>

// Reuse the proven P20 exportable-allocation and distinct-device importer
// implementation in this translation unit. P21 replaces only the public P20
// lifetime ABI: P18/P19 production translation units remain unchanged.
#define irv20_init irv20_init_p20_base21
#define irv20_cleanup irv20_cleanup_p20_base21
#define irv20_get_caps irv20_get_caps_p20_base21
#define irv20_export_frame irv20_export_frame_p20_base21
#define irv20_consume_exported irv20_consume_exported_p20_base21
#define irv20_close_export irv20_close_export_p20_base21
#include "p20-vulkan-zero-copy-interop.cpp"
#undef irv20_close_export
#undef irv20_consume_exported
#undef irv20_export_frame
#undef irv20_get_caps
#undef irv20_cleanup
#undef irv20_init

extern "C" uint64_t irv21_device_wait_idle_calls();

namespace {

constexpr uint32_t kP21DefaultMaxRetireRecords = 64;
constexpr uint64_t kP21DefaultMaxRetireBytes = 64ull * 1024ull * 1024ull;

enum class RetireKind21 : uint32_t {
    ExternalLease = 1,
    SceneResources = 2,
};

uint64_t envU64P21(const char * name, uint64_t fallback)
{
    const char * raw = std::getenv(name);
    if (!raw || !*raw) return fallback;
    char * end = nullptr;
    unsigned long long value = std::strtoull(raw, &end, 10);
    if (!end || *end) return fallback;
    return uint64_t(value);
}

uint64_t bufferBytes21(const Buffer & b) { return uint64_t(b.size); }

uint64_t asBytes21(const AS & a) { return uint64_t(a.storage.size); }

uint64_t meshBytes21(const P16Mesh & mesh)
{
    return bufferBytes21(mesh.vertices) + bufferBytes21(mesh.indices) +
           bufferBytes21(mesh.scratch) + asBytes21(mesh.blas);
}

struct LeaseKey21 {
    uint32_t slot = 0;
    uint64_t generation = 0;

    bool operator<(const LeaseKey21 & other) const
    {
        if (slot != other.slot) return slot < other.slot;
        return generation < other.generation;
    }
};

struct Lease21 {
    uint64_t sequence = 0;
    uint64_t readyValue = 0;
    uint64_t completionValue = 0;
    uint64_t retireValue = 0;
    uint64_t bytes = 0;
    bool consumed = false;
    bool cancelled = false;
    bool reacquireScheduled = false;
    bool retired = false;
};

struct SlotClock21 {
    VkSemaphore externalTimeline = VK_NULL_HANDLE;
    VkCommandBuffer releaseCmd = VK_NULL_HANDLE;
    VkCommandBuffer acquireCmd = VK_NULL_HANDLE;
    uint64_t nextExternalValue = 0;
    uint64_t nextGeneration = 0;
    bool busy = false;
};

struct RetireRecord21 {
    RetireKind21 kind = RetireKind21::ExternalLease;
    uint64_t retireValue = 0;
    uint64_t bytes = 0;
    LeaseKey21 lease{};
    AS oldTlas{};
    Buffer oldInstances{};
    Buffer oldTlasScratch{};
    std::vector<P16Mesh> oldMeshes;
};

struct RetirementStats21 {
    uint64_t exports = 0;
    uint64_t consumes = 0;
    uint64_t cancellations = 0;
    uint64_t reacquireSubmissions = 0;
    uint64_t reclaimedRecords = 0;
    uint64_t reclaimedBytes = 0;
    uint64_t peakRetireCount = 0;
    uint64_t peakRetireBytes = 0;
    uint64_t backpressureEvents = 0;
    uint64_t forcedDrainCount = 0;
    uint64_t blasReplacementRetires = 0;
    uint64_t tlasReplacementRetires = 0;
};

struct RetirementState21 {
    P18Backend * backend = nullptr;
    VkCommandPool commandPool = VK_NULL_HANDLE;
    VkSemaphore retireTimeline = VK_NULL_HANDLE;
    std::vector<SlotClock21> slots;
    std::map<LeaseKey21, Lease21> leases;
    std::deque<RetireRecord21> retireQueue;
    std::vector<P16Mesh> stagedMeshes;
    uint64_t stagedMeshBytes = 0;
    uint64_t stagedLastReader = 0;
    uint64_t nextRetireValue = 0;
    uint64_t pendingRetireBytes = 0;
    uint32_t maxRetireRecords = kP21DefaultMaxRetireRecords;
    uint64_t maxRetireBytes = kP21DefaultMaxRetireBytes;
    RetirementStats21 stats;

    explicit RetirementState21(P18Backend * b) : backend(b)
    {
        if (!backend || !backend->device)
            throw std::runtime_error("P21 producer backend unavailable");
        maxRetireRecords = uint32_t(std::max<uint64_t>(
            4, std::min<uint64_t>(envU64P21("P21_MAX_RETIRE_RECORDS",
                                           kP21DefaultMaxRetireRecords),
                                  std::numeric_limits<uint32_t>::max())));
        maxRetireBytes = std::max<uint64_t>(
            1024 * 1024, envU64P21("P21_MAX_RETIRE_BYTES", kP21DefaultMaxRetireBytes));
        try {
            VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
            pi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
            pi.queueFamilyIndex = backend->queueFamily;
            check(vkCreateCommandPool(backend->device, &pi, nullptr, &commandPool),
                  "vkCreateCommandPool(P21 retirement)");

            slots.resize(backend->slotCount);
            std::vector<VkCommandBuffer> commands(backend->slotCount * 2u);
            VkCommandBufferAllocateInfo ca{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
            ca.commandPool = commandPool;
            ca.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            ca.commandBufferCount = uint32_t(commands.size());
            check(vkAllocateCommandBuffers(backend->device, &ca, commands.data()),
                  "vkAllocateCommandBuffers(P21 retirement)");

            for (uint32_t i = 0; i < backend->slotCount; ++i) {
                slots[i].releaseCmd = commands[i * 2u];
                slots[i].acquireCmd = commands[i * 2u + 1u];

                VkSemaphoreTypeCreateInfo type{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
                type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
                type.initialValue = 0;
                VkExportSemaphoreCreateInfo exportInfo{
                    VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO};
                exportInfo.handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
                exportInfo.pNext = &type;
                VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
                si.pNext = &exportInfo;
                check(vkCreateSemaphore(backend->device, &si, nullptr,
                                        &slots[i].externalTimeline),
                      "vkCreateSemaphore(P21 per-slot external timeline)");
            }

            VkSemaphoreTypeCreateInfo retireType{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
            retireType.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
            retireType.initialValue = 0;
            VkSemaphoreCreateInfo retireInfo{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
            retireInfo.pNext = &retireType;
            check(vkCreateSemaphore(backend->device, &retireInfo, nullptr, &retireTimeline),
                  "vkCreateSemaphore(P21 retire timeline)");
        } catch (...) {
            cleanupObjects(false);
            throw;
        }
    }

    ~RetirementState21() { cleanupObjects(true); }

    uint64_t completedRetireValue() const
    {
        if (!retireTimeline) return nextRetireValue;
        uint64_t value = 0;
        check(vkGetSemaphoreCounterValue(backend->device, retireTimeline, &value),
              "vkGetSemaphoreCounterValue(P21 retire)");
        return value;
    }

    uint64_t oldestRetireLag() const
    {
        if (retireQueue.empty()) return 0;
        const uint64_t oldest = retireQueue.front().retireValue;
        return nextRetireValue >= oldest ? nextRetireValue - oldest + 1u : 0u;
    }

    uint32_t activeExternalLoans() const
    {
        uint32_t count = 0;
        for (const auto & item : leases) count += item.second.retired ? 0u : 1u;
        return count;
    }

    void destroyRecord(RetireRecord21 & record)
    {
        if (record.kind == RetireKind21::ExternalLease) {
            auto it = leases.find(record.lease);
            if (it != leases.end()) {
                it->second.retired = true;
                if (record.lease.slot < slots.size()) slots[record.lease.slot].busy = false;
            }
            return;
        }
        for (auto & mesh : record.oldMeshes) backend->destroyP16Mesh(mesh);
        record.oldMeshes.clear();
        backend->freeBuffer(record.oldTlasScratch);
        backend->freeBuffer(record.oldInstances);
        backend->destroyAs(record.oldTlas);
    }

    uint32_t collect()
    {
        const uint64_t completed = completedRetireValue();
        uint32_t count = 0;
        while (!retireQueue.empty() && retireQueue.front().retireValue <= completed) {
            RetireRecord21 record = std::move(retireQueue.front());
            retireQueue.pop_front();
            destroyRecord(record);
            pendingRetireBytes -= std::min(pendingRetireBytes, record.bytes);
            ++stats.reclaimedRecords;
            stats.reclaimedBytes += record.bytes;
            ++count;
        }
        return count;
    }

    void ensureCapacity(uint64_t extraBytes, uint32_t extraRecords = 1)
    {
        collect();
        const uint64_t records = uint64_t(retireQueue.size()) + extraRecords;
        const uint64_t bytes = pendingRetireBytes + stagedMeshBytes + extraBytes;
        if (records > maxRetireRecords || bytes > maxRetireBytes) {
            ++stats.backpressureEvents;
            throw std::runtime_error("P21 bounded retirement queue full");
        }
    }

    uint64_t reserveRetireValue()
    {
        if (nextRetireValue == std::numeric_limits<uint64_t>::max())
            throw std::runtime_error("P21 retire timeline exhausted");
        return ++nextRetireValue;
    }

    void pushRecord(RetireRecord21 record)
    {
        if (!record.retireValue) throw std::runtime_error("P21 zero retire value");
        pendingRetireBytes += record.bytes;
        retireQueue.push_back(std::move(record));
        stats.peakRetireCount = std::max<uint64_t>(stats.peakRetireCount,
                                                   retireQueue.size());
        stats.peakRetireBytes = std::max(stats.peakRetireBytes, pendingRetireBytes);
    }

    uint64_t signalRetireAfterP18(uint64_t lastReader)
    {
        const uint64_t retireValue = reserveRetireValue();
        uint64_t signalValues[] = {retireValue};
        VkTimelineSemaphoreSubmitInfo ti{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
        ti.signalSemaphoreValueCount = 1;
        ti.pSignalSemaphoreValues = signalValues;
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.pNext = &ti;
        VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        VkSemaphore waitSemaphore = backend->timeline;
        if (lastReader) {
            ti.waitSemaphoreValueCount = 1;
            ti.pWaitSemaphoreValues = &lastReader;
            submit.waitSemaphoreCount = 1;
            submit.pWaitSemaphores = &waitSemaphore;
            submit.pWaitDstStageMask = &waitStage;
        }
        submit.signalSemaphoreCount = 1;
        submit.pSignalSemaphores = &retireTimeline;
        check(vkQueueSubmit(backend->queue, 1, &submit, VK_NULL_HANDLE),
              "vkQueueSubmit(P21 AS retire signal)");
        return retireValue;
    }

    std::array<VkBufferMemoryBarrier, 2> externalBarriers(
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

    std::pair<uint64_t, uint64_t> releaseToExternal(
        P19State & p19, P19Slot & frame, uint32_t slotIndex)
    {
        if (slotIndex >= slots.size()) throw std::runtime_error("P21 slot out of range");
        auto & slot = slots[slotIndex];
        collect();
        if (slot.busy) throw std::runtime_error("P21 external slot still owned");
        if (slot.nextExternalValue > std::numeric_limits<uint64_t>::max() - 2u)
            throw std::runtime_error("P21 per-slot external timeline exhausted");
        const uint64_t readyValue = slot.nextExternalValue + 1u;
        const uint64_t completionValue = readyValue + 1u;
        slot.nextExternalValue = completionValue;

        check(vkResetCommandBuffer(slot.releaseCmd, 0),
              "vkResetCommandBuffer(P21 external release)");
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        check(vkBeginCommandBuffer(slot.releaseCmd, &begin),
              "vkBeginCommandBuffer(P21 external release)");
        auto barriers = externalBarriers(
            frame, backend->queueFamily, VK_QUEUE_FAMILY_EXTERNAL,
            VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, 0);
        vkCmdPipelineBarrier(
            slot.releaseCmd,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
            0, 0, nullptr, uint32_t(barriers.size()), barriers.data(), 0, nullptr);
        check(vkEndCommandBuffer(slot.releaseCmd),
              "vkEndCommandBuffer(P21 external release)");

        uint64_t waitValues[] = {frame.sequence};
        uint64_t signalValues[] = {readyValue};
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
        submit.pCommandBuffers = &slot.releaseCmd;
        submit.signalSemaphoreCount = 1;
        submit.pSignalSemaphores = &slot.externalTimeline;
        check(vkQueueSubmit(backend->queue, 1, &submit, VK_NULL_HANDLE),
              "vkQueueSubmit(P21 external release)");
        slot.busy = true;
        return {readyValue, completionValue};
    }

    uint64_t scheduleProducerReacquire(const LeaseKey21 & key, uint64_t waitValue)
    {
        auto leaseIt = leases.find(key);
        if (leaseIt == leases.end()) throw std::runtime_error("stale P21 lease generation");
        Lease21 & lease = leaseIt->second;
        if (lease.retired) throw std::runtime_error("P21 lease already retired");
        if (lease.reacquireScheduled) return lease.retireValue;
        if (key.slot >= slots.size()) throw std::runtime_error("P21 reacquire slot out of range");
        auto & clock = slots[key.slot];
        auto & frame = p19State(backend).frame(key.slot, lease.sequence);

        ensureCapacity(lease.bytes);
        check(vkResetCommandBuffer(clock.acquireCmd, 0),
              "vkResetCommandBuffer(P21 producer acquire)");
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        check(vkBeginCommandBuffer(clock.acquireCmd, &begin),
              "vkBeginCommandBuffer(P21 producer acquire)");
        auto barriers = externalBarriers(
            frame, VK_QUEUE_FAMILY_EXTERNAL, backend->queueFamily,
            0, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
               VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
        vkCmdPipelineBarrier(
            clock.acquireCmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
            VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
            0, 0, nullptr, uint32_t(barriers.size()), barriers.data(), 0, nullptr);
        check(vkEndCommandBuffer(clock.acquireCmd),
              "vkEndCommandBuffer(P21 producer acquire)");

        const uint64_t retireValue = reserveRetireValue();
        uint64_t waitValues[] = {waitValue};
        uint64_t signalValues[] = {retireValue};
        VkTimelineSemaphoreSubmitInfo ti{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
        ti.waitSemaphoreValueCount = 1;
        ti.pWaitSemaphoreValues = waitValues;
        ti.signalSemaphoreValueCount = 1;
        ti.pSignalSemaphoreValues = signalValues;
        VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.pNext = &ti;
        submit.waitSemaphoreCount = 1;
        submit.pWaitSemaphores = &clock.externalTimeline;
        submit.pWaitDstStageMask = &waitStage;
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &clock.acquireCmd;
        submit.signalSemaphoreCount = 1;
        submit.pSignalSemaphores = &retireTimeline;
        check(vkQueueSubmit(backend->queue, 1, &submit, VK_NULL_HANDLE),
              "vkQueueSubmit(P21 producer reacquire)");

        lease.reacquireScheduled = true;
        lease.retireValue = retireValue;
        ++stats.reacquireSubmissions;
        RetireRecord21 record;
        record.kind = RetireKind21::ExternalLease;
        record.retireValue = retireValue;
        record.bytes = lease.bytes;
        record.lease = key;
        pushRecord(std::move(record));
        return retireValue;
    }

    void stageOldMesh(P16Mesh mesh, uint64_t lastReader)
    {
        const uint64_t bytes = meshBytes21(mesh);
        collect();
        if (uint64_t(retireQueue.size()) + 1u > maxRetireRecords ||
            pendingRetireBytes + stagedMeshBytes + bytes > maxRetireBytes) {
            ++stats.backpressureEvents;
            throw std::runtime_error("P21 staged BLAS retirement exceeds bound");
        }
        stagedMeshBytes += bytes;
        stagedLastReader = std::max(stagedLastReader, lastReader);
        stagedMeshes.push_back(std::move(mesh));
        ++stats.blasReplacementRetires;
    }

    void retirePublishedScene(AS oldTlas, Buffer oldInstances, Buffer oldScratch,
                              uint64_t lastReader)
    {
        const uint64_t sceneBytes = asBytes21(oldTlas) + bufferBytes21(oldInstances) +
                                    bufferBytes21(oldScratch);
        const bool hasScene = oldTlas.handle || oldTlas.storage.buffer ||
                              oldInstances.buffer || oldScratch.buffer;
        if (!hasScene && stagedMeshes.empty()) return;
        ensureCapacity(sceneBytes, 1);
        RetireRecord21 record;
        record.kind = RetireKind21::SceneResources;
        record.bytes = sceneBytes + stagedMeshBytes;
        record.oldTlas = oldTlas;
        record.oldInstances = oldInstances;
        record.oldTlasScratch = oldScratch;
        record.oldMeshes = std::move(stagedMeshes);
        stagedMeshes.clear();
        stagedMeshBytes = 0;
        const uint64_t reader = std::max(lastReader, stagedLastReader);
        stagedLastReader = 0;
        record.retireValue = signalRetireAfterP18(reader);
        pushRecord(std::move(record));
        if (hasScene) ++stats.tlasReplacementRetires;
    }

    void cleanupObjects(bool wait)
    {
        if (!backend || !backend->device) return;
        if (wait) {
            // Defensive final teardown only. The P21 Gate snapshots the counter
            // before close and requires zero steady-state vkDeviceWaitIdle calls.
            ++stats.forcedDrainCount;
            (void)vkDeviceWaitIdle(backend->device);
        }
        for (auto & record : retireQueue) destroyRecord(record);
        retireQueue.clear();
        pendingRetireBytes = 0;
        for (auto & mesh : stagedMeshes) backend->destroyP16Mesh(mesh);
        stagedMeshes.clear();
        stagedMeshBytes = 0;
        for (auto & slot : slots) {
            if (slot.externalTimeline)
                vkDestroySemaphore(backend->device, slot.externalTimeline, nullptr);
            slot.externalTimeline = VK_NULL_HANDLE;
        }
        slots.clear();
        if (retireTimeline) vkDestroySemaphore(backend->device, retireTimeline, nullptr);
        retireTimeline = VK_NULL_HANDLE;
        if (commandPool) vkDestroyCommandPool(backend->device, commandPool, nullptr);
        commandPool = VK_NULL_HANDLE;
    }
};

std::map<void *, std::unique_ptr<RetirementState21>> gRetirement21;

RetirementState21 & retirement21(void * handle)
{
    auto it = gRetirement21.find(handle);
    if (it == gRetirement21.end()) throw std::runtime_error("P21 retirement state not initialized");
    return *it->second;
}

int exportSemaphoreFd21(P18Backend * backend, VkSemaphore semaphore, int * fd)
{
    auto getFd = reinterpret_cast<PFN_vkGetSemaphoreFdKHR>(
        vkGetDeviceProcAddr(backend->device, "vkGetSemaphoreFdKHR"));
    if (!getFd) throw std::runtime_error("missing vkGetSemaphoreFdKHR(P21)");
    VkSemaphoreGetFdInfoKHR info{VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR};
    info.semaphore = semaphore;
    info.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
    return int(getFd(backend->device, &info, fd));
}

void cleanupCompletedImporter21(Importer20 & importer)
{
    // consume waits its own fence, so every object below is no longer in use.
    // P20's generic importer destructor calls vkDeviceWaitIdle; P21 deliberately
    // performs the exact destruction here and nulls the device to make the
    // destructor a no-op.
    if (!importer.device) return;
    if (importer.summary.mapped)
        ::vkUnmapMemory(importer.device, importer.summary.memory);
    if (importer.summary.buffer)
        ::vkDestroyBuffer(importer.device, importer.summary.buffer, nullptr);
    if (importer.summary.memory)
        ::vkFreeMemory(importer.device, importer.summary.memory, nullptr);
    importer.summary = {};
    importer.cleanupImportBuffer(importer.meta);
    importer.cleanupImportBuffer(importer.points);
    if (importer.importedTimeline)
        ::vkDestroySemaphore(importer.device, importer.importedTimeline, nullptr);
    if (importer.pipeline) ::vkDestroyPipeline(importer.device, importer.pipeline, nullptr);
    if (importer.shader) ::vkDestroyShaderModule(importer.device, importer.shader, nullptr);
    if (importer.pipelineLayout)
        ::vkDestroyPipelineLayout(importer.device, importer.pipelineLayout, nullptr);
    if (importer.descriptorPool)
        ::vkDestroyDescriptorPool(importer.device, importer.descriptorPool, nullptr);
    if (importer.descriptorLayout)
        ::vkDestroyDescriptorSetLayout(importer.device, importer.descriptorLayout, nullptr);
    if (importer.fence) ::vkDestroyFence(importer.device, importer.fence, nullptr);
    if (importer.commandPool) ::vkDestroyCommandPool(importer.device, importer.commandPool, nullptr);
    ::vkDestroyDevice(importer.device, nullptr);
    importer.device = VK_NULL_HANDLE;
    importer.queue = VK_NULL_HANDLE;
    importer.commandPool = VK_NULL_HANDLE;
    importer.command = VK_NULL_HANDLE;
    importer.fence = VK_NULL_HANDLE;
    importer.descriptorLayout = VK_NULL_HANDLE;
    importer.descriptorPool = VK_NULL_HANDLE;
    importer.descriptorSet = VK_NULL_HANDLE;
    importer.pipelineLayout = VK_NULL_HANDLE;
    importer.shader = VK_NULL_HANDLE;
    importer.pipeline = VK_NULL_HANDLE;
    importer.importedTimeline = VK_NULL_HANDLE;
}

P20Summary consumeExternal21(Importer20 & importer, const Irv20Export & desc,
                             uint64_t completionValue)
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
    ::vkUpdateDescriptorSets(importer.device, uint32_t(writes.size()), writes.data(), 0, nullptr);

    P20Summary initial{};
    check(::vkResetCommandBuffer(importer.command, 0),
          "vkResetCommandBuffer(P21 importer)");
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    check(::vkBeginCommandBuffer(importer.command, &begin),
          "vkBeginCommandBuffer(P21 importer)");
    ::vkCmdUpdateBuffer(importer.command, importer.summary.buffer, 0, sizeof(initial), &initial);
    VkMemoryBarrier transfer{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    transfer.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    transfer.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    ::vkCmdPipelineBarrier(importer.command, VK_PIPELINE_STAGE_TRANSFER_BIT,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           0, 1, &transfer, 0, nullptr, 0, nullptr);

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
    ::vkCmdPipelineBarrier(importer.command, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           0, 0, nullptr, uint32_t(acquire.size()), acquire.data(), 0, nullptr);

    ::vkCmdBindPipeline(importer.command, VK_PIPELINE_BIND_POINT_COMPUTE, importer.pipeline);
    ::vkCmdBindDescriptorSets(importer.command, VK_PIPELINE_BIND_POINT_COMPUTE,
                              importer.pipelineLayout, 0, 1,
                              &importer.descriptorSet, 0, nullptr);
    ::vkCmdDispatch(importer.command, (desc.ray_count + 255u) / 256u, 1, 1);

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
    ::vkCmdPipelineBarrier(importer.command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                           0, 0, nullptr, uint32_t(release.size()), release.data(), 0, nullptr);

    VkMemoryBarrier host{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    host.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    host.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    ::vkCmdPipelineBarrier(importer.command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           VK_PIPELINE_STAGE_HOST_BIT,
                           0, 1, &host, 0, nullptr, 0, nullptr);
    check(::vkEndCommandBuffer(importer.command), "vkEndCommandBuffer(P21 importer)");

    uint64_t waitValues[] = {desc.ready_timeline_value};
    uint64_t signalValues[] = {completionValue};
    VkTimelineSemaphoreSubmitInfo ti{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
    ti.waitSemaphoreValueCount = 1;
    ti.pWaitSemaphoreValues = waitValues;
    ti.signalSemaphoreValueCount = 1;
    ti.pSignalSemaphoreValues = signalValues;
    VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.pNext = &ti;
    submit.waitSemaphoreCount = 1;
    submit.pWaitSemaphores = &importer.importedTimeline;
    submit.pWaitDstStageMask = &waitStage;
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &importer.command;
    submit.signalSemaphoreCount = 1;
    submit.pSignalSemaphores = &importer.importedTimeline;
    check(::vkResetFences(importer.device, 1, &importer.fence),
          "vkResetFences(P21 importer)");
    check(::vkQueueSubmit(importer.queue, 1, &submit, importer.fence),
          "vkQueueSubmit(P21 external acquire/consume/release)");
    check(::vkWaitForFences(importer.device, 1, &importer.fence, VK_TRUE, UINT64_MAX),
          "vkWaitForFences(P21 importer evidence)");

    if ((importer.summary.properties & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) == 0) {
        VkMappedMemoryRange range{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
        range.memory = importer.summary.memory;
        range.size = VK_WHOLE_SIZE;
        check(::vkInvalidateMappedMemoryRanges(importer.device, 1, &range),
              "vkInvalidateMappedMemoryRanges(P21 importer)");
    }
    P20Summary result{};
    std::memcpy(&result, importer.summary.mapped, sizeof(result));
    return result;
}

P16Mesh buildReplacementMesh21(P17Backend & backend, uint32_t id,
                               const float * verts, uint32_t vertexCount,
                               const uint32_t * inds, uint32_t indexCount,
                               const std::array<float, 12> & transform)
{
    P16Mesh mesh;
    mesh.id = id;
    mesh.transform = transform;
    try {
        const auto usage = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
                           VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        mesh.vertexCount = vertexCount;
        mesh.indexCount = indexCount;
        mesh.topology.assign(inds, inds + indexCount);
        mesh.vertices = backend.makeBuffer(
            VkDeviceSize(vertexCount) * 3 * sizeof(float), usage,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
            true, true);
        mesh.indices = backend.makeBuffer(
            VkDeviceSize(indexCount) * sizeof(uint32_t), usage,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
            true, true);
        std::memcpy(mesh.vertices.mapped, verts, mesh.vertices.size);
        std::memcpy(mesh.indices.mapped, inds, mesh.indices.size);
        backend.flush(mesh.vertices);
        backend.flush(mesh.indices);

        auto geom = backend.triangleGeometry(mesh);
        uint32_t primitiveCount = indexCount / 3;
        VkAccelerationStructureBuildGeometryInfoKHR build{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
        build.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
        build.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR |
                      VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
        build.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
        build.geometryCount = 1;
        build.pGeometries = &geom;
        VkAccelerationStructureBuildSizesInfoKHR sizes{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
        backend.getASSizes(backend.device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                           &build, &primitiveCount, &sizes);
        mesh.blas.storage = backend.makeBuffer(
            sizes.accelerationStructureSize,
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
                VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            false, true);
        VkAccelerationStructureCreateInfoKHR create{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
        create.buffer = mesh.blas.storage.buffer;
        create.size = sizes.accelerationStructureSize;
        create.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
        check(backend.createAS(backend.device, &create, nullptr, &mesh.blas.handle),
              "create P21 replacement BLAS");
        const VkDeviceSize scratchBytes = std::max(sizes.buildScratchSize,
                                                   sizes.updateScratchSize);
        mesh.scratch = backend.makeBuffer(
            std::max<VkDeviceSize>(scratchBytes, 256),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            false, true);
        build.dstAccelerationStructure = mesh.blas.handle;
        build.scratchData.deviceAddress = backend.address(mesh.scratch.buffer);
        VkAccelerationStructureBuildRangeInfoKHR range{};
        range.primitiveCount = primitiveCount;
        const VkAccelerationStructureBuildRangeInfoKHR * ranges[] = {&range};
        backend.begin();
        backend.hostToAsBarrier();
        backend.cmdBuildAS(backend.cmd, 1, &build, ranges);
        backend.submit();
        VkAccelerationStructureDeviceAddressInfoKHR addr{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
        addr.accelerationStructure = mesh.blas.handle;
        mesh.blas.address = backend.getASAddress(backend.device, &addr);
        if (!mesh.blas.address) throw std::runtime_error("zero P21 replacement BLAS address");
        mesh.blasReady = true;
        return mesh;
    } catch (...) {
        backend.destroyP16Mesh(mesh);
        throw;
    }
}

uint32_t commitScene21(P18Backend & backend, RetirementState21 & retirement)
{
    if (backend.p17Instances.empty()) {
        AS oldTlas = backend.tlas;
        Buffer oldInstances = backend.instances;
        Buffer oldScratch = backend.tlasScratch;
        backend.tlas = {};
        backend.instances = {};
        backend.tlasScratch = {};
        backend.sceneReady = false;
        backend.p16TlasCount = 0;
        backend.p16TlasDirty = false;
        backend.p16TlasNeedsRebuild = true;
        backend.p16stats.lastCommitMode = 0;
        retirement.retirePublishedScene(oldTlas, oldInstances, oldScratch,
                                        backend.nextSequence);
        return 0;
    }
    if (!backend.p16TlasDirty && backend.sceneReady) {
        backend.p16stats.lastCommitMode = 0;
        return 0;
    }

    auto hostInstances = backend.makeInstances17();
    const uint32_t instanceCount = uint32_t(hostInstances.size());
    const bool canUpdate = backend.tlas.handle && !backend.p16TlasNeedsRebuild &&
                           backend.p16TlasCount == instanceCount &&
                           backend.instances.size >= hostInstances.size() *
                                                        sizeof(VkAccelerationStructureInstanceKHR) &&
                           retirement.stagedMeshes.empty();
    if (canUpdate) {
        // Existing P17 UPDATE is safe without a host-side P18 drain because the
        // AS update is submitted to the same producer queue after prior readers.
        return backend.commit17();
    }

    const uint64_t lastReader = backend.nextSequence;
    const uint64_t oldSceneBytes = asBytes21(backend.tlas) +
                                   bufferBytes21(backend.instances) +
                                   bufferBytes21(backend.tlasScratch);
    retirement.ensureCapacity(oldSceneBytes, 1);

    Buffer newInstances;
    AS newTlas;
    Buffer newScratch;
    try {
        const auto usage = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
                           VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        newInstances = backend.makeBuffer(
            hostInstances.size() * sizeof(VkAccelerationStructureInstanceKHR), usage,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
            true, true);
        std::memcpy(newInstances.mapped, hostInstances.data(),
                    hostInstances.size() * sizeof(VkAccelerationStructureInstanceKHR));
        backend.flush(newInstances);

        VkAccelerationStructureGeometryInstancesDataKHR instanceData{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR};
        instanceData.data.deviceAddress = backend.address(newInstances.buffer);
        VkAccelerationStructureGeometryKHR geom{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
        geom.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
        geom.geometry.instances = instanceData;
        VkAccelerationStructureBuildGeometryInfoKHR build{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
        build.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
        build.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR |
                      VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
        build.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
        build.geometryCount = 1;
        build.pGeometries = &geom;
        VkAccelerationStructureBuildSizesInfoKHR sizes{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
        backend.getASSizes(backend.device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                           &build, &instanceCount, &sizes);
        newTlas.storage = backend.makeBuffer(
            sizes.accelerationStructureSize,
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
                VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            false, true);
        VkAccelerationStructureCreateInfoKHR create{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
        create.buffer = newTlas.storage.buffer;
        create.size = sizes.accelerationStructureSize;
        create.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
        check(backend.createAS(backend.device, &create, nullptr, &newTlas.handle),
              "create P21 replacement TLAS");
        const VkDeviceSize scratchBytes = std::max(sizes.buildScratchSize,
                                                   sizes.updateScratchSize);
        newScratch = backend.makeBuffer(
            std::max<VkDeviceSize>(scratchBytes, 256),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            false, true);
        build.dstAccelerationStructure = newTlas.handle;
        build.scratchData.deviceAddress = backend.address(newScratch.buffer);
        VkAccelerationStructureBuildRangeInfoKHR range{};
        range.primitiveCount = instanceCount;
        const VkAccelerationStructureBuildRangeInfoKHR * ranges[] = {&range};
        backend.begin();
        backend.hostToAsBarrier();
        backend.cmdBuildAS(backend.cmd, 1, &build, ranges);
        backend.submit();
        VkAccelerationStructureDeviceAddressInfoKHR addr{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
        addr.accelerationStructure = newTlas.handle;
        newTlas.address = backend.getASAddress(backend.device, &addr);
        if (!newTlas.address) throw std::runtime_error("zero P21 replacement TLAS address");
    } catch (...) {
        backend.freeBuffer(newScratch);
        backend.destroyAs(newTlas);
        backend.freeBuffer(newInstances);
        throw;
    }

    AS oldTlas = backend.tlas;
    Buffer oldInstances = backend.instances;
    Buffer oldScratch = backend.tlasScratch;
    backend.tlas = newTlas;
    backend.instances = newInstances;
    backend.tlasScratch = newScratch;
    backend.p16TlasCount = instanceCount;
    backend.sceneReady = true;
    backend.p16TlasDirty = false;
    backend.p16TlasNeedsRebuild = false;
    ++backend.p16stats.tlasBuilds;
    backend.p16stats.lastCommitMode = 1;
    backend.updateDescriptors();
    retirement.retirePublishedScene(oldTlas, oldInstances, oldScratch, lastReader);
    return 1;
}

Irv20Export baseExport21(const int32_t pointFd, const int32_t metaFd,
                         const int32_t semaphoreFd, uint32_t slot, uint64_t sequence,
                         uint64_t readyValue, uint64_t pointBufferBytes,
                         uint64_t pointAllocationBytes, uint32_t pointMemoryType,
                         uint32_t pointStride, uint64_t metaBufferBytes,
                         uint64_t metaAllocationBytes, uint32_t metaMemoryType,
                         uint32_t rayCount)
{
    Irv20Export out{};
    out.point_fd = pointFd;
    out.meta_fd = metaFd;
    out.semaphore_fd = semaphoreFd;
    out.slot = slot;
    out.sequence = sequence;
    out.ready_timeline_value = readyValue;
    out.point_buffer_bytes = pointBufferBytes;
    out.point_allocation_bytes = pointAllocationBytes;
    out.point_memory_type_index = pointMemoryType;
    out.point_stride = pointStride;
    out.meta_buffer_bytes = metaBufferBytes;
    out.meta_allocation_bytes = metaAllocationBytes;
    out.meta_memory_type_index = metaMemoryType;
    out.ray_count = rayCount;
    return out;
}

} // namespace

extern "C" {

struct Irv21Export {
    int32_t point_fd;
    int32_t meta_fd;
    int32_t semaphore_fd;
    uint32_t slot;
    uint64_t sequence;
    uint64_t ready_timeline_value;
    uint64_t point_buffer_bytes;
    uint64_t point_allocation_bytes;
    uint32_t point_memory_type_index;
    uint32_t point_stride;
    uint64_t meta_buffer_bytes;
    uint64_t meta_allocation_bytes;
    uint32_t meta_memory_type_index;
    uint32_t ray_count;
    uint64_t generation;
    uint64_t completion_timeline_value;
};

struct Irv21Summary {
    uint32_t count;
    uint32_t min_range_bits;
    uint32_t checksum;
    uint32_t source_ray_count;
    uint64_t retire_value;
};

struct Irv21Stats {
    uint32_t slot_count;
    uint32_t active_external_loans;
    uint32_t pending_retire_count;
    uint32_t max_retire_records;
    uint64_t pending_retire_bytes;
    uint64_t max_retire_bytes;
    uint64_t peak_retire_count;
    uint64_t peak_retire_bytes;
    uint64_t next_retire_value;
    uint64_t completed_retire_value;
    uint64_t oldest_retire_lag;
    uint64_t exports;
    uint64_t consumes;
    uint64_t cancellations;
    uint64_t reacquire_submissions;
    uint64_t reclaimed_records;
    uint64_t reclaimed_bytes;
    uint64_t backpressure_events;
    uint64_t forced_drain_count;
    uint64_t blas_replacement_retires;
    uint64_t tlas_replacement_retires;
    uint64_t device_wait_idle_calls;
};

int irv21_init(void * handle, const char * point_spv_path)
{
    try {
        gLastError.clear();
        const int rc = irv20_init_p20_base21(handle, point_spv_path);
        if (rc != 0) return rc;
        try {
            auto * backend = static_cast<P18Backend *>(handle);
            gRetirement21.emplace(handle, std::make_unique<RetirementState21>(backend));
        } catch (...) {
            irv20_cleanup_p20_base21(handle);
            throw;
        }
        return 0;
    } catch (const std::exception & e) { gLastError = e.what(); return -1; }
}

int irv21_cleanup(void * handle)
{
    try {
        gLastError.clear();
        if (handle) gRetirement21.erase(handle);
        return irv20_cleanup_p20_base21(handle);
    } catch (const std::exception & e) { gLastError = e.what(); return -1; }
}

int irv21_get_caps(void * handle, Irv20Caps * out)
{
    return irv20_get_caps_p20_base21(handle, out);
}

int irv21_export_frame(void * handle, uint32_t slotIndex, uint64_t sequence,
                       Irv21Export * out)
{
    try {
        gLastError.clear();
        if (!handle || !out) throw std::runtime_error("null P21 export argument");
        auto & state = retirement21(handle);
        auto & p19 = p19State(handle);
        auto & frame = p19.frame(slotIndex, sequence);
        if (slotIndex >= state.slots.size()) throw std::runtime_error("P21 export slot out of range");
        state.collect();
        if (state.slots[slotIndex].busy)
            throw std::runtime_error("P21 slot already has an external generation");

        Irv20Export base{};
        base.point_fd = base.meta_fd = base.semaphore_fd = -1;
        const int rc = irv20_export_frame_p20_base21(handle, slotIndex, sequence, &base);
        if (rc != 0) return rc;
        try {
            if (base.semaphore_fd >= 0) {
                ::close(base.semaphore_fd);
                base.semaphore_fd = -1;
            }
            const auto values = state.releaseToExternal(p19, frame, slotIndex);
            int externalFd = -1;
            const int vkrc = exportSemaphoreFd21(
                static_cast<P18Backend *>(handle), state.slots[slotIndex].externalTimeline,
                &externalFd);
            if (vkrc != int(VK_SUCCESS)) check(VkResult(vkrc), "vkGetSemaphoreFdKHR(P21 slot)");
            base.semaphore_fd = externalFd;
            base.ready_timeline_value = values.first;

            auto & clock = state.slots[slotIndex];
            const uint64_t generation = ++clock.nextGeneration;
            LeaseKey21 key{slotIndex, generation};
            Lease21 lease;
            lease.sequence = sequence;
            lease.readyValue = values.first;
            lease.completionValue = values.second;
            lease.bytes = base.point_allocation_bytes + base.meta_allocation_bytes;
            state.leases.emplace(key, lease);
            ++state.stats.exports;

            *out = {
                base.point_fd, base.meta_fd, base.semaphore_fd, base.slot, base.sequence,
                base.ready_timeline_value, base.point_buffer_bytes, base.point_allocation_bytes,
                base.point_memory_type_index, base.point_stride,
                base.meta_buffer_bytes, base.meta_allocation_bytes,
                base.meta_memory_type_index, base.ray_count,
                generation, values.second,
            };
            return 0;
        } catch (...) {
            irv20_close_export_p20_base21(&base);
            state.slots[slotIndex].busy = false;
            throw;
        }
    } catch (const std::exception & e) { gLastError = e.what(); return -1; }
}

int irv21_consume_exported(void * handle, const Irv21Export * desc,
                           const char * importer_spv_path, Irv21Summary * out)
{
    try {
        gLastError.clear();
        if (!handle || !desc || !out)
            throw std::runtime_error("null P21 consume argument");
        if (desc->point_fd < 0 || desc->meta_fd < 0 || desc->semaphore_fd < 0)
            throw std::runtime_error("P21 descriptor contains closed FD");
        LeaseKey21 key{desc->slot, desc->generation};
        auto & state = retirement21(handle);
        auto it = state.leases.find(key);
        if (it == state.leases.end() || it->second.sequence != desc->sequence)
            throw std::runtime_error("stale P21 external generation");
        if (it->second.consumed || it->second.cancelled || it->second.reacquireScheduled)
            throw std::runtime_error("P21 external generation already completed or cancelled");
        (void)p19State(handle).frame(desc->slot, desc->sequence);

        Irv20Export base = baseExport21(
            desc->point_fd, desc->meta_fd, desc->semaphore_fd,
            desc->slot, desc->sequence, desc->ready_timeline_value,
            desc->point_buffer_bytes, desc->point_allocation_bytes,
            desc->point_memory_type_index, desc->point_stride,
            desc->meta_buffer_bytes, desc->meta_allocation_bytes,
            desc->meta_memory_type_index, desc->ray_count);
        Importer20 importer(static_cast<P18Backend *>(handle), importer_spv_path);
        P20Summary result{};
        try {
            result = consumeExternal21(importer, base, desc->completion_timeline_value);
            cleanupCompletedImporter21(importer);
        } catch (...) {
            // If the imported command did not complete, the regular P20
            // destructor performs the conservative final-device drain.
            throw;
        }
        it->second.consumed = true;
        ++state.stats.consumes;
        const uint64_t retireValue = state.scheduleProducerReacquire(
            key, desc->completion_timeline_value);
        out->count = result.count;
        out->min_range_bits = result.minRangeBits;
        out->checksum = result.checksum;
        out->source_ray_count = result.sourceRayCount;
        out->retire_value = retireValue;
        return 0;
    } catch (const std::exception & e) { gLastError = e.what(); return -1; }
}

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
            it->second.cancelled = true;
            ++state.stats.cancellations;
            state.scheduleProducerReacquire(key, it->second.readyValue);
        }
        if (retire_value) *retire_value = it->second.retireValue;
        if (desc->point_fd >= 0) ::close(desc->point_fd);
        if (desc->meta_fd >= 0) ::close(desc->meta_fd);
        if (desc->semaphore_fd >= 0) ::close(desc->semaphore_fd);
        desc->point_fd = desc->meta_fd = desc->semaphore_fd = -1;
        return 0;
    } catch (const std::exception & e) { gLastError = e.what(); return -1; }
}

int irv21_collect(void * handle, uint32_t * reclaimed)
{
    try {
        gLastError.clear();
        if (!handle) throw std::runtime_error("null P21 collect backend");
        const uint32_t count = retirement21(handle).collect();
        if (reclaimed) *reclaimed = count;
        return 0;
    } catch (const std::exception & e) { gLastError = e.what(); return -1; }
}

int irv21_poll_lease(void * handle, uint32_t slot, uint64_t sequence,
                     uint64_t generation, uint32_t * retired)
{
    try {
        gLastError.clear();
        if (!handle || !retired) throw std::runtime_error("null P21 lease poll argument");
        auto & state = retirement21(handle);
        state.collect();
        LeaseKey21 key{slot, generation};
        auto it = state.leases.find(key);
        if (it == state.leases.end() || it->second.sequence != sequence)
            throw std::runtime_error("stale P21 lease generation");
        *retired = it->second.retired ? 1u : 0u;
        return 0;
    } catch (const std::exception & e) { gLastError = e.what(); return -1; }
}

int irv21_forget_lease(void * handle, uint32_t slot, uint64_t sequence,
                       uint64_t generation)
{
    try {
        gLastError.clear();
        if (!handle) throw std::runtime_error("null P21 forget backend");
        auto & state = retirement21(handle);
        LeaseKey21 key{slot, generation};
        auto it = state.leases.find(key);
        if (it == state.leases.end() || it->second.sequence != sequence)
            throw std::runtime_error("stale P21 forget generation");
        if (!it->second.retired) throw std::runtime_error("P21 lease not retired yet");
        state.leases.erase(it);
        return 0;
    } catch (const std::exception & e) { gLastError = e.what(); return -1; }
}

int irv21_wait_all(void * handle, uint64_t timeout_ns, uint32_t * ready)
{
    try {
        gLastError.clear();
        if (!handle || !ready) throw std::runtime_error("null P21 wait-all argument");
        auto & state = retirement21(handle);
        for (const auto & item : state.leases)
            if (!item.second.retired && !item.second.reacquireScheduled)
                throw std::runtime_error("P21 wait-all has unscheduled external lease");
        if (!state.nextRetireValue) { *ready = 1u; return 0; }
        VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
        wi.semaphoreCount = 1;
        wi.pSemaphores = &state.retireTimeline;
        wi.pValues = &state.nextRetireValue;
        const VkResult rc = vkWaitSemaphores(state.backend->device, &wi, timeout_ns);
        if (rc == VK_TIMEOUT) { *ready = 0u; return 0; }
        check(rc, "vkWaitSemaphores(P21 wait-all)");
        state.collect();
        *ready = 1u;
        return 0;
    } catch (const std::exception & e) { gLastError = e.what(); return -1; }
}

int irv21_set_geometry(void * handle, uint32_t geometry_id,
                       const float * verts, uint32_t vertex_count,
                       const uint32_t * inds, uint32_t index_count)
{
    try {
        gLastError.clear();
        if (!handle) throw std::runtime_error("null P21 geometry backend");
        if (!geometry_id || geometry_id > kP16MaxCustomIndex)
            throw std::runtime_error("P21 geometry id must be 1..0x00ffffff");
        if (!verts || !inds || vertex_count < 3 || index_count < 3 || index_count % 3)
            throw std::runtime_error("invalid P21 geometry");
        for (uint32_t i = 0; i < index_count; ++i)
            if (inds[i] >= vertex_count) throw std::runtime_error("P21 triangle index out of range");

        auto * backend = static_cast<P18Backend *>(handle);
        auto & retirement = retirement21(handle);
        auto it = backend->meshes.find(geometry_id);
        if (it == backend->meshes.end()) {
            backend->setGeometry17(geometry_id, verts, vertex_count, inds, index_count);
            return 0;
        }
        P16Mesh & current = it->second;
        const bool sameTopology = current.blasReady &&
            current.vertexCount == vertex_count && current.indexCount == index_count &&
            std::equal(current.topology.begin(), current.topology.end(), inds);
        if (sameTopology) {
            backend->setGeometry17(geometry_id, verts, vertex_count, inds, index_count);
            return 0;
        }

        const uint64_t oldBytes = meshBytes21(current);
        retirement.collect();
        if (uint64_t(retirement.retireQueue.size()) + 1u > retirement.maxRetireRecords ||
            retirement.pendingRetireBytes + retirement.stagedMeshBytes + oldBytes >
                retirement.maxRetireBytes) {
            ++retirement.stats.backpressureEvents;
            throw std::runtime_error("P21 BLAS replacement retirement bound reached");
        }
        P16Mesh replacement = buildReplacementMesh21(
            *backend, geometry_id, verts, vertex_count, inds, index_count, current.transform);
        P16Mesh old = std::move(current);
        current = std::move(replacement);
        retirement.stageOldMesh(std::move(old), backend->nextSequence);
        ++backend->p16stats.blasBuilds;
        backend->p16TlasDirty = true;
        backend->p16TlasNeedsRebuild = true;
        backend->sceneReady = false;
        backend->p16stats.meshCount = uint32_t(backend->meshes.size());
        return 0;
    } catch (const std::exception & e) { gLastError = e.what(); return -1; }
}

int irv21_remove_geometry(void * handle, uint32_t geometry_id)
{
    try {
        gLastError.clear();
        if (!handle) throw std::runtime_error("null P21 remove-geometry backend");
        auto * backend = static_cast<P18Backend *>(handle);
        for (const auto & item : backend->p17Instances)
            if (item.second.geometryId == geometry_id)
                throw std::runtime_error("cannot remove P21 geometry while instances reference it");
        auto it = backend->meshes.find(geometry_id);
        if (it == backend->meshes.end()) return 0;
        auto & retirement = retirement21(handle);
        const uint64_t oldBytes = meshBytes21(it->second);
        retirement.collect();
        if (uint64_t(retirement.retireQueue.size()) + 1u > retirement.maxRetireRecords ||
            retirement.pendingRetireBytes + retirement.stagedMeshBytes + oldBytes >
                retirement.maxRetireBytes) {
            ++retirement.stats.backpressureEvents;
            throw std::runtime_error("P21 BLAS removal retirement bound reached");
        }
        P16Mesh old = std::move(it->second);
        backend->meshes.erase(it);
        retirement.stageOldMesh(std::move(old), backend->nextSequence);
        ++backend->p16stats.removals;
        backend->p16stats.meshCount = uint32_t(backend->meshes.size());
        backend->p16TlasDirty = true;
        backend->p16TlasNeedsRebuild = true;
        backend->sceneReady = false;
        return 0;
    } catch (const std::exception & e) { gLastError = e.what(); return -1; }
}

int irv21_commit(void * handle, uint32_t * mode)
{
    try {
        gLastError.clear();
        if (!handle || !mode) throw std::runtime_error("null P21 commit argument");
        auto * backend = static_cast<P18Backend *>(handle);
        *mode = commitScene21(*backend, retirement21(handle));
        return 0;
    } catch (const std::exception & e) { gLastError = e.what(); return -1; }
}

int irv21_get_stats(void * handle, Irv21Stats * out)
{
    try {
        gLastError.clear();
        if (!handle || !out) throw std::runtime_error("null P21 stats argument");
        auto & state = retirement21(handle);
        state.collect();
        *out = {
            uint32_t(state.slots.size()),
            state.activeExternalLoans(),
            uint32_t(state.retireQueue.size()),
            state.maxRetireRecords,
            state.pendingRetireBytes,
            state.maxRetireBytes,
            state.stats.peakRetireCount,
            state.stats.peakRetireBytes,
            state.nextRetireValue,
            state.completedRetireValue(),
            state.oldestRetireLag(),
            state.stats.exports,
            state.stats.consumes,
            state.stats.cancellations,
            state.stats.reacquireSubmissions,
            state.stats.reclaimedRecords,
            state.stats.reclaimedBytes,
            state.stats.backpressureEvents,
            state.stats.forcedDrainCount,
            state.stats.blasReplacementRetires,
            state.stats.tlasReplacementRetires,
            irv21_device_wait_idle_calls(),
        };
        return 0;
    } catch (const std::exception & e) { gLastError = e.what(); return -1; }
}

} // extern "C"
