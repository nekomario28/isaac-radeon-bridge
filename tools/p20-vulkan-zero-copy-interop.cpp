#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <unistd.h>

namespace p20shim {

struct ExportAllocation {
    VkDeviceSize allocationSize = 0;
    uint32_t memoryTypeIndex = 0;
};

thread_local bool gExportP19 = false;
thread_local bool gNextAllocationExportable = false;
std::map<VkDeviceMemory, ExportAllocation> gExportAllocations;

bool hasDeviceExtension(VkPhysicalDevice physical, const char* name) {
    uint32_t count = 0;
    if (::vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, nullptr) != VK_SUCCESS)
        return false;
    std::vector<VkExtensionProperties> props(count);
    if (::vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, props.data()) != VK_SUCCESS)
        return false;
    for (const auto& p : props)
        if (std::strcmp(p.extensionName, name) == 0) return true;
    return false;
}

VKAPI_ATTR VkResult VKAPI_CALL createDevice(
    VkPhysicalDevice physical, const VkDeviceCreateInfo* info,
    const VkAllocationCallbacks* allocator, VkDevice* out) {
    if (!info) return VK_ERROR_INITIALIZATION_FAILED;
    const char* required[] = {
        VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,
        VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME,
    };
    std::vector<const char*> names;
    names.reserve(info->enabledExtensionCount + 2);
    for (uint32_t i = 0; i < info->enabledExtensionCount; ++i)
        names.push_back(info->ppEnabledExtensionNames[i]);
    for (const char* name : required) {
        if (!hasDeviceExtension(physical, name)) return VK_ERROR_EXTENSION_NOT_PRESENT;
        bool present = false;
        for (const char* current : names)
            present |= std::strcmp(current, name) == 0;
        if (!present) names.push_back(name);
    }
    VkDeviceCreateInfo copy = *info;
    copy.enabledExtensionCount = uint32_t(names.size());
    copy.ppEnabledExtensionNames = names.data();
    return ::vkCreateDevice(physical, &copy, allocator, out);
}

VKAPI_ATTR VkResult VKAPI_CALL createBuffer(
    VkDevice device, const VkBufferCreateInfo* info,
    const VkAllocationCallbacks* allocator, VkBuffer* out) {
    gNextAllocationExportable = false;
    if (!info) return VK_ERROR_INITIALIZATION_FAILED;
    const bool exportable = gExportP19 &&
        ((info->usage & VK_BUFFER_USAGE_STORAGE_BUFFER_BIT) != 0);
    if (!exportable) return ::vkCreateBuffer(device, info, allocator, out);

    VkExternalMemoryBufferCreateInfo external{
        VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
    external.pNext = info->pNext;
    external.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
    VkBufferCreateInfo copy = *info;
    copy.pNext = &external;
    VkResult rc = ::vkCreateBuffer(device, &copy, allocator, out);
    if (rc == VK_SUCCESS) gNextAllocationExportable = true;
    return rc;
}

VKAPI_ATTR VkResult VKAPI_CALL allocateMemory(
    VkDevice device, const VkMemoryAllocateInfo* info,
    const VkAllocationCallbacks* allocator, VkDeviceMemory* out) {
    if (!info) return VK_ERROR_INITIALIZATION_FAILED;
    const bool exportable = gExportP19 && gNextAllocationExportable;
    gNextAllocationExportable = false;
    if (!exportable) return ::vkAllocateMemory(device, info, allocator, out);

    VkExportMemoryAllocateInfo exportInfo{
        VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO};
    exportInfo.pNext = info->pNext;
    exportInfo.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
    VkMemoryAllocateInfo copy = *info;
    copy.pNext = &exportInfo;
    VkResult rc = ::vkAllocateMemory(device, &copy, allocator, out);
    if (rc == VK_SUCCESS && out && *out) {
        gExportAllocations[*out] = {info->allocationSize, info->memoryTypeIndex};
    }
    return rc;
}

VKAPI_ATTR void VKAPI_CALL freeMemory(
    VkDevice device, VkDeviceMemory memory, const VkAllocationCallbacks* allocator) {
    if (memory) gExportAllocations.erase(memory);
    ::vkFreeMemory(device, memory, allocator);
}

VKAPI_ATTR VkResult VKAPI_CALL createSemaphore(
    VkDevice device, const VkSemaphoreCreateInfo* info,
    const VkAllocationCallbacks* allocator, VkSemaphore* out) {
    if (!info || !gExportP19) return ::vkCreateSemaphore(device, info, allocator, out);
    VkExportSemaphoreCreateInfo exportInfo{
        VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO};
    exportInfo.pNext = info->pNext;
    exportInfo.handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
    VkSemaphoreCreateInfo copy = *info;
    copy.pNext = &exportInfo;
    return ::vkCreateSemaphore(device, &copy, allocator, out);
}

struct ExportScope {
    ExportScope() { gExportP19 = true; }
    ~ExportScope() { gExportP19 = false; gNextAllocationExportable = false; }
};

} // namespace p20shim

// Compile the already-proven P19 producer/consumer unchanged, but intercept the
// Vulkan creation calls only in this P20 translation unit. Ordinary P19 builds
// do not see these macros and retain their original allocation/device contract.
#define vkCreateDevice p20shim::createDevice
#define vkCreateBuffer p20shim::createBuffer
#define vkAllocateMemory p20shim::allocateMemory
#define vkFreeMemory p20shim::freeMemory
#define vkCreateSemaphore p20shim::createSemaphore
#include "p19-vulkan-pointcloud-consumer.cpp"
#undef vkCreateDevice
#undef vkCreateBuffer
#undef vkAllocateMemory
#undef vkFreeMemory
#undef vkCreateSemaphore

namespace {

constexpr VkBufferUsageFlags kPointUsage =
    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
    VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;

struct P20Summary {
    uint32_t count = 0;
    uint32_t minRangeBits = 0x7f800000u;
    uint32_t checksum = 0;
    uint32_t sourceRayCount = 0;
};
static_assert(sizeof(P20Summary) == 16);

struct ImportBuffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
};

struct HostBuffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    void* mapped = nullptr;
    VkMemoryPropertyFlags properties = 0;
};

std::vector<uint32_t> readSpv20(const char* path) {
    if (!path || !*path) throw std::runtime_error("P20 importer SPIR-V path is empty");
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error(std::string("cannot open P20 SPIR-V: ") + path);
    auto bytes = in.tellg();
    if (bytes <= 0 || (bytes % 4) != 0) throw std::runtime_error("invalid P20 SPIR-V size");
    in.seekg(0);
    std::vector<uint32_t> words(size_t(bytes) / 4);
    if (!in.read(reinterpret_cast<char*>(words.data()), bytes) ||
        words.empty() || words[0] != 0x07230203u)
        throw std::runtime_error("invalid P20 SPIR-V content");
    return words;
}

uint32_t chooseMemoryType20(const VkPhysicalDeviceMemoryProperties& props,
                            uint32_t bits, VkMemoryPropertyFlags required,
                            VkMemoryPropertyFlags preferred) {
    int bestScore = -1;
    uint32_t best = UINT32_MAX;
    for (uint32_t i = 0; i < props.memoryTypeCount; ++i) {
        if ((bits & (1u << i)) == 0) continue;
        auto flags = props.memoryTypes[i].propertyFlags;
        if ((flags & required) != required) continue;
        int score = __builtin_popcount(flags & preferred);
        if (score > bestScore) { bestScore = score; best = i; }
    }
    if (best == UINT32_MAX) throw std::runtime_error("P20 importer has no suitable memory type");
    return best;
}

struct Importer20 {
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    uint32_t queueFamily = UINT32_MAX;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties memoryProps{};
    VkCommandPool commandPool = VK_NULL_HANDLE;
    VkCommandBuffer command = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkDescriptorSetLayout descriptorLayout = VK_NULL_HANDLE;
    VkDescriptorPool descriptorPool = VK_NULL_HANDLE;
    VkDescriptorSet descriptorSet = VK_NULL_HANDLE;
    VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
    VkShaderModule shader = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkSemaphore importedTimeline = VK_NULL_HANDLE;
    ImportBuffer points;
    ImportBuffer meta;
    HostBuffer summary;

    explicit Importer20(P18Backend* producer, const char* spv) {
        if (!producer) throw std::runtime_error("P20 importer producer is null");
        physical = producer->physical;
        queueFamily = producer->queueFamily;
        try { init(spv); } catch (...) { cleanup(); throw; }
    }
    ~Importer20() { cleanup(); }

    void init(const char* spv) {
        const char* extensions[] = {
            VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,
            VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME,
        };
        for (const char* ext : extensions)
            if (!p20shim::hasDeviceExtension(physical, ext))
                throw std::runtime_error(std::string("P20 importer missing extension: ") + ext);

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
        check(::vkCreateDevice(physical, &d, nullptr, &device), "vkCreateDevice(P20 importer)");
        ::vkGetDeviceQueue(device, queueFamily, 0, &queue);
        ::vkGetPhysicalDeviceMemoryProperties(physical, &memoryProps);

        VkCommandPoolCreateInfo pool{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pool.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        pool.queueFamilyIndex = queueFamily;
        check(::vkCreateCommandPool(device, &pool, nullptr, &commandPool),
              "vkCreateCommandPool(P20 importer)");
        VkCommandBufferAllocateInfo ca{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ca.commandPool = commandPool;
        ca.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ca.commandBufferCount = 1;
        check(::vkAllocateCommandBuffers(device, &ca, &command),
              "vkAllocateCommandBuffers(P20 importer)");
        VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        check(::vkCreateFence(device, &fi, nullptr, &fence), "vkCreateFence(P20 importer)");

        std::array<VkDescriptorSetLayoutBinding, 3> bindings{};
        for (uint32_t i = 0; i < bindings.size(); ++i)
            bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                           VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        li.bindingCount = uint32_t(bindings.size());
        li.pBindings = bindings.data();
        check(::vkCreateDescriptorSetLayout(device, &li, nullptr, &descriptorLayout),
              "vkCreateDescriptorSetLayout(P20 importer)");
        VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pli.setLayoutCount = 1;
        pli.pSetLayouts = &descriptorLayout;
        check(::vkCreatePipelineLayout(device, &pli, nullptr, &pipelineLayout),
              "vkCreatePipelineLayout(P20 importer)");
        auto words = readSpv20(spv);
        VkShaderModuleCreateInfo sm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        sm.codeSize = words.size() * sizeof(uint32_t);
        sm.pCode = words.data();
        check(::vkCreateShaderModule(device, &sm, nullptr, &shader),
              "vkCreateShaderModule(P20 importer)");
        VkPipelineShaderStageCreateInfo stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        stage.module = shader;
        stage.pName = "main";
        VkComputePipelineCreateInfo cp{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cp.stage = stage;
        cp.layout = pipelineLayout;
        check(::vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cp, nullptr, &pipeline),
              "vkCreateComputePipelines(P20 importer)");

        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3};
        VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpi.maxSets = 1;
        dpi.poolSizeCount = 1;
        dpi.pPoolSizes = &ps;
        check(::vkCreateDescriptorPool(device, &dpi, nullptr, &descriptorPool),
              "vkCreateDescriptorPool(P20 importer)");
        VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dai.descriptorPool = descriptorPool;
        dai.descriptorSetCount = 1;
        dai.pSetLayouts = &descriptorLayout;
        check(::vkAllocateDescriptorSets(device, &dai, &descriptorSet),
              "vkAllocateDescriptorSets(P20 importer)");

        summary = makeHostBuffer(sizeof(P20Summary));
    }

    HostBuffer makeHostBuffer(VkDeviceSize bytes) {
        HostBuffer out;
        out.size = bytes;
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.size = bytes;
        bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        check(::vkCreateBuffer(device, &bi, nullptr, &out.buffer),
              "vkCreateBuffer(P20 summary)");
        VkMemoryRequirements req{};
        ::vkGetBufferMemoryRequirements(device, out.buffer, &req);
        uint32_t mt = chooseMemoryType20(
            memoryProps, req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
        out.properties = memoryProps.memoryTypes[mt].propertyFlags;
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = mt;
        check(::vkAllocateMemory(device, &ai, nullptr, &out.memory),
              "vkAllocateMemory(P20 summary)");
        check(::vkBindBufferMemory(device, out.buffer, out.memory, 0),
              "vkBindBufferMemory(P20 summary)");
        check(::vkMapMemory(device, out.memory, 0, VK_WHOLE_SIZE, 0, &out.mapped),
              "vkMapMemory(P20 summary)");
        return out;
    }

    ImportBuffer importBuffer(int sourceFd, VkDeviceSize bufferBytes,
                              VkDeviceSize allocationBytes, uint32_t memoryTypeIndex) {
        int fd = ::dup(sourceFd);
        if (fd < 0) throw std::runtime_error("dup(P20 memory fd) failed");
        ImportBuffer out;
        VkExternalMemoryBufferCreateInfo external{
            VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
        external.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.pNext = &external;
        bi.size = bufferBytes;
        bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VkResult rc = ::vkCreateBuffer(device, &bi, nullptr, &out.buffer);
        if (rc != VK_SUCCESS) { ::close(fd); check(rc, "vkCreateBuffer(P20 import)"); }

        VkMemoryRequirements req{};
        ::vkGetBufferMemoryRequirements(device, out.buffer, &req);
        if ((req.memoryTypeBits & (1u << memoryTypeIndex)) == 0) {
            ::close(fd);
            throw std::runtime_error("P20 OPAQUE_FD memory type incompatible with import buffer");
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
            check(rc, "vkAllocateMemory(P20 import)");
        }
        // Successful OPAQUE_FD import transfers fd ownership to Vulkan.
        check(::vkBindBufferMemory(device, out.buffer, out.memory, 0),
              "vkBindBufferMemory(P20 import)");
        return out;
    }

    VkSemaphore importTimeline(int sourceFd) {
        int fd = ::dup(sourceFd);
        if (fd < 0) throw std::runtime_error("dup(P20 semaphore fd) failed");
        VkSemaphoreTypeCreateInfo type{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
        type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        type.initialValue = 0;
        VkSemaphoreCreateInfo ci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        ci.pNext = &type;
        VkSemaphore semaphore = VK_NULL_HANDLE;
        VkResult rc = ::vkCreateSemaphore(device, &ci, nullptr, &semaphore);
        if (rc != VK_SUCCESS) { ::close(fd); check(rc, "vkCreateSemaphore(P20 import)"); }
        auto importFd = reinterpret_cast<PFN_vkImportSemaphoreFdKHR>(
            ::vkGetDeviceProcAddr(device, "vkImportSemaphoreFdKHR"));
        if (!importFd) { ::close(fd); throw std::runtime_error("missing vkImportSemaphoreFdKHR"); }
        VkImportSemaphoreFdInfoKHR ii{VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR};
        ii.semaphore = semaphore;
        ii.flags = 0;
        ii.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
        ii.fd = fd;
        rc = importFd(device, &ii);
        if (rc != VK_SUCCESS) { ::close(fd); check(rc, "vkImportSemaphoreFdKHR(P20)"); }
        return semaphore;
    }

    P20Summary consume(int pointFd, int metaFd, int semaphoreFd,
                       VkDeviceSize pointBytes, VkDeviceSize pointAllocationBytes,
                       uint32_t pointMemoryType, VkDeviceSize metaBytes,
                       VkDeviceSize metaAllocationBytes, uint32_t metaMemoryType,
                       uint32_t rayCount, uint64_t timelineValue) {
        points = importBuffer(pointFd, pointBytes, pointAllocationBytes, pointMemoryType);
        meta = importBuffer(metaFd, metaBytes, metaAllocationBytes, metaMemoryType);
        importedTimeline = importTimeline(semaphoreFd);

        VkDescriptorBufferInfo infos[3] = {
            {points.buffer, 0, pointBytes},
            {meta.buffer, 0, metaBytes},
            {summary.buffer, 0, summary.size},
        };
        std::array<VkWriteDescriptorSet, 3> writes{};
        for (uint32_t i = 0; i < writes.size(); ++i) {
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = descriptorSet;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &infos[i];
        }
        ::vkUpdateDescriptorSets(device, uint32_t(writes.size()), writes.data(), 0, nullptr);

        P20Summary initial{};
        check(::vkResetCommandBuffer(command, 0), "vkResetCommandBuffer(P20 importer)");
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        check(::vkBeginCommandBuffer(command, &begin), "vkBeginCommandBuffer(P20 importer)");
        ::vkCmdUpdateBuffer(command, summary.buffer, 0, sizeof(initial), &initial);
        VkMemoryBarrier transfer{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        transfer.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        transfer.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        ::vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT,
                               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                               0, 1, &transfer, 0, nullptr, 0, nullptr);
        ::vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        ::vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_COMPUTE,
                                  pipelineLayout, 0, 1, &descriptorSet, 0, nullptr);
        ::vkCmdDispatch(command, (rayCount + 255u) / 256u, 1, 1);
        VkMemoryBarrier host{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        host.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        host.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        ::vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                               VK_PIPELINE_STAGE_HOST_BIT,
                               0, 1, &host, 0, nullptr, 0, nullptr);
        check(::vkEndCommandBuffer(command), "vkEndCommandBuffer(P20 importer)");

        VkTimelineSemaphoreSubmitInfo timeline{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
        timeline.waitSemaphoreValueCount = 1;
        timeline.pWaitSemaphoreValues = &timelineValue;
        VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.pNext = &timeline;
        submit.waitSemaphoreCount = 1;
        submit.pWaitSemaphores = &importedTimeline;
        submit.pWaitDstStageMask = &waitStage;
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &command;
        check(::vkResetFences(device, 1, &fence), "vkResetFences(P20 importer)");
        check(::vkQueueSubmit(queue, 1, &submit, fence), "vkQueueSubmit(P20 imported consumer)");
        check(::vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX),
              "vkWaitForFences(P20 importer)");
        if ((summary.properties & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) == 0) {
            VkMappedMemoryRange range{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
            range.memory = summary.memory;
            range.size = VK_WHOLE_SIZE;
            check(::vkInvalidateMappedMemoryRanges(device, 1, &range),
                  "vkInvalidateMappedMemoryRanges(P20 importer)");
        }
        P20Summary out{};
        std::memcpy(&out, summary.mapped, sizeof(out));
        return out;
    }

    void cleanupImportBuffer(ImportBuffer& b) {
        if (b.buffer) ::vkDestroyBuffer(device, b.buffer, nullptr);
        if (b.memory) ::vkFreeMemory(device, b.memory, nullptr);
        b = {};
    }

    void cleanup() {
        if (!device) return;
        ::vkDeviceWaitIdle(device);
        if (summary.mapped) ::vkUnmapMemory(device, summary.memory);
        if (summary.buffer) ::vkDestroyBuffer(device, summary.buffer, nullptr);
        if (summary.memory) ::vkFreeMemory(device, summary.memory, nullptr);
        summary = {};
        cleanupImportBuffer(meta);
        cleanupImportBuffer(points);
        if (importedTimeline) ::vkDestroySemaphore(device, importedTimeline, nullptr);
        if (pipeline) ::vkDestroyPipeline(device, pipeline, nullptr);
        if (shader) ::vkDestroyShaderModule(device, shader, nullptr);
        if (pipelineLayout) ::vkDestroyPipelineLayout(device, pipelineLayout, nullptr);
        if (descriptorPool) ::vkDestroyDescriptorPool(device, descriptorPool, nullptr);
        if (descriptorLayout) ::vkDestroyDescriptorSetLayout(device, descriptorLayout, nullptr);
        if (fence) ::vkDestroyFence(device, fence, nullptr);
        if (commandPool) ::vkDestroyCommandPool(device, commandPool, nullptr);
        ::vkDestroyDevice(device, nullptr);
        device = VK_NULL_HANDLE;
    }
};

} // namespace

extern "C" {

struct Irv20Caps {
    uint32_t opaque_memory_exportable;
    uint32_t opaque_memory_importable;
    uint32_t opaque_semaphore_exportable;
    uint32_t opaque_semaphore_importable;
    uint32_t dma_buf_extension;
    uint32_t dma_buf_exportable;
    uint32_t dma_buf_importable;
    uint32_t reserved;
};

struct Irv20Export {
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
};

struct Irv20Summary {
    uint32_t count;
    uint32_t min_range_bits;
    uint32_t checksum;
    uint32_t source_ray_count;
};

int irv20_init(void* handle, const char* point_spv_path) {
    try {
        gLastError.clear();
        p20shim::ExportScope scope;
        return irv19_init(handle, point_spv_path);
    } catch (const std::exception& e) { gLastError = e.what(); return -1; }
}

int irv20_cleanup(void* handle) {
    return irv19_cleanup(handle);
}

int irv20_get_caps(void* handle, Irv20Caps* out) {
    try {
        gLastError.clear();
        if (!handle || !out) throw std::runtime_error("null P20 capability argument");
        auto* backend = static_cast<P18Backend*>(handle);
        *out = {};

        VkPhysicalDeviceExternalBufferInfo bi{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO};
        bi.flags = 0;
        bi.usage = kPointUsage;
        bi.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
        VkExternalBufferProperties bp{VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES};
        ::vkGetPhysicalDeviceExternalBufferProperties(backend->physical, &bi, &bp);
        const auto mf = bp.externalMemoryProperties.externalMemoryFeatures;
        out->opaque_memory_exportable =
            (mf & VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT) ? 1u : 0u;
        out->opaque_memory_importable =
            (mf & VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT) ? 1u : 0u;

        VkPhysicalDeviceExternalSemaphoreInfo si{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_SEMAPHORE_INFO};
        si.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
        VkExternalSemaphoreProperties sp{VK_STRUCTURE_TYPE_EXTERNAL_SEMAPHORE_PROPERTIES};
        ::vkGetPhysicalDeviceExternalSemaphoreProperties(backend->physical, &si, &sp);
        out->opaque_semaphore_exportable =
            (sp.externalSemaphoreFeatures & VK_EXTERNAL_SEMAPHORE_FEATURE_EXPORTABLE_BIT) ? 1u : 0u;
        out->opaque_semaphore_importable =
            (sp.externalSemaphoreFeatures & VK_EXTERNAL_SEMAPHORE_FEATURE_IMPORTABLE_BIT) ? 1u : 0u;

#ifdef VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME
        out->dma_buf_extension = p20shim::hasDeviceExtension(
            backend->physical, VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME) ? 1u : 0u;
        if (out->dma_buf_extension) {
            bi.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
            bp = {VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES};
            ::vkGetPhysicalDeviceExternalBufferProperties(backend->physical, &bi, &bp);
            const auto df = bp.externalMemoryProperties.externalMemoryFeatures;
            out->dma_buf_exportable =
                (df & VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT) ? 1u : 0u;
            out->dma_buf_importable =
                (df & VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT) ? 1u : 0u;
        }
#endif
        return 0;
    } catch (const std::exception& e) { gLastError = e.what(); return -1; }
}

int irv20_export_frame(void* handle, uint32_t slotIndex, uint64_t sequence,
                       Irv20Export* out) {
    try {
        gLastError.clear();
        if (!handle || !out) throw std::runtime_error("null P20 export argument");
        auto* backend = static_cast<P18Backend*>(handle);
        auto& state = p19State(handle);
        auto& slot = state.frame(slotIndex, sequence);
        auto pointIt = p20shim::gExportAllocations.find(slot.points.memory);
        auto metaIt = p20shim::gExportAllocations.find(slot.meta.memory);
        if (pointIt == p20shim::gExportAllocations.end())
            throw std::runtime_error("P19 point allocation is not P20-exportable");
        if (metaIt == p20shim::gExportAllocations.end())
            throw std::runtime_error("P19 meta allocation is not P20-exportable");
        auto getMemoryFd = reinterpret_cast<PFN_vkGetMemoryFdKHR>(
            ::vkGetDeviceProcAddr(backend->device, "vkGetMemoryFdKHR"));
        auto getSemaphoreFd = reinterpret_cast<PFN_vkGetSemaphoreFdKHR>(
            ::vkGetDeviceProcAddr(backend->device, "vkGetSemaphoreFdKHR"));
        if (!getMemoryFd || !getSemaphoreFd)
            throw std::runtime_error("P20 producer external-FD entry points unavailable");

        Irv20Export desc{};
        desc.point_fd = desc.meta_fd = desc.semaphore_fd = -1;
        VkMemoryGetFdInfoKHR mi{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR};
        mi.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
        mi.memory = slot.points.memory;
        check(getMemoryFd(backend->device, &mi, &desc.point_fd),
              "vkGetMemoryFdKHR(P20 points)");
        mi.memory = slot.meta.memory;
        VkResult rc = getMemoryFd(backend->device, &mi, &desc.meta_fd);
        if (rc != VK_SUCCESS) {
            ::close(desc.point_fd);
            check(rc, "vkGetMemoryFdKHR(P20 meta)");
        }
        VkSemaphoreGetFdInfoKHR si{VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR};
        si.semaphore = state.timeline;
        si.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
        rc = getSemaphoreFd(backend->device, &si, &desc.semaphore_fd);
        if (rc != VK_SUCCESS) {
            ::close(desc.point_fd); ::close(desc.meta_fd);
            check(rc, "vkGetSemaphoreFdKHR(P20 timeline)");
        }
        desc.slot = slotIndex;
        desc.sequence = sequence;
        desc.ready_timeline_value = sequence;
        desc.point_buffer_bytes = uint64_t(slot.points.size);
        desc.point_allocation_bytes = uint64_t(pointIt->second.allocationSize);
        desc.point_memory_type_index = pointIt->second.memoryTypeIndex;
        desc.point_stride = kP19PointStride;
        desc.meta_buffer_bytes = uint64_t(slot.meta.size);
        desc.meta_allocation_bytes = uint64_t(metaIt->second.allocationSize);
        desc.meta_memory_type_index = metaIt->second.memoryTypeIndex;
        desc.ray_count = slot.rayCount;
        *out = desc;
        return 0;
    } catch (const std::exception& e) { gLastError = e.what(); return -1; }
}

int irv20_consume_exported(void* handle, const Irv20Export* desc,
                           const char* importer_spv_path, Irv20Summary* out) {
    try {
        gLastError.clear();
        if (!handle || !desc || !out) throw std::runtime_error("null P20 consume argument");
        if (desc->point_fd < 0 || desc->meta_fd < 0 || desc->semaphore_fd < 0)
            throw std::runtime_error("P20 descriptor contains closed FD");
        auto* backend = static_cast<P18Backend*>(handle);
        Importer20 importer(backend, importer_spv_path);
        P20Summary summary = importer.consume(
            desc->point_fd, desc->meta_fd, desc->semaphore_fd,
            desc->point_buffer_bytes, desc->point_allocation_bytes,
            desc->point_memory_type_index, desc->meta_buffer_bytes,
            desc->meta_allocation_bytes, desc->meta_memory_type_index,
            desc->ray_count, desc->ready_timeline_value);
        out->count = summary.count;
        out->min_range_bits = summary.minRangeBits;
        out->checksum = summary.checksum;
        out->source_ray_count = summary.sourceRayCount;
        return 0;
    } catch (const std::exception& e) { gLastError = e.what(); return -1; }
}

int irv20_close_export(Irv20Export* desc) {
    try {
        gLastError.clear();
        if (!desc) throw std::runtime_error("null P20 close descriptor");
        if (desc->point_fd >= 0) ::close(desc->point_fd);
        if (desc->meta_fd >= 0) ::close(desc->meta_fd);
        if (desc->semaphore_fd >= 0) ::close(desc->semaphore_fd);
        desc->point_fd = desc->meta_fd = desc->semaphore_fd = -1;
        return 0;
    } catch (const std::exception& e) { gLastError = e.what(); return -1; }
}

} // extern "C"
