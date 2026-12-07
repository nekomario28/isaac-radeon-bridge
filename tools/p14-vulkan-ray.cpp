#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{

constexpr uint32_t kAmdVendor = 0x1002;
constexpr uint32_t kRx7800XtDevice = 0x747e;
constexpr uint32_t kLocalSize = 256;
constexpr uint32_t kBenchmarkIterations = 12;
constexpr std::array<uint32_t, 3> kRayCounts = {10000u, 100000u, 1000000u};

void vkCheck(VkResult result, const char* what)
{
    if (result != VK_SUCCESS)
    {
        std::ostringstream os;
        os << what << " failed with VkResult " << static_cast<int>(result);
        throw std::runtime_error(os.str());
    }
}

VkDeviceSize alignUp(VkDeviceSize value, VkDeviceSize alignment)
{
    if (alignment == 0) return value;
    return (value + alignment - 1) / alignment * alignment;
}

std::string versionString(uint32_t version)
{
    std::ostringstream out;
    out << VK_VERSION_MAJOR(version) << '.' << VK_VERSION_MINOR(version) << '.' << VK_VERSION_PATCH(version);
    return out.str();
}

struct Buffer
{
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    void* mapped = nullptr;
    VkMemoryPropertyFlags properties = 0;
};

struct AccelerationStructure
{
    VkAccelerationStructureKHR handle = VK_NULL_HANDLE;
    Buffer storage;
    VkDeviceAddress address = 0;
};

struct Context
{
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t queueFamily = UINT32_MAX;
    VkPhysicalDeviceProperties properties{};
    VkPhysicalDeviceMemoryProperties memoryProperties{};
    VkQueueFamilyProperties queueProperties{};
    VkPhysicalDeviceRayTracingPipelinePropertiesKHR rtProperties{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_PROPERTIES_KHR};
    std::set<std::string> extensions;

    PFN_vkCreateAccelerationStructureKHR createAccelerationStructure = nullptr;
    PFN_vkDestroyAccelerationStructureKHR destroyAccelerationStructure = nullptr;
    PFN_vkGetAccelerationStructureBuildSizesKHR getAccelerationStructureBuildSizes = nullptr;
    PFN_vkCmdBuildAccelerationStructuresKHR cmdBuildAccelerationStructures = nullptr;
    PFN_vkGetAccelerationStructureDeviceAddressKHR getAccelerationStructureDeviceAddress = nullptr;
    PFN_vkCreateRayTracingPipelinesKHR createRayTracingPipelines = nullptr;
    PFN_vkGetRayTracingShaderGroupHandlesKHR getRayTracingShaderGroupHandles = nullptr;
    PFN_vkCmdTraceRaysKHR cmdTraceRays = nullptr;
};

struct RayResult
{
    uint32_t hit;
    uint32_t tBits;
};
static_assert(sizeof(RayResult) == 8);

struct Validation
{
    uint64_t mismatchCount = 0;
    uint64_t hitCount = 0;
    uint32_t firstMismatch = UINT32_MAX;
    uint32_t firstHit = 0;
    float firstT = 0.0f;
};

struct BenchmarkEntry
{
    uint32_t rayCount = 0;
    double queryMs = 0.0;
    double queryRaysPerSecond = 0.0;
    double rtMs = 0.0;
    double rtRaysPerSecond = 0.0;
    Validation queryValidation;
    Validation rtValidation;
};

uint32_t findMemoryType(const Context& ctx,
                        uint32_t bits,
                        VkMemoryPropertyFlags required,
                        VkMemoryPropertyFlags preferred)
{
    int bestScore = -1;
    uint32_t best = UINT32_MAX;
    for (uint32_t i = 0; i < ctx.memoryProperties.memoryTypeCount; ++i)
    {
        if ((bits & (1u << i)) == 0) continue;
        const VkMemoryPropertyFlags flags = ctx.memoryProperties.memoryTypes[i].propertyFlags;
        if ((flags & required) != required) continue;
        const int score = static_cast<int>(__builtin_popcount(flags & preferred));
        if (score > bestScore)
        {
            bestScore = score;
            best = i;
        }
    }
    if (best == UINT32_MAX)
        throw std::runtime_error("no compatible Vulkan memory type");
    return best;
}

Buffer createBuffer(Context& ctx,
                    VkDeviceSize size,
                    VkBufferUsageFlags usage,
                    VkMemoryPropertyFlags required,
                    VkMemoryPropertyFlags preferred,
                    bool map,
                    bool deviceAddress)
{
    Buffer out;
    out.size = size;

    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = size;
    bi.usage = usage;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    vkCheck(vkCreateBuffer(ctx.device, &bi, nullptr, &out.buffer), "vkCreateBuffer");

    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(ctx.device, out.buffer, &req);
    const uint32_t typeIndex = findMemoryType(ctx, req.memoryTypeBits, required, preferred);
    out.properties = ctx.memoryProperties.memoryTypes[typeIndex].propertyFlags;

    VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    flags.flags = deviceAddress ? VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT : 0;

    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.pNext = deviceAddress ? &flags : nullptr;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = typeIndex;
    vkCheck(vkAllocateMemory(ctx.device, &ai, nullptr, &out.memory), "vkAllocateMemory");
    vkCheck(vkBindBufferMemory(ctx.device, out.buffer, out.memory, 0), "vkBindBufferMemory");
    if (map)
        vkCheck(vkMapMemory(ctx.device, out.memory, 0, VK_WHOLE_SIZE, 0, &out.mapped), "vkMapMemory");
    return out;
}

void destroyBuffer(Context& ctx, Buffer& buffer)
{
    if (buffer.mapped) vkUnmapMemory(ctx.device, buffer.memory);
    if (buffer.buffer) vkDestroyBuffer(ctx.device, buffer.buffer, nullptr);
    if (buffer.memory) vkFreeMemory(ctx.device, buffer.memory, nullptr);
    buffer = {};
}

void flushHost(Context& ctx, const Buffer& buffer)
{
    if ((buffer.properties & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0) return;
    VkMappedMemoryRange range{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
    range.memory = buffer.memory;
    range.offset = 0;
    range.size = VK_WHOLE_SIZE;
    vkCheck(vkFlushMappedMemoryRanges(ctx.device, 1, &range), "vkFlushMappedMemoryRanges");
}

void invalidateHost(Context& ctx, const Buffer& buffer)
{
    if ((buffer.properties & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0) return;
    VkMappedMemoryRange range{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
    range.memory = buffer.memory;
    range.offset = 0;
    range.size = VK_WHOLE_SIZE;
    vkCheck(vkInvalidateMappedMemoryRanges(ctx.device, 1, &range), "vkInvalidateMappedMemoryRanges");
}

VkDeviceAddress bufferAddress(Context& ctx, VkBuffer buffer)
{
    VkBufferDeviceAddressInfo info{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    info.buffer = buffer;
    return vkGetBufferDeviceAddress(ctx.device, &info);
}

void beginCommand(VkCommandBuffer cmd)
{
    vkCheck(vkResetCommandBuffer(cmd, 0), "vkResetCommandBuffer");
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = 0;
    vkCheck(vkBeginCommandBuffer(cmd, &begin), "vkBeginCommandBuffer");
}

void submitAndWait(Context& ctx, VkCommandBuffer cmd, VkFence fence)
{
    vkCheck(vkEndCommandBuffer(cmd), "vkEndCommandBuffer");
    vkCheck(vkResetFences(ctx.device, 1, &fence), "vkResetFences");
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &cmd;
    vkCheck(vkQueueSubmit(ctx.queue, 1, &submit, fence), "vkQueueSubmit");
    vkCheck(vkWaitForFences(ctx.device, 1, &fence, VK_TRUE, UINT64_MAX), "vkWaitForFences");
}

void barrierTransferToShaders(VkCommandBuffer cmd, VkBuffer buffer, VkDeviceSize size)
{
    VkBufferMemoryBarrier barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.buffer = buffer;
    barrier.offset = 0;
    barrier.size = size;
    vkCmdPipelineBarrier(cmd,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR,
                         0, 0, nullptr, 1, &barrier, 0, nullptr);
}

void barrierShadersToTransfer(VkCommandBuffer cmd, VkBuffer buffer, VkDeviceSize size)
{
    VkBufferMemoryBarrier barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.buffer = buffer;
    barrier.offset = 0;
    barrier.size = size;
    vkCmdPipelineBarrier(cmd,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 0, nullptr, 1, &barrier, 0, nullptr);
}

std::vector<uint32_t> readSpirv(const std::string& path)
{
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("cannot open SPIR-V: " + path);
    const std::streamsize bytes = in.tellg();
    if (bytes <= 0 || (bytes % 4) != 0) throw std::runtime_error("invalid SPIR-V size: " + path);
    in.seekg(0);
    std::vector<uint32_t> words(static_cast<size_t>(bytes) / sizeof(uint32_t));
    if (!in.read(reinterpret_cast<char*>(words.data()), bytes))
        throw std::runtime_error("cannot read SPIR-V: " + path);
    if (words.empty() || words[0] != 0x07230203u)
        throw std::runtime_error("invalid SPIR-V magic: " + path);
    return words;
}

VkShaderModule createShader(Context& ctx, const std::string& path)
{
    const auto words = readSpirv(path);
    VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    ci.codeSize = words.size() * sizeof(uint32_t);
    ci.pCode = words.data();
    VkShaderModule module = VK_NULL_HANDLE;
    vkCheck(vkCreateShaderModule(ctx.device, &ci, nullptr, &module), "vkCreateShaderModule");
    return module;
}

float bitsToFloat(uint32_t bits)
{
    float value = 0.0f;
    static_assert(sizeof(value) == sizeof(bits));
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

bool expectedHit(uint32_t index)
{
    return (index & 3u) < 2u;
}

Validation validateResults(const RayResult* results, uint32_t rayCount)
{
    Validation out;
    constexpr float expectedT = 2.0f;
    constexpr float tolerance = 1.0e-4f;
    for (uint32_t i = 0; i < rayCount; ++i)
    {
        const bool expected = expectedHit(i);
        const bool actual = results[i].hit != 0;
        const float t = bitsToFloat(results[i].tBits);
        if (actual) ++out.hitCount;

        bool mismatch = actual != expected;
        if (expected && actual)
            mismatch = mismatch || !std::isfinite(t) || std::abs(t - expectedT) > tolerance;
        if (!expected && !actual)
            mismatch = mismatch || results[i].tBits != 0u;

        if (mismatch)
        {
            if (out.mismatchCount == 0)
            {
                out.firstMismatch = i;
                out.firstHit = results[i].hit;
                out.firstT = t;
            }
            ++out.mismatchCount;
        }
    }
    return out;
}

template <typename T>
T loadDeviceProc(Context& ctx, const char* name)
{
    auto proc = reinterpret_cast<T>(vkGetDeviceProcAddr(ctx.device, name));
    if (!proc) throw std::runtime_error(std::string("missing device proc: ") + name);
    return proc;
}

void destroyAccelerationStructure(Context& ctx, AccelerationStructure& as)
{
    if (as.handle && ctx.destroyAccelerationStructure)
        ctx.destroyAccelerationStructure(ctx.device, as.handle, nullptr);
    as.handle = VK_NULL_HANDLE;
    destroyBuffer(ctx, as.storage);
    as.address = 0;
}

} // namespace

int main(int argc, char** argv)
{
    if (argc != 5)
    {
        std::cerr << "usage: p14-vulkan-ray <ray-query.spv> <raygen.spv> <raymiss.spv> <rayhit.spv>\n";
        return 64;
    }

    Context ctx;
    Buffer vertices;
    Buffer indices;
    Buffer blasScratch;
    Buffer instances;
    Buffer tlasScratch;
    Buffer resultBuffer;
    Buffer staging;
    Buffer sbt;
    AccelerationStructure blas;
    AccelerationStructure tlas;

    VkCommandPool commandPool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkQueryPool queryPool = VK_NULL_HANDLE;
    VkDescriptorSetLayout descriptorLayout = VK_NULL_HANDLE;
    VkDescriptorPool descriptorPool = VK_NULL_HANDLE;
    VkDescriptorSet descriptorSet = VK_NULL_HANDLE;
    VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
    VkShaderModule queryShader = VK_NULL_HANDLE;
    VkShaderModule raygenShader = VK_NULL_HANDLE;
    VkShaderModule missShader = VK_NULL_HANDLE;
    VkShaderModule hitShader = VK_NULL_HANDLE;
    VkPipeline queryPipeline = VK_NULL_HANDLE;
    VkPipeline rtPipeline = VK_NULL_HANDLE;

    try
    {
        uint32_t loaderApi = VK_API_VERSION_1_0;
        const auto enumerateInstanceVersion = reinterpret_cast<PFN_vkEnumerateInstanceVersion>(
            vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkEnumerateInstanceVersion"));
        if (enumerateInstanceVersion)
            vkCheck(enumerateInstanceVersion(&loaderApi), "vkEnumerateInstanceVersion");
        if (loaderApi < VK_API_VERSION_1_2)
            throw std::runtime_error("Vulkan loader API is older than 1.2");

        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "isaac-radeon-p14-vulkan-ray";
        app.applicationVersion = 1;
        app.pEngineName = "none";
        app.engineVersion = 1;
        app.apiVersion = VK_API_VERSION_1_2;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo = &app;
        vkCheck(vkCreateInstance(&ici, nullptr, &ctx.instance), "vkCreateInstance");

        uint32_t physicalCount = 0;
        vkCheck(vkEnumeratePhysicalDevices(ctx.instance, &physicalCount, nullptr),
                "vkEnumeratePhysicalDevices(count)");
        std::vector<VkPhysicalDevice> physicals(physicalCount);
        vkCheck(vkEnumeratePhysicalDevices(ctx.instance, &physicalCount, physicals.data()),
                "vkEnumeratePhysicalDevices(list)");

        std::vector<VkPhysicalDevice> exactMatches;
        for (VkPhysicalDevice physical : physicals)
        {
            VkPhysicalDeviceProperties properties{};
            vkGetPhysicalDeviceProperties(physical, &properties);
            if (properties.vendorID == kAmdVendor && properties.deviceID == kRx7800XtDevice)
                exactMatches.push_back(physical);
        }
        if (exactMatches.size() != 1)
        {
            std::ostringstream os;
            os << "expected exactly one AMD RX 7800 XT (1002:747e), found " << exactMatches.size();
            throw std::runtime_error(os.str());
        }
        ctx.physical = exactMatches.front();
        vkGetPhysicalDeviceProperties(ctx.physical, &ctx.properties);
        vkGetPhysicalDeviceMemoryProperties(ctx.physical, &ctx.memoryProperties);

        VkPhysicalDeviceProperties2 properties2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        properties2.pNext = &ctx.rtProperties;
        vkGetPhysicalDeviceProperties2(ctx.physical, &properties2);

        uint32_t extCount = 0;
        vkCheck(vkEnumerateDeviceExtensionProperties(ctx.physical, nullptr, &extCount, nullptr),
                "vkEnumerateDeviceExtensionProperties(count)");
        std::vector<VkExtensionProperties> extProps(extCount);
        vkCheck(vkEnumerateDeviceExtensionProperties(ctx.physical, nullptr, &extCount, extProps.data()),
                "vkEnumerateDeviceExtensionProperties(list)");
        for (const auto& ext : extProps) ctx.extensions.insert(ext.extensionName);

        const std::array<const char*, 4> requiredExtensions = {
            VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
            VK_KHR_RAY_QUERY_EXTENSION_NAME,
            VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME,
            VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME,
        };
        for (const char* ext : requiredExtensions)
            if (ctx.extensions.find(ext) == ctx.extensions.end())
                throw std::runtime_error(std::string("missing required device extension: ") + ext);

        VkPhysicalDeviceBufferDeviceAddressFeatures bdaQuery{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES};
        VkPhysicalDeviceAccelerationStructureFeaturesKHR asQuery{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
        VkPhysicalDeviceRayQueryFeaturesKHR rayQuery{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
        VkPhysicalDeviceRayTracingPipelineFeaturesKHR rtQuery{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR};
        bdaQuery.pNext = &asQuery;
        asQuery.pNext = &rayQuery;
        rayQuery.pNext = &rtQuery;
        VkPhysicalDeviceFeatures2 features2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        features2.pNext = &bdaQuery;
        vkGetPhysicalDeviceFeatures2(ctx.physical, &features2);
        if (!bdaQuery.bufferDeviceAddress || !asQuery.accelerationStructure ||
            !rayQuery.rayQuery || !rtQuery.rayTracingPipeline)
            throw std::runtime_error("required Vulkan ray feature bit is false");

        uint32_t queueCount = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(ctx.physical, &queueCount, nullptr);
        std::vector<VkQueueFamilyProperties> queues(queueCount);
        vkGetPhysicalDeviceQueueFamilyProperties(ctx.physical, &queueCount, queues.data());
        uint32_t fallback = UINT32_MAX;
        for (uint32_t i = 0; i < queueCount; ++i)
        {
            if (queues[i].queueCount == 0 || (queues[i].queueFlags & VK_QUEUE_COMPUTE_BIT) == 0) continue;
            if (fallback == UINT32_MAX) fallback = i;
            if ((queues[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) != 0)
            {
                ctx.queueFamily = i;
                break;
            }
        }
        if (ctx.queueFamily == UINT32_MAX) ctx.queueFamily = fallback;
        if (ctx.queueFamily == UINT32_MAX) throw std::runtime_error("no compute-capable Vulkan queue");
        ctx.queueProperties = queues[ctx.queueFamily];
        if (ctx.queueProperties.timestampValidBits == 0)
            throw std::runtime_error("selected queue has no timestamp support");

        VkPhysicalDeviceBufferDeviceAddressFeatures bdaEnable{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES};
        VkPhysicalDeviceAccelerationStructureFeaturesKHR asEnable{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
        VkPhysicalDeviceRayQueryFeaturesKHR rayEnable{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
        VkPhysicalDeviceRayTracingPipelineFeaturesKHR rtEnable{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR};
        bdaEnable.bufferDeviceAddress = VK_TRUE;
        asEnable.accelerationStructure = VK_TRUE;
        rayEnable.rayQuery = VK_TRUE;
        rtEnable.rayTracingPipeline = VK_TRUE;
        bdaEnable.pNext = &asEnable;
        asEnable.pNext = &rayEnable;
        rayEnable.pNext = &rtEnable;

        const float priority = 1.0f;
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qci.queueFamilyIndex = ctx.queueFamily;
        qci.queueCount = 1;
        qci.pQueuePriorities = &priority;
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        dci.pNext = &bdaEnable;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = static_cast<uint32_t>(requiredExtensions.size());
        dci.ppEnabledExtensionNames = requiredExtensions.data();
        vkCheck(vkCreateDevice(ctx.physical, &dci, nullptr, &ctx.device), "vkCreateDevice");
        vkGetDeviceQueue(ctx.device, ctx.queueFamily, 0, &ctx.queue);

        ctx.createAccelerationStructure =
            loadDeviceProc<PFN_vkCreateAccelerationStructureKHR>(ctx, "vkCreateAccelerationStructureKHR");
        ctx.destroyAccelerationStructure =
            loadDeviceProc<PFN_vkDestroyAccelerationStructureKHR>(ctx, "vkDestroyAccelerationStructureKHR");
        ctx.getAccelerationStructureBuildSizes =
            loadDeviceProc<PFN_vkGetAccelerationStructureBuildSizesKHR>(ctx, "vkGetAccelerationStructureBuildSizesKHR");
        ctx.cmdBuildAccelerationStructures =
            loadDeviceProc<PFN_vkCmdBuildAccelerationStructuresKHR>(ctx, "vkCmdBuildAccelerationStructuresKHR");
        ctx.getAccelerationStructureDeviceAddress =
            loadDeviceProc<PFN_vkGetAccelerationStructureDeviceAddressKHR>(ctx, "vkGetAccelerationStructureDeviceAddressKHR");
        ctx.createRayTracingPipelines =
            loadDeviceProc<PFN_vkCreateRayTracingPipelinesKHR>(ctx, "vkCreateRayTracingPipelinesKHR");
        ctx.getRayTracingShaderGroupHandles =
            loadDeviceProc<PFN_vkGetRayTracingShaderGroupHandlesKHR>(ctx, "vkGetRayTracingShaderGroupHandlesKHR");
        ctx.cmdTraceRays = loadDeviceProc<PFN_vkCmdTraceRaysKHR>(ctx, "vkCmdTraceRaysKHR");

        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cpci.queueFamilyIndex = ctx.queueFamily;
        vkCheck(vkCreateCommandPool(ctx.device, &cpci, nullptr, &commandPool), "vkCreateCommandPool");
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cbai.commandPool = commandPool;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        vkCheck(vkAllocateCommandBuffers(ctx.device, &cbai, &cmd), "vkAllocateCommandBuffers");
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        vkCheck(vkCreateFence(ctx.device, &fci, nullptr, &fence), "vkCreateFence");

        // One deterministic triangle at z=0. Rays originate at z=2 and travel along -Z.
        const std::array<float, 9> vertexData = {
            -1.0f, -1.0f, 0.0f,
             1.0f, -1.0f, 0.0f,
             0.0f,  1.0f, 0.0f,
        };
        const std::array<uint32_t, 3> indexData = {0u, 1u, 2u};

        const VkBufferUsageFlags geometryUsage =
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
            VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        vertices = createBuffer(ctx, sizeof(vertexData), geometryUsage,
                                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                                VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                                true, true);
        indices = createBuffer(ctx, sizeof(indexData), geometryUsage,
                               VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                               VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                               true, true);
        std::memcpy(vertices.mapped, vertexData.data(), sizeof(vertexData));
        std::memcpy(indices.mapped, indexData.data(), sizeof(indexData));
        flushHost(ctx, vertices);
        flushHost(ctx, indices);

        VkAccelerationStructureGeometryTrianglesDataKHR triangles{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR};
        triangles.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
        triangles.vertexData.deviceAddress = bufferAddress(ctx, vertices.buffer);
        triangles.vertexStride = sizeof(float) * 3;
        triangles.maxVertex = 2;
        triangles.indexType = VK_INDEX_TYPE_UINT32;
        triangles.indexData.deviceAddress = bufferAddress(ctx, indices.buffer);

        VkAccelerationStructureGeometryKHR blasGeometry{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
        blasGeometry.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
        blasGeometry.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
        blasGeometry.geometry.triangles = triangles;

        VkAccelerationStructureBuildGeometryInfoKHR blasBuild{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
        blasBuild.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
        blasBuild.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
        blasBuild.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
        blasBuild.geometryCount = 1;
        blasBuild.pGeometries = &blasGeometry;
        const uint32_t primitiveCount = 1;
        VkAccelerationStructureBuildSizesInfoKHR blasSizes{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
        ctx.getAccelerationStructureBuildSizes(ctx.device,
                                               VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                                               &blasBuild,
                                               &primitiveCount,
                                               &blasSizes);

        blas.storage = createBuffer(ctx, blasSizes.accelerationStructureSize,
                                    VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
                                        VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                    false, true);
        VkAccelerationStructureCreateInfoKHR blasCreate{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
        blasCreate.buffer = blas.storage.buffer;
        blasCreate.size = blasSizes.accelerationStructureSize;
        blasCreate.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
        vkCheck(ctx.createAccelerationStructure(ctx.device, &blasCreate, nullptr, &blas.handle),
                "vkCreateAccelerationStructureKHR(BLAS)");

        blasScratch = createBuffer(ctx, blasSizes.buildScratchSize,
                                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                                   VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                   VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                   false, true);
        blasBuild.dstAccelerationStructure = blas.handle;
        blasBuild.scratchData.deviceAddress = bufferAddress(ctx, blasScratch.buffer);
        VkAccelerationStructureBuildRangeInfoKHR blasRange{};
        blasRange.primitiveCount = 1;
        const VkAccelerationStructureBuildRangeInfoKHR* blasRanges[] = {&blasRange};

        beginCommand(cmd);
        const auto blasStart = std::chrono::steady_clock::now();
        ctx.cmdBuildAccelerationStructures(cmd, 1, &blasBuild, blasRanges);
        submitAndWait(ctx, cmd, fence);
        const auto blasEnd = std::chrono::steady_clock::now();
        const double blasBuildMs =
            std::chrono::duration<double, std::milli>(blasEnd - blasStart).count();

        VkAccelerationStructureDeviceAddressInfoKHR blasAddressInfo{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
        blasAddressInfo.accelerationStructure = blas.handle;
        blas.address = ctx.getAccelerationStructureDeviceAddress(ctx.device, &blasAddressInfo);
        if (blas.address == 0) throw std::runtime_error("BLAS device address is zero");

        VkAccelerationStructureInstanceKHR instance{};
        instance.transform.matrix[0][0] = 1.0f;
        instance.transform.matrix[1][1] = 1.0f;
        instance.transform.matrix[2][2] = 1.0f;
        instance.instanceCustomIndex = 0;
        instance.mask = 0xff;
        instance.instanceShaderBindingTableRecordOffset = 0;
        instance.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
        instance.accelerationStructureReference = blas.address;

        instances = createBuffer(ctx, sizeof(instance),
                                 VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
                                     VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                                 VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                                 true, true);
        std::memcpy(instances.mapped, &instance, sizeof(instance));
        flushHost(ctx, instances);

        VkAccelerationStructureGeometryInstancesDataKHR instanceData{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR};
        instanceData.arrayOfPointers = VK_FALSE;
        instanceData.data.deviceAddress = bufferAddress(ctx, instances.buffer);
        VkAccelerationStructureGeometryKHR tlasGeometry{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
        tlasGeometry.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
        tlasGeometry.geometry.instances = instanceData;

        VkAccelerationStructureBuildGeometryInfoKHR tlasBuild{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
        tlasBuild.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
        tlasBuild.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
        tlasBuild.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
        tlasBuild.geometryCount = 1;
        tlasBuild.pGeometries = &tlasGeometry;
        VkAccelerationStructureBuildSizesInfoKHR tlasSizes{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
        ctx.getAccelerationStructureBuildSizes(ctx.device,
                                               VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                                               &tlasBuild,
                                               &primitiveCount,
                                               &tlasSizes);

        tlas.storage = createBuffer(ctx, tlasSizes.accelerationStructureSize,
                                    VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
                                        VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                    false, true);
        VkAccelerationStructureCreateInfoKHR tlasCreate{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
        tlasCreate.buffer = tlas.storage.buffer;
        tlasCreate.size = tlasSizes.accelerationStructureSize;
        tlasCreate.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
        vkCheck(ctx.createAccelerationStructure(ctx.device, &tlasCreate, nullptr, &tlas.handle),
                "vkCreateAccelerationStructureKHR(TLAS)");

        tlasScratch = createBuffer(ctx, tlasSizes.buildScratchSize,
                                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                                   VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                   VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                   false, true);
        tlasBuild.dstAccelerationStructure = tlas.handle;
        tlasBuild.scratchData.deviceAddress = bufferAddress(ctx, tlasScratch.buffer);
        VkAccelerationStructureBuildRangeInfoKHR tlasRange{};
        tlasRange.primitiveCount = 1;
        const VkAccelerationStructureBuildRangeInfoKHR* tlasRanges[] = {&tlasRange};

        beginCommand(cmd);
        const auto tlasStart = std::chrono::steady_clock::now();
        ctx.cmdBuildAccelerationStructures(cmd, 1, &tlasBuild, tlasRanges);
        submitAndWait(ctx, cmd, fence);
        const auto tlasEnd = std::chrono::steady_clock::now();
        const double tlasBuildMs =
            std::chrono::duration<double, std::milli>(tlasEnd - tlasStart).count();

        VkAccelerationStructureDeviceAddressInfoKHR tlasAddressInfo{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
        tlasAddressInfo.accelerationStructure = tlas.handle;
        tlas.address = ctx.getAccelerationStructureDeviceAddress(ctx.device, &tlasAddressInfo);
        if (tlas.address == 0) throw std::runtime_error("TLAS device address is zero");

        const VkDeviceSize maxResultBytes =
            static_cast<VkDeviceSize>(kRayCounts.back()) * sizeof(RayResult);
        resultBuffer = createBuffer(ctx, maxResultBytes,
                                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                        VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                    false, false);
        staging = createBuffer(ctx, maxResultBytes,
                               VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                               VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                               VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                               true, false);

        std::array<VkDescriptorSetLayoutBinding, 2> bindings{};
        bindings[0].binding = 0;
        bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
        bindings[0].descriptorCount = 1;
        bindings[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_RAYGEN_BIT_KHR;
        bindings[1].binding = 1;
        bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[1].descriptorCount = 1;
        bindings[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_RAYGEN_BIT_KHR;
        VkDescriptorSetLayoutCreateInfo dlci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dlci.bindingCount = static_cast<uint32_t>(bindings.size());
        dlci.pBindings = bindings.data();
        vkCheck(vkCreateDescriptorSetLayout(ctx.device, &dlci, nullptr, &descriptorLayout),
                "vkCreateDescriptorSetLayout");

        std::array<VkDescriptorPoolSize, 2> poolSizes{{
            {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1},
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
        }};
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpci.maxSets = 1;
        dpci.poolSizeCount = static_cast<uint32_t>(poolSizes.size());
        dpci.pPoolSizes = poolSizes.data();
        vkCheck(vkCreateDescriptorPool(ctx.device, &dpci, nullptr, &descriptorPool),
                "vkCreateDescriptorPool");
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dsai.descriptorPool = descriptorPool;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &descriptorLayout;
        vkCheck(vkAllocateDescriptorSets(ctx.device, &dsai, &descriptorSet),
                "vkAllocateDescriptorSets");

        VkWriteDescriptorSetAccelerationStructureKHR asWrite{
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR};
        asWrite.accelerationStructureCount = 1;
        asWrite.pAccelerationStructures = &tlas.handle;
        VkDescriptorBufferInfo resultInfo{resultBuffer.buffer, 0, maxResultBytes};
        std::array<VkWriteDescriptorSet, 2> writes{};
        writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[0].pNext = &asWrite;
        writes[0].dstSet = descriptorSet;
        writes[0].dstBinding = 0;
        writes[0].descriptorCount = 1;
        writes[0].descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
        writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[1].dstSet = descriptorSet;
        writes[1].dstBinding = 1;
        writes[1].descriptorCount = 1;
        writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[1].pBufferInfo = &resultInfo;
        vkUpdateDescriptorSets(ctx.device, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);

        VkPushConstantRange push{};
        push.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        push.offset = 0;
        push.size = sizeof(uint32_t);
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &descriptorLayout;
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &push;
        vkCheck(vkCreatePipelineLayout(ctx.device, &plci, nullptr, &pipelineLayout),
                "vkCreatePipelineLayout");

        queryShader = createShader(ctx, argv[1]);
        raygenShader = createShader(ctx, argv[2]);
        missShader = createShader(ctx, argv[3]);
        hitShader = createShader(ctx, argv[4]);

        VkPipelineShaderStageCreateInfo queryStage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        queryStage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        queryStage.module = queryShader;
        queryStage.pName = "main";
        VkComputePipelineCreateInfo queryCi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        queryCi.stage = queryStage;
        queryCi.layout = pipelineLayout;
        vkCheck(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &queryCi, nullptr, &queryPipeline),
                "vkCreateComputePipelines(ray-query)");

        std::array<VkPipelineShaderStageCreateInfo, 3> rtStages{};
        for (auto& stage : rtStages) stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        rtStages[0].stage = VK_SHADER_STAGE_RAYGEN_BIT_KHR;
        rtStages[0].module = raygenShader;
        rtStages[0].pName = "main";
        rtStages[1].stage = VK_SHADER_STAGE_MISS_BIT_KHR;
        rtStages[1].module = missShader;
        rtStages[1].pName = "main";
        rtStages[2].stage = VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR;
        rtStages[2].module = hitShader;
        rtStages[2].pName = "main";

        std::array<VkRayTracingShaderGroupCreateInfoKHR, 3> groups{};
        for (auto& group : groups)
        {
            group.sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR;
            group.generalShader = VK_SHADER_UNUSED_KHR;
            group.closestHitShader = VK_SHADER_UNUSED_KHR;
            group.anyHitShader = VK_SHADER_UNUSED_KHR;
            group.intersectionShader = VK_SHADER_UNUSED_KHR;
        }
        groups[0].type = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR;
        groups[0].generalShader = 0;
        groups[1].type = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR;
        groups[1].generalShader = 1;
        groups[2].type = VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR;
        groups[2].closestHitShader = 2;

        VkRayTracingPipelineCreateInfoKHR rtCi{
            VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR};
        rtCi.stageCount = static_cast<uint32_t>(rtStages.size());
        rtCi.pStages = rtStages.data();
        rtCi.groupCount = static_cast<uint32_t>(groups.size());
        rtCi.pGroups = groups.data();
        rtCi.maxPipelineRayRecursionDepth = 1;
        rtCi.layout = pipelineLayout;
        vkCheck(ctx.createRayTracingPipelines(ctx.device, VK_NULL_HANDLE, VK_NULL_HANDLE,
                                             1, &rtCi, nullptr, &rtPipeline),
                "vkCreateRayTracingPipelinesKHR");

        const uint32_t handleSize = ctx.rtProperties.shaderGroupHandleSize;
        const uint32_t handleAlignment = ctx.rtProperties.shaderGroupHandleAlignment;
        const uint32_t baseAlignment = ctx.rtProperties.shaderGroupBaseAlignment;
        const VkDeviceSize stride = alignUp(handleSize, handleAlignment);
        if (stride > ctx.rtProperties.maxShaderGroupStride)
            throw std::runtime_error("computed SBT stride exceeds maxShaderGroupStride");
        const VkDeviceSize raygenOffset = 0;
        const VkDeviceSize missOffset = alignUp(raygenOffset + stride, baseAlignment);
        const VkDeviceSize hitOffset = alignUp(missOffset + stride, baseAlignment);
        const VkDeviceSize sbtSize = hitOffset + stride;

        std::vector<uint8_t> handles(static_cast<size_t>(handleSize) * groups.size());
        vkCheck(ctx.getRayTracingShaderGroupHandles(ctx.device, rtPipeline, 0,
                                                   static_cast<uint32_t>(groups.size()),
                                                   handles.size(), handles.data()),
                "vkGetRayTracingShaderGroupHandlesKHR");

        sbt = createBuffer(ctx, sbtSize,
                           VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR |
                               VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                           VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                           true, true);
        auto* sbtBytes = static_cast<uint8_t*>(sbt.mapped);
        std::memset(sbtBytes, 0, static_cast<size_t>(sbtSize));
        std::memcpy(sbtBytes + raygenOffset, handles.data() + 0 * handleSize, handleSize);
        std::memcpy(sbtBytes + missOffset, handles.data() + 1 * handleSize, handleSize);
        std::memcpy(sbtBytes + hitOffset, handles.data() + 2 * handleSize, handleSize);
        flushHost(ctx, sbt);

        const VkDeviceAddress sbtBase = bufferAddress(ctx, sbt.buffer);
        VkStridedDeviceAddressRegionKHR raygenRegion{sbtBase + raygenOffset, stride, stride};
        VkStridedDeviceAddressRegionKHR missRegion{sbtBase + missOffset, stride, stride};
        VkStridedDeviceAddressRegionKHR hitRegion{sbtBase + hitOffset, stride, stride};
        VkStridedDeviceAddressRegionKHR callableRegion{};

        VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qpci.queryCount = 2;
        vkCheck(vkCreateQueryPool(ctx.device, &qpci, nullptr, &queryPool), "vkCreateQueryPool");

        auto recordQuery = [&](VkCommandBuffer command, uint32_t count)
        {
            vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, queryPipeline);
            vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_COMPUTE,
                                    pipelineLayout, 0, 1, &descriptorSet, 0, nullptr);
            vkCmdPushConstants(command, pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                               0, sizeof(count), &count);
            vkCmdDispatch(command, (count + kLocalSize - 1) / kLocalSize, 1, 1);
        };

        auto recordRt = [&](VkCommandBuffer command, uint32_t count)
        {
            vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, rtPipeline);
            vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR,
                                    pipelineLayout, 0, 1, &descriptorSet, 0, nullptr);
            ctx.cmdTraceRays(command, &raygenRegion, &missRegion, &hitRegion,
                             &callableRegion, count, 1, 1);
        };

        auto validateMode = [&](bool useQuery, uint32_t count) -> Validation
        {
            const VkDeviceSize bytes = static_cast<VkDeviceSize>(count) * sizeof(RayResult);
            beginCommand(cmd);
            vkCmdFillBuffer(cmd, resultBuffer.buffer, 0, bytes, 0);
            barrierTransferToShaders(cmd, resultBuffer.buffer, bytes);
            if (useQuery) recordQuery(cmd, count); else recordRt(cmd, count);
            barrierShadersToTransfer(cmd, resultBuffer.buffer, bytes);
            VkBufferCopy copy{0, 0, bytes};
            vkCmdCopyBuffer(cmd, resultBuffer.buffer, staging.buffer, 1, &copy);
            submitAndWait(ctx, cmd, fence);
            invalidateHost(ctx, staging);
            return validateResults(static_cast<const RayResult*>(staging.mapped), count);
        };

        auto warmupMode = [&](bool useQuery, uint32_t count)
        {
            beginCommand(cmd);
            if (useQuery) recordQuery(cmd, count); else recordRt(cmd, count);
            submitAndWait(ctx, cmd, fence);
        };

        auto benchmarkMode = [&](bool useQuery, uint32_t count) -> double
        {
            warmupMode(useQuery, count);
            double totalMs = 0.0;
            for (uint32_t iteration = 0; iteration < kBenchmarkIterations; ++iteration)
            {
                beginCommand(cmd);
                vkCmdResetQueryPool(cmd, queryPool, 0, 2);
                vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, queryPool, 0);
                if (useQuery) recordQuery(cmd, count); else recordRt(cmd, count);
                vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queryPool, 1);
                submitAndWait(ctx, cmd, fence);

                std::array<uint64_t, 2> timestamps{};
                vkCheck(vkGetQueryPoolResults(ctx.device, queryPool, 0, 2,
                                              sizeof(timestamps), timestamps.data(),
                                              sizeof(uint64_t),
                                              VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT),
                        "vkGetQueryPoolResults");
                if (timestamps[1] < timestamps[0])
                    throw std::runtime_error("timestamp wrapped unexpectedly");
                totalMs += static_cast<double>(timestamps[1] - timestamps[0]) *
                           static_cast<double>(ctx.properties.limits.timestampPeriod) / 1.0e6;
            }
            return totalMs / kBenchmarkIterations;
        };

        std::vector<BenchmarkEntry> entries;
        uint64_t totalMismatches = 0;
        for (uint32_t count : kRayCounts)
        {
            BenchmarkEntry entry;
            entry.rayCount = count;
            entry.queryValidation = validateMode(true, count);
            entry.rtValidation = validateMode(false, count);
            entry.queryMs = benchmarkMode(true, count);
            entry.rtMs = benchmarkMode(false, count);
            entry.queryRaysPerSecond = static_cast<double>(count) / (entry.queryMs / 1000.0);
            entry.rtRaysPerSecond = static_cast<double>(count) / (entry.rtMs / 1000.0);
            totalMismatches += entry.queryValidation.mismatchCount + entry.rtValidation.mismatchCount;
            entries.push_back(entry);
        }

        std::ostringstream json;
        json << std::boolalpha << std::setprecision(12);
        json << '{'
             << "\"device_name\":\"" << ctx.properties.deviceName << "\","
             << "\"vendor_id\":" << ctx.properties.vendorID << ','
             << "\"device_id\":" << ctx.properties.deviceID << ','
             << "\"loader_api\":\"" << versionString(loaderApi) << "\","
             << "\"device_api\":\"" << versionString(ctx.properties.apiVersion) << "\","
             << "\"queue_family\":" << ctx.queueFamily << ','
             << "\"queue_flags\":" << ctx.queueProperties.queueFlags << ','
             << "\"timestamp_valid_bits\":" << ctx.queueProperties.timestampValidBits << ','
             << "\"timestamp_period_ns\":" << ctx.properties.limits.timestampPeriod << ','
             << "\"buffer_device_address\":true,"
             << "\"acceleration_structure\":true,"
             << "\"ray_query\":true,"
             << "\"ray_tracing_pipeline\":true,"
             << "\"blas_address_nonzero\":" << (blas.address != 0) << ','
             << "\"tlas_address_nonzero\":" << (tlas.address != 0) << ','
             << "\"blas_build_ms\":" << blasBuildMs << ','
             << "\"tlas_build_ms\":" << tlasBuildMs << ','
             << "\"blas_bytes\":" << blasSizes.accelerationStructureSize << ','
             << "\"tlas_bytes\":" << tlasSizes.accelerationStructureSize << ','
             << "\"shader_group_handle_size\":" << handleSize << ','
             << "\"shader_group_handle_alignment\":" << handleAlignment << ','
             << "\"shader_group_base_alignment\":" << baseAlignment << ','
             << "\"benchmark_iterations\":" << kBenchmarkIterations << ','
             << "\"cpu_oracle\":\"analytic_single_triangle\","
             << "\"total_mismatch_count\":" << totalMismatches << ','
             << "\"benchmarks\":[";
        for (size_t i = 0; i < entries.size(); ++i)
        {
            if (i) json << ',';
            const auto& e = entries[i];
            json << '{'
                 << "\"ray_count\":" << e.rayCount << ','
                 << "\"expected_hits\":" << ((e.rayCount / 4u) * 2u + std::min(e.rayCount % 4u, 2u)) << ','
                 << "\"query_hits\":" << e.queryValidation.hitCount << ','
                 << "\"query_mismatch_count\":" << e.queryValidation.mismatchCount << ','
                 << "\"query_ms\":" << e.queryMs << ','
                 << "\"query_rays_per_second\":" << e.queryRaysPerSecond << ','
                 << "\"rt_hits\":" << e.rtValidation.hitCount << ','
                 << "\"rt_mismatch_count\":" << e.rtValidation.mismatchCount << ','
                 << "\"rt_ms\":" << e.rtMs << ','
                 << "\"rt_rays_per_second\":" << e.rtRaysPerSecond
                 << '}';
        }
        json << "]}";
        std::cout << "P14_VULKAN_RAY=" << json.str() << '\n';

        if (queryPool) vkDestroyQueryPool(ctx.device, queryPool, nullptr);
        if (rtPipeline) vkDestroyPipeline(ctx.device, rtPipeline, nullptr);
        if (queryPipeline) vkDestroyPipeline(ctx.device, queryPipeline, nullptr);
        if (hitShader) vkDestroyShaderModule(ctx.device, hitShader, nullptr);
        if (missShader) vkDestroyShaderModule(ctx.device, missShader, nullptr);
        if (raygenShader) vkDestroyShaderModule(ctx.device, raygenShader, nullptr);
        if (queryShader) vkDestroyShaderModule(ctx.device, queryShader, nullptr);
        if (pipelineLayout) vkDestroyPipelineLayout(ctx.device, pipelineLayout, nullptr);
        if (descriptorPool) vkDestroyDescriptorPool(ctx.device, descriptorPool, nullptr);
        if (descriptorLayout) vkDestroyDescriptorSetLayout(ctx.device, descriptorLayout, nullptr);
        destroyBuffer(ctx, sbt);
        destroyBuffer(ctx, staging);
        destroyBuffer(ctx, resultBuffer);
        destroyBuffer(ctx, tlasScratch);
        destroyBuffer(ctx, instances);
        destroyAccelerationStructure(ctx, tlas);
        destroyBuffer(ctx, blasScratch);
        destroyAccelerationStructure(ctx, blas);
        destroyBuffer(ctx, indices);
        destroyBuffer(ctx, vertices);
        if (fence) vkDestroyFence(ctx.device, fence, nullptr);
        if (commandPool) vkDestroyCommandPool(ctx.device, commandPool, nullptr);
        vkDestroyDevice(ctx.device, nullptr);
        vkDestroyInstance(ctx.instance, nullptr);
        return totalMismatches == 0 ? 0 : 3;
    }
    catch (const std::exception& e)
    {
        std::cerr << "P14_VULKAN_RAY_ERROR=" << e.what() << '\n';
        if (ctx.device)
        {
            vkDeviceWaitIdle(ctx.device);
            if (queryPool) vkDestroyQueryPool(ctx.device, queryPool, nullptr);
            if (rtPipeline) vkDestroyPipeline(ctx.device, rtPipeline, nullptr);
            if (queryPipeline) vkDestroyPipeline(ctx.device, queryPipeline, nullptr);
            if (hitShader) vkDestroyShaderModule(ctx.device, hitShader, nullptr);
            if (missShader) vkDestroyShaderModule(ctx.device, missShader, nullptr);
            if (raygenShader) vkDestroyShaderModule(ctx.device, raygenShader, nullptr);
            if (queryShader) vkDestroyShaderModule(ctx.device, queryShader, nullptr);
            if (pipelineLayout) vkDestroyPipelineLayout(ctx.device, pipelineLayout, nullptr);
            if (descriptorPool) vkDestroyDescriptorPool(ctx.device, descriptorPool, nullptr);
            if (descriptorLayout) vkDestroyDescriptorSetLayout(ctx.device, descriptorLayout, nullptr);
            destroyBuffer(ctx, sbt);
            destroyBuffer(ctx, staging);
            destroyBuffer(ctx, resultBuffer);
            destroyBuffer(ctx, tlasScratch);
            destroyBuffer(ctx, instances);
            destroyAccelerationStructure(ctx, tlas);
            destroyBuffer(ctx, blasScratch);
            destroyAccelerationStructure(ctx, blas);
            destroyBuffer(ctx, indices);
            destroyBuffer(ctx, vertices);
            if (fence) vkDestroyFence(ctx.device, fence, nullptr);
            if (commandPool) vkDestroyCommandPool(ctx.device, commandPool, nullptr);
            vkDestroyDevice(ctx.device, nullptr);
        }
        if (ctx.instance) vkDestroyInstance(ctx.instance, nullptr);
        return 1;
    }
}
