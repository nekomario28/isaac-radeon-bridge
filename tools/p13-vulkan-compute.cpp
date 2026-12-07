#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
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
constexpr uint32_t kElementCount = 1024u * 1024u;
constexpr uint32_t kGpuResidentIterations = 256;
constexpr uint32_t kLatencyIterations = 200;
constexpr uint32_t kRoundTripIterations = 20;
constexpr uint32_t kLcgMul = 1664525u;
constexpr uint32_t kLcgAdd = 1013904223u;

void vkCheck(VkResult result, const char* what)
{
    if (result != VK_SUCCESS)
    {
        std::ostringstream os;
        os << what << " failed with VkResult " << static_cast<int>(result);
        throw std::runtime_error(os.str());
    }
}

std::string jsonEscape(const std::string& value)
{
    std::ostringstream out;
    for (unsigned char c : value)
    {
        switch (c)
        {
        case '\\': out << "\\\\"; break;
        case '"': out << "\\\""; break;
        case '\n': out << "\\n"; break;
        case '\r': out << "\\r"; break;
        case '\t': out << "\\t"; break;
        default:
            if (c < 0x20)
                out << "\\u" << std::hex << std::setw(4) << std::setfill('0') << static_cast<int>(c) << std::dec;
            else
                out << static_cast<char>(c);
        }
    }
    return out.str();
}

std::string versionString(uint32_t version)
{
    std::ostringstream out;
    out << VK_VERSION_MAJOR(version) << '.' << VK_VERSION_MINOR(version) << '.' << VK_VERSION_PATCH(version);
    return out.str();
}

// Build a minimal SPIR-V 1.3 compute module without depending on glslc,
// shaderc, glslang, or SPIRV-Tools on the runner. Semantically this is:
//   x[i] = x[i] * 1664525u + 1013904223u
// for gl_GlobalInvocationID.x.
std::vector<uint32_t> buildComputeSpirv()
{
    std::vector<uint32_t> w = {
        0x07230203u, // MagicNumber
        0x00010300u, // SPIR-V 1.3
        0u,          // generator
        23u,         // bound: ids are 1..22
        0u,          // schema
    };

    auto emit = [&w](uint16_t opcode, std::initializer_list<uint32_t> operands)
    {
        const uint32_t wordCount = static_cast<uint32_t>(operands.size()) + 1u;
        w.push_back((wordCount << 16u) | opcode);
        w.insert(w.end(), operands.begin(), operands.end());
    };

    // Khronos SPIR-V enumerants used here:
    // Shader=1, GLCompute=5, Logical=0, GLSL450=1, LocalSize=17,
    // Input=1, StorageBuffer=12, BuiltIn=11, GlobalInvocationId=28,
    // Block=2, ArrayStride=6, Binding=33, DescriptorSet=34, Offset=35.
    emit(17, {1});                                  // OpCapability Shader
    emit(14, {0, 1});                               // OpMemoryModel Logical GLSL450
    emit(15, {5, 15, 0x6e69616du, 0u, 6});          // OpEntryPoint GLCompute %15 "main" %6
    emit(16, {15, 17, kLocalSize, 1, 1});            // OpExecutionMode %15 LocalSize 256 1 1
    emit(71, {6, 11, 28});                           // OpDecorate %6 BuiltIn GlobalInvocationId
    emit(71, {7, 6, 4});                             // OpDecorate %7 ArrayStride 4
    emit(72, {8, 0, 35, 0});                         // OpMemberDecorate %8 0 Offset 0
    emit(71, {8, 2});                                // OpDecorate %8 Block
    emit(71, {10, 34, 0});                           // OpDecorate %10 DescriptorSet 0
    emit(71, {10, 33, 0});                           // OpDecorate %10 Binding 0

    emit(19, {1});                                   // %1 = OpTypeVoid
    emit(33, {2, 1});                                // %2 = OpTypeFunction %1
    emit(21, {3, 32, 0});                            // %3 = OpTypeInt 32 0
    emit(23, {4, 3, 3});                             // %4 = OpTypeVector %3 3
    emit(32, {5, 1, 4});                             // %5 = OpTypePointer Input %4
    emit(59, {5, 6, 1});                             // %6 = OpVariable %5 Input
    emit(29, {7, 3});                                // %7 = OpTypeRuntimeArray %3
    emit(30, {8, 7});                                // %8 = OpTypeStruct %7
    emit(32, {9, 12, 8});                            // %9 = OpTypePointer StorageBuffer %8
    emit(59, {9, 10, 12});                           // %10 = OpVariable %9 StorageBuffer
    emit(32, {11, 12, 3});                           // %11 = OpTypePointer StorageBuffer %3
    emit(43, {3, 12, 0});                            // %12 = OpConstant %3 0
    emit(43, {3, 13, kLcgMul});                      // %13 = OpConstant %3 kLcgMul
    emit(43, {3, 14, kLcgAdd});                      // %14 = OpConstant %3 kLcgAdd

    emit(54, {1, 15, 0, 2});                         // %15 = OpFunction %1 None %2
    emit(248, {16});                                 // %16 = OpLabel
    emit(61, {4, 17, 6});                            // %17 = OpLoad %4 %6
    emit(81, {3, 18, 17, 0});                        // %18 = OpCompositeExtract %3 %17 0
    emit(65, {11, 19, 10, 12, 18});                  // %19 = OpAccessChain %11 %10 %12 %18
    emit(61, {3, 20, 19});                           // %20 = OpLoad %3 %19
    emit(132, {3, 21, 20, 13});                      // %21 = OpIMul %3 %20 %13
    emit(128, {3, 22, 21, 14});                      // %22 = OpIAdd %3 %21 %14
    emit(62, {19, 22});                              // OpStore %19 %22
    emit(253, {});                                   // OpReturn
    emit(56, {});                                    // OpFunctionEnd
    return w;
}

uint32_t lcg(uint32_t value)
{
    return value * kLcgMul + kLcgAdd;
}

struct Buffer
{
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    void* mapped = nullptr;
    VkMemoryPropertyFlags properties = 0;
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
    VkPhysicalDeviceSubgroupProperties subgroup{};
    VkPhysicalDeviceVulkan12Features vulkan12{};
    std::set<std::string> extensions;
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
        if ((bits & (1u << i)) == 0)
            continue;
        const VkMemoryPropertyFlags flags = ctx.memoryProperties.memoryTypes[i].propertyFlags;
        if ((flags & required) != required)
            continue;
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
                    bool map)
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

    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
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
    if (buffer.mapped)
        vkUnmapMemory(ctx.device, buffer.memory);
    if (buffer.buffer)
        vkDestroyBuffer(ctx.device, buffer.buffer, nullptr);
    if (buffer.memory)
        vkFreeMemory(ctx.device, buffer.memory, nullptr);
    buffer = {};
}

void flushHost(Context& ctx, const Buffer& buffer)
{
    if ((buffer.properties & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0)
        return;
    VkMappedMemoryRange range{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
    range.memory = buffer.memory;
    range.offset = 0;
    range.size = VK_WHOLE_SIZE;
    vkCheck(vkFlushMappedMemoryRanges(ctx.device, 1, &range), "vkFlushMappedMemoryRanges");
}

void invalidateHost(Context& ctx, const Buffer& buffer)
{
    if ((buffer.properties & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0)
        return;
    VkMappedMemoryRange range{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
    range.memory = buffer.memory;
    range.offset = 0;
    range.size = VK_WHOLE_SIZE;
    vkCheck(vkInvalidateMappedMemoryRanges(ctx.device, 1, &range), "vkInvalidateMappedMemoryRanges");
}

bool hasExtension(const Context& ctx, const char* name)
{
    return ctx.extensions.find(name) != ctx.extensions.end();
}

void beginCommand(VkCommandBuffer cmd)
{
    vkCheck(vkResetCommandBuffer(cmd, 0), "vkResetCommandBuffer");
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    // Keep recordings reusable: the latency benchmark intentionally submits
    // the same completed command buffer many times before it is reset.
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

void barrierTransferToCompute(VkCommandBuffer cmd, VkBuffer buffer, VkDeviceSize size)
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
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 0, nullptr, 1, &barrier, 0, nullptr);
}

void barrierComputeToCompute(VkCommandBuffer cmd, VkBuffer buffer, VkDeviceSize size)
{
    VkBufferMemoryBarrier barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.buffer = buffer;
    barrier.offset = 0;
    barrier.size = size;
    vkCmdPipelineBarrier(cmd,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 0, nullptr, 1, &barrier, 0, nullptr);
}

void barrierComputeToTransfer(VkCommandBuffer cmd, VkBuffer buffer, VkDeviceSize size)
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
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 0, nullptr, 1, &barrier, 0, nullptr);
}

} // namespace

int main()
{
    Context ctx;
    Buffer staging;
    Buffer deviceBuffer;
    VkCommandPool commandPool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkDescriptorSetLayout descriptorLayout = VK_NULL_HANDLE;
    VkDescriptorPool descriptorPool = VK_NULL_HANDLE;
    VkDescriptorSet descriptorSet = VK_NULL_HANDLE;
    VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
    VkShaderModule shader = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkQueryPool queryPool = VK_NULL_HANDLE;

    try
    {
        uint32_t loaderApi = VK_API_VERSION_1_0;
        const auto enumerateInstanceVersion = reinterpret_cast<PFN_vkEnumerateInstanceVersion>(
            vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkEnumerateInstanceVersion"));
        if (enumerateInstanceVersion)
            vkCheck(enumerateInstanceVersion(&loaderApi), "vkEnumerateInstanceVersion");
        if (loaderApi < VK_API_VERSION_1_2)
            throw std::runtime_error("Vulkan loader API is older than 1.2");

        const uint32_t requestedApi = std::min(loaderApi, VK_API_VERSION_1_2);
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "isaac-radeon-p13-vulkan-compute";
        app.applicationVersion = 1;
        app.pEngineName = "none";
        app.engineVersion = 1;
        app.apiVersion = requestedApi;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo = &app;
        vkCheck(vkCreateInstance(&ici, nullptr, &ctx.instance), "vkCreateInstance");

        uint32_t physicalCount = 0;
        vkCheck(vkEnumeratePhysicalDevices(ctx.instance, &physicalCount, nullptr), "vkEnumeratePhysicalDevices(count)");
        std::vector<VkPhysicalDevice> physicals(physicalCount);
        vkCheck(vkEnumeratePhysicalDevices(ctx.instance, &physicalCount, physicals.data()), "vkEnumeratePhysicalDevices(list)");

        std::vector<VkPhysicalDevice> exactMatches;
        for (VkPhysicalDevice physical : physicals)
        {
            VkPhysicalDeviceProperties p{};
            vkGetPhysicalDeviceProperties(physical, &p);
            if (p.vendorID == kAmdVendor && p.deviceID == kRx7800XtDevice)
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

        ctx.subgroup = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
        VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        p2.pNext = &ctx.subgroup;
        vkGetPhysicalDeviceProperties2(ctx.physical, &p2);

        ctx.vulkan12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
        VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        f2.pNext = &ctx.vulkan12;
        vkGetPhysicalDeviceFeatures2(ctx.physical, &f2);

        uint32_t extCount = 0;
        vkCheck(vkEnumerateDeviceExtensionProperties(ctx.physical, nullptr, &extCount, nullptr),
                "vkEnumerateDeviceExtensionProperties(count)");
        std::vector<VkExtensionProperties> exts(extCount);
        vkCheck(vkEnumerateDeviceExtensionProperties(ctx.physical, nullptr, &extCount, exts.data()),
                "vkEnumerateDeviceExtensionProperties(list)");
        for (const auto& ext : exts)
            ctx.extensions.insert(ext.extensionName);

        uint32_t queueCount = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(ctx.physical, &queueCount, nullptr);
        std::vector<VkQueueFamilyProperties> queues(queueCount);
        vkGetPhysicalDeviceQueueFamilyProperties(ctx.physical, &queueCount, queues.data());
        uint32_t fallbackQueue = UINT32_MAX;
        for (uint32_t i = 0; i < queueCount; ++i)
        {
            if ((queues[i].queueFlags & VK_QUEUE_COMPUTE_BIT) == 0 || queues[i].queueCount == 0)
                continue;
            if (fallbackQueue == UINT32_MAX)
                fallbackQueue = i;
            if ((queues[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) == 0)
            {
                ctx.queueFamily = i;
                break;
            }
        }
        if (ctx.queueFamily == UINT32_MAX)
            ctx.queueFamily = fallbackQueue;
        if (ctx.queueFamily == UINT32_MAX)
            throw std::runtime_error("no Vulkan compute-capable queue family");
        ctx.queueProperties = queues[ctx.queueFamily];

        const float priority = 1.0f;
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qci.queueFamilyIndex = ctx.queueFamily;
        qci.queueCount = 1;
        qci.pQueuePriorities = &priority;
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        vkCheck(vkCreateDevice(ctx.physical, &dci, nullptr, &ctx.device), "vkCreateDevice");
        vkGetDeviceQueue(ctx.device, ctx.queueFamily, 0, &ctx.queue);

        const VkDeviceSize bytes = static_cast<VkDeviceSize>(kElementCount) * sizeof(uint32_t);
        staging = createBuffer(ctx,
                               bytes,
                               VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                               VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                               VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                               true);
        deviceBuffer = createBuffer(ctx,
                                    bytes,
                                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                    false);

        VkDescriptorSetLayoutBinding binding{};
        binding.binding = 0;
        binding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        binding.descriptorCount = 1;
        binding.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        VkDescriptorSetLayoutCreateInfo dlci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dlci.bindingCount = 1;
        dlci.pBindings = &binding;
        vkCheck(vkCreateDescriptorSetLayout(ctx.device, &dlci, nullptr, &descriptorLayout),
                "vkCreateDescriptorSetLayout");

        VkDescriptorPoolSize poolSize{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpci.maxSets = 1;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes = &poolSize;
        vkCheck(vkCreateDescriptorPool(ctx.device, &dpci, nullptr, &descriptorPool), "vkCreateDescriptorPool");
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dsai.descriptorPool = descriptorPool;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &descriptorLayout;
        vkCheck(vkAllocateDescriptorSets(ctx.device, &dsai, &descriptorSet), "vkAllocateDescriptorSets");
        VkDescriptorBufferInfo dbi{deviceBuffer.buffer, 0, bytes};
        VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        write.dstSet = descriptorSet;
        write.dstBinding = 0;
        write.descriptorCount = 1;
        write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        write.pBufferInfo = &dbi;
        vkUpdateDescriptorSets(ctx.device, 1, &write, 0, nullptr);

        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &descriptorLayout;
        vkCheck(vkCreatePipelineLayout(ctx.device, &plci, nullptr, &pipelineLayout), "vkCreatePipelineLayout");

        const std::vector<uint32_t> spirv = buildComputeSpirv();
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smci.codeSize = spirv.size() * sizeof(uint32_t);
        smci.pCode = spirv.data();
        vkCheck(vkCreateShaderModule(ctx.device, &smci, nullptr, &shader), "vkCreateShaderModule");
        VkPipelineShaderStageCreateInfo stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        stage.module = shader;
        stage.pName = "main";
        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpci.stage = stage;
        cpci.layout = pipelineLayout;
        vkCheck(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipeline),
                "vkCreateComputePipelines");

        VkCommandPoolCreateInfo commandPoolInfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        commandPoolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        commandPoolInfo.queueFamilyIndex = ctx.queueFamily;
        vkCheck(vkCreateCommandPool(ctx.device, &commandPoolInfo, nullptr, &commandPool), "vkCreateCommandPool");
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cbai.commandPool = commandPool;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        vkCheck(vkAllocateCommandBuffers(ctx.device, &cbai, &cmd), "vkAllocateCommandBuffers");
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        vkCheck(vkCreateFence(ctx.device, &fci, nullptr, &fence), "vkCreateFence");

        if (ctx.queueProperties.timestampValidBits > 0)
        {
            VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
            qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
            qpci.queryCount = 2;
            vkCheck(vkCreateQueryPool(ctx.device, &qpci, nullptr, &queryPool), "vkCreateQueryPool");
        }

        auto* mapped = static_cast<uint32_t*>(staging.mapped);
        std::vector<uint32_t> initial(kElementCount);
        for (uint32_t i = 0; i < kElementCount; ++i)
            initial[i] = i ^ 0x9e3779b9u;
        std::memcpy(mapped, initial.data(), static_cast<size_t>(bytes));
        flushHost(ctx, staging);

        // Correctness gate: one H2D copy, one real compute dispatch, one D2H copy.
        beginCommand(cmd);
        VkBufferCopy fullCopy{0, 0, bytes};
        vkCmdCopyBuffer(cmd, staging.buffer, deviceBuffer.buffer, 1, &fullCopy);
        barrierTransferToCompute(cmd, deviceBuffer.buffer, bytes);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineLayout, 0, 1, &descriptorSet, 0, nullptr);
        vkCmdDispatch(cmd, kElementCount / kLocalSize, 1, 1);
        barrierComputeToTransfer(cmd, deviceBuffer.buffer, bytes);
        vkCmdCopyBuffer(cmd, deviceBuffer.buffer, staging.buffer, 1, &fullCopy);
        submitAndWait(ctx, cmd, fence);
        invalidateHost(ctx, staging);

        uint64_t mismatchCount = 0;
        uint32_t firstMismatchIndex = UINT32_MAX;
        uint32_t firstActual = 0;
        uint32_t firstExpected = 0;
        for (uint32_t i = 0; i < kElementCount; ++i)
        {
            const uint32_t expected = lcg(initial[i]);
            if (mapped[i] != expected)
            {
                if (mismatchCount == 0)
                {
                    firstMismatchIndex = i;
                    firstActual = mapped[i];
                    firstExpected = expected;
                }
                ++mismatchCount;
            }
        }

        // GPU-resident throughput. Transfers occur only once at the beginning and
        // once at the end; timestamp queries bracket only compute dispatches.
        std::memcpy(mapped, initial.data(), static_cast<size_t>(bytes));
        flushHost(ctx, staging);
        beginCommand(cmd);
        vkCmdCopyBuffer(cmd, staging.buffer, deviceBuffer.buffer, 1, &fullCopy);
        barrierTransferToCompute(cmd, deviceBuffer.buffer, bytes);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineLayout, 0, 1, &descriptorSet, 0, nullptr);
        if (queryPool)
        {
            vkCmdResetQueryPool(cmd, queryPool, 0, 2);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, queryPool, 0);
        }
        for (uint32_t iteration = 0; iteration < kGpuResidentIterations; ++iteration)
        {
            vkCmdDispatch(cmd, kElementCount / kLocalSize, 1, 1);
            if (iteration + 1 < kGpuResidentIterations)
                barrierComputeToCompute(cmd, deviceBuffer.buffer, bytes);
        }
        if (queryPool)
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queryPool, 1);
        barrierComputeToTransfer(cmd, deviceBuffer.buffer, bytes);
        vkCmdCopyBuffer(cmd, deviceBuffer.buffer, staging.buffer, 1, &fullCopy);
        const auto gpuResidentCpuStart = std::chrono::steady_clock::now();
        submitAndWait(ctx, cmd, fence);
        const auto gpuResidentCpuEnd = std::chrono::steady_clock::now();
        invalidateHost(ctx, staging);

        double gpuComputeMs = 0.0;
        if (queryPool)
        {
            std::array<uint64_t, 2> timestamps{};
            vkCheck(vkGetQueryPoolResults(ctx.device,
                                          queryPool,
                                          0,
                                          2,
                                          sizeof(timestamps),
                                          timestamps.data(),
                                          sizeof(uint64_t),
                                          VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT),
                    "vkGetQueryPoolResults");
            if (timestamps[1] >= timestamps[0])
                gpuComputeMs = static_cast<double>(timestamps[1] - timestamps[0]) *
                               static_cast<double>(ctx.properties.limits.timestampPeriod) / 1.0e6;
        }
        const double gpuResidentCpuMs =
            std::chrono::duration<double, std::milli>(gpuResidentCpuEnd - gpuResidentCpuStart).count();
        const double computeSeconds = gpuComputeMs > 0.0 ? gpuComputeMs / 1000.0 : gpuResidentCpuMs / 1000.0;
        const double totalElements = static_cast<double>(kElementCount) * kGpuResidentIterations;
        const double elementsPerSecond = totalElements / computeSeconds;
        const double effectiveGbps = totalElements * 8.0 / computeSeconds / 1.0e9; // one uint32 read + one write

        // Submit+fence latency for one 256-thread dispatch. This intentionally
        // measures host submission overhead as well as the tiny dispatch.
        beginCommand(cmd);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineLayout, 0, 1, &descriptorSet, 0, nullptr);
        vkCmdDispatch(cmd, 1, 1, 1);
        barrierComputeToCompute(cmd, deviceBuffer.buffer, bytes);
        vkCheck(vkEndCommandBuffer(cmd), "vkEndCommandBuffer(latency)");
        double latencyUsTotal = 0.0;
        for (uint32_t i = 0; i < kLatencyIterations; ++i)
        {
            vkCheck(vkResetFences(ctx.device, 1, &fence), "vkResetFences(latency)");
            VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            submit.commandBufferCount = 1;
            submit.pCommandBuffers = &cmd;
            const auto start = std::chrono::steady_clock::now();
            vkCheck(vkQueueSubmit(ctx.queue, 1, &submit, fence), "vkQueueSubmit(latency)");
            vkCheck(vkWaitForFences(ctx.device, 1, &fence, VK_TRUE, UINT64_MAX), "vkWaitForFences(latency)");
            const auto end = std::chrono::steady_clock::now();
            latencyUsTotal += std::chrono::duration<double, std::micro>(end - start).count();
        }
        const double submitWaitDispatchUs = latencyUsTotal / kLatencyIterations;

        // Roundtrip benchmark: staging->VRAM, dispatch, VRAM->staging per iteration.
        double roundTripUsTotal = 0.0;
        for (uint32_t iteration = 0; iteration < kRoundTripIterations; ++iteration)
        {
            std::memcpy(mapped, initial.data(), static_cast<size_t>(bytes));
            flushHost(ctx, staging);
            beginCommand(cmd);
            vkCmdCopyBuffer(cmd, staging.buffer, deviceBuffer.buffer, 1, &fullCopy);
            barrierTransferToCompute(cmd, deviceBuffer.buffer, bytes);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
            vkCmdBindDescriptorSets(cmd,
                                    VK_PIPELINE_BIND_POINT_COMPUTE,
                                    pipelineLayout,
                                    0,
                                    1,
                                    &descriptorSet,
                                    0,
                                    nullptr);
            vkCmdDispatch(cmd, kElementCount / kLocalSize, 1, 1);
            barrierComputeToTransfer(cmd, deviceBuffer.buffer, bytes);
            vkCmdCopyBuffer(cmd, deviceBuffer.buffer, staging.buffer, 1, &fullCopy);
            const auto start = std::chrono::steady_clock::now();
            submitAndWait(ctx, cmd, fence);
            const auto end = std::chrono::steady_clock::now();
            invalidateHost(ctx, staging);
            roundTripUsTotal += std::chrono::duration<double, std::micro>(end - start).count();
        }
        const double roundTripUs = roundTripUsTotal / kRoundTripIterations;
        const double roundTripGbps = (static_cast<double>(bytes) * 2.0) / (roundTripUs / 1.0e6) / 1.0e9;

        const bool computeOnlyQueue =
            (ctx.queueProperties.queueFlags & VK_QUEUE_COMPUTE_BIT) != 0 &&
            (ctx.queueProperties.queueFlags & VK_QUEUE_GRAPHICS_BIT) == 0;
        const bool deviceLocalActuallyLocal =
            (deviceBuffer.properties & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;

        std::ostringstream json;
        json << std::boolalpha << std::setprecision(12);
        json << '{'
             << "\"device_name\":\"" << jsonEscape(ctx.properties.deviceName) << "\"," 
             << "\"vendor_id\":" << ctx.properties.vendorID << ','
             << "\"device_id\":" << ctx.properties.deviceID << ','
             << "\"device_type\":" << static_cast<uint32_t>(ctx.properties.deviceType) << ','
             << "\"loader_api\":\"" << versionString(loaderApi) << "\"," 
             << "\"device_api\":\"" << versionString(ctx.properties.apiVersion) << "\"," 
             << "\"driver_version_raw\":" << ctx.properties.driverVersion << ','
             << "\"queue_family\":" << ctx.queueFamily << ','
             << "\"queue_flags\":" << ctx.queueProperties.queueFlags << ','
             << "\"compute_only_queue\":" << computeOnlyQueue << ','
             << "\"timestamp_valid_bits\":" << ctx.queueProperties.timestampValidBits << ','
             << "\"timestamp_period_ns\":" << ctx.properties.limits.timestampPeriod << ','
             << "\"subgroup_size\":" << ctx.subgroup.subgroupSize << ','
             << "\"subgroup_supported_stages\":" << ctx.subgroup.supportedStages << ','
             << "\"subgroup_supported_operations\":" << ctx.subgroup.supportedOperations << ','
             << "\"buffer_device_address\":" << (ctx.vulkan12.bufferDeviceAddress == VK_TRUE) << ','
             << "\"timeline_semaphore\":" << (ctx.vulkan12.timelineSemaphore == VK_TRUE) << ','
             << "\"external_memory_fd\":" << hasExtension(ctx, VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME) << ','
             << "\"external_semaphore_fd\":" << hasExtension(ctx, VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME) << ','
             << "\"acceleration_structure\":" << hasExtension(ctx, VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME) << ','
             << "\"ray_query\":" << hasExtension(ctx, VK_KHR_RAY_QUERY_EXTENSION_NAME) << ','
             << "\"ray_tracing_pipeline\":" << hasExtension(ctx, VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME) << ','
             << "\"device_local_memory\":" << deviceLocalActuallyLocal << ','
             << "\"staging_host_coherent\":"
             << ((staging.properties & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0) << ','
             << "\"spirv_version\":\"1.3\"," 
             << "\"shader_word_count\":" << spirv.size() << ','
             << "\"element_count\":" << kElementCount << ','
             << "\"local_size\":" << kLocalSize << ','
             << "\"mismatch_count\":" << mismatchCount << ','
             << "\"first_mismatch_index\":"
             << (firstMismatchIndex == UINT32_MAX ? -1 : static_cast<int64_t>(firstMismatchIndex)) << ','
             << "\"first_actual\":" << firstActual << ','
             << "\"first_expected\":" << firstExpected << ','
             << "\"gpu_resident_iterations\":" << kGpuResidentIterations << ','
             << "\"gpu_compute_ms\":" << gpuComputeMs << ','
             << "\"gpu_resident_submit_ms\":" << gpuResidentCpuMs << ','
             << "\"elements_per_second\":" << elementsPerSecond << ','
             << "\"effective_gbps\":" << effectiveGbps << ','
             << "\"submit_wait_dispatch_us\":" << submitWaitDispatchUs << ','
             << "\"latency_iterations\":" << kLatencyIterations << ','
             << "\"roundtrip_us\":" << roundTripUs << ','
             << "\"roundtrip_effective_gbps\":" << roundTripGbps << ','
             << "\"roundtrip_iterations\":" << kRoundTripIterations
             << '}';
        std::cout << "P13_VULKAN_COMPUTE=" << json.str() << '\n';

        if (queryPool)
            vkDestroyQueryPool(ctx.device, queryPool, nullptr);
        vkDestroyFence(ctx.device, fence, nullptr);
        vkDestroyCommandPool(ctx.device, commandPool, nullptr);
        vkDestroyPipeline(ctx.device, pipeline, nullptr);
        vkDestroyShaderModule(ctx.device, shader, nullptr);
        vkDestroyPipelineLayout(ctx.device, pipelineLayout, nullptr);
        vkDestroyDescriptorPool(ctx.device, descriptorPool, nullptr);
        vkDestroyDescriptorSetLayout(ctx.device, descriptorLayout, nullptr);
        destroyBuffer(ctx, deviceBuffer);
        destroyBuffer(ctx, staging);
        vkDestroyDevice(ctx.device, nullptr);
        vkDestroyInstance(ctx.instance, nullptr);
        return mismatchCount == 0 ? 0 : 3;
    }
    catch (const std::exception& e)
    {
        std::cerr << "P13_VULKAN_COMPUTE_ERROR=" << e.what() << '\n';
        if (ctx.device != VK_NULL_HANDLE)
            vkDeviceWaitIdle(ctx.device);
        if (queryPool && ctx.device)
            vkDestroyQueryPool(ctx.device, queryPool, nullptr);
        if (fence && ctx.device)
            vkDestroyFence(ctx.device, fence, nullptr);
        if (commandPool && ctx.device)
            vkDestroyCommandPool(ctx.device, commandPool, nullptr);
        if (pipeline && ctx.device)
            vkDestroyPipeline(ctx.device, pipeline, nullptr);
        if (shader && ctx.device)
            vkDestroyShaderModule(ctx.device, shader, nullptr);
        if (pipelineLayout && ctx.device)
            vkDestroyPipelineLayout(ctx.device, pipelineLayout, nullptr);
        if (descriptorPool && ctx.device)
            vkDestroyDescriptorPool(ctx.device, descriptorPool, nullptr);
        if (descriptorLayout && ctx.device)
            vkDestroyDescriptorSetLayout(ctx.device, descriptorLayout, nullptr);
        if (ctx.device)
        {
            destroyBuffer(ctx, deviceBuffer);
            destroyBuffer(ctx, staging);
            vkDestroyDevice(ctx.device, nullptr);
        }
        if (ctx.instance)
            vkDestroyInstance(ctx.instance, nullptr);
        return 1;
    }
}
