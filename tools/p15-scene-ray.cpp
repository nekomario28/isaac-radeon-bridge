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
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kAmdVendor = 0x1002;
constexpr uint32_t kRx7800XtDevice = 0x747e;
constexpr uint32_t kLocalSize = 256;
constexpr uint32_t kMeshCount = 8;
constexpr uint32_t kInstanceColumns = 12;
constexpr uint32_t kInstanceRows = 8;
constexpr uint32_t kInstanceCount = kInstanceColumns * kInstanceRows;
constexpr uint32_t kFaceSubdivisions = 12;
constexpr uint32_t kBenchmarkIterations = 8;
constexpr std::array<uint32_t, 2> kRayCounts = {100000u, 1000000u};
constexpr float kPi = 3.14159265358979323846f;

void vkCheck(VkResult result, const char* what)
{
    if (result != VK_SUCCESS) {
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

struct Vec3 { float x, y, z; };

Vec3 operator+(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
Vec3 operator-(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
Vec3 operator*(Vec3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }

Vec3 normalize(Vec3 v)
{
    const float n = std::sqrt(v.x*v.x + v.y*v.y + v.z*v.z);
    if (n <= 1e-12f) return {0.0f, 0.0f, -1.0f};
    return {v.x/n, v.y/n, v.z/n};
}

struct RayInput {
    float ox, oy, oz, tmin;
    float dx, dy, dz, tmax;
};
static_assert(sizeof(RayInput) == 32);

struct RayResult {
    uint32_t hit;
    uint32_t tBits;
    uint32_t instanceId;
    uint32_t reserved;
};
static_assert(sizeof(RayResult) == 16);

struct OracleResult {
    uint32_t hit = 0;
    float t = 0.0f;
    uint32_t instanceId = 0;
};

struct MeshData {
    std::vector<float> vertices;
    std::vector<uint32_t> indices;
    Vec3 halfExtent{};
};

struct InstanceSpec {
    uint32_t meshIndex = 0;
    Vec3 translation{};
};

struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    void* mapped = nullptr;
    VkMemoryPropertyFlags properties = 0;
};

struct AccelerationStructure {
    VkAccelerationStructureKHR handle = VK_NULL_HANDLE;
    Buffer storage;
    VkDeviceAddress address = 0;
};

struct BlasResource {
    Buffer vertices;
    Buffer indices;
    Buffer scratch;
    AccelerationStructure as;
    uint32_t primitiveCount = 0;
    VkDeviceSize asBytes = 0;
};

struct Context {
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

struct Validation {
    uint64_t mismatchCount = 0;
    uint64_t hitCount = 0;
    uint32_t firstMismatch = UINT32_MAX;
    uint32_t firstActualHit = 0;
    uint32_t firstActualInstance = 0;
    float firstActualT = 0.0f;
    uint32_t firstExpectedHit = 0;
    uint32_t firstExpectedInstance = 0;
    float firstExpectedT = 0.0f;
};

struct BenchEntry {
    std::string pattern;
    uint32_t rayCount = 0;
    uint64_t expectedHits = 0;
    double cpuOracleMs = 0.0;
    Validation queryValidation;
    Validation rtValidation;
    double queryMs = 0.0;
    double rtMs = 0.0;
    double queryRaysPerSecond = 0.0;
    double rtRaysPerSecond = 0.0;
};

uint32_t findMemoryType(const Context& ctx, uint32_t bits,
                        VkMemoryPropertyFlags required,
                        VkMemoryPropertyFlags preferred)
{
    int bestScore = -1;
    uint32_t best = UINT32_MAX;
    for (uint32_t i = 0; i < ctx.memoryProperties.memoryTypeCount; ++i) {
        if ((bits & (1u << i)) == 0) continue;
        const auto flags = ctx.memoryProperties.memoryTypes[i].propertyFlags;
        if ((flags & required) != required) continue;
        const int score = static_cast<int>(__builtin_popcount(flags & preferred));
        if (score > bestScore) { bestScore = score; best = i; }
    }
    if (best == UINT32_MAX) throw std::runtime_error("no compatible Vulkan memory type");
    return best;
}

Buffer createBuffer(Context& ctx, VkDeviceSize size, VkBufferUsageFlags usage,
                    VkMemoryPropertyFlags required, VkMemoryPropertyFlags preferred,
                    bool map, bool deviceAddress)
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
    if (map) vkCheck(vkMapMemory(ctx.device, out.memory, 0, VK_WHOLE_SIZE, 0, &out.mapped), "vkMapMemory");
    return out;
}

void destroyBuffer(Context& ctx, Buffer& b)
{
    if (b.mapped) vkUnmapMemory(ctx.device, b.memory);
    if (b.buffer) vkDestroyBuffer(ctx.device, b.buffer, nullptr);
    if (b.memory) vkFreeMemory(ctx.device, b.memory, nullptr);
    b = {};
}

void flushHost(Context& ctx, const Buffer& b)
{
    if ((b.properties & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0) return;
    VkMappedMemoryRange range{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
    range.memory = b.memory;
    range.offset = 0;
    range.size = VK_WHOLE_SIZE;
    vkCheck(vkFlushMappedMemoryRanges(ctx.device, 1, &range), "vkFlushMappedMemoryRanges");
}

void invalidateHost(Context& ctx, const Buffer& b)
{
    if ((b.properties & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0) return;
    VkMappedMemoryRange range{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
    range.memory = b.memory;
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

void bufferBarrier(VkCommandBuffer cmd, VkBuffer buffer, VkDeviceSize size,
                   VkAccessFlags srcAccess, VkAccessFlags dstAccess,
                   VkPipelineStageFlags srcStage, VkPipelineStageFlags dstStage)
{
    VkBufferMemoryBarrier barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
    barrier.srcAccessMask = srcAccess;
    barrier.dstAccessMask = dstAccess;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.buffer = buffer;
    barrier.offset = 0;
    barrier.size = size;
    vkCmdPipelineBarrier(cmd, srcStage, dstStage, 0, 0, nullptr, 1, &barrier, 0, nullptr);
}

std::vector<uint32_t> readSpirv(const std::string& path)
{
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("cannot open SPIR-V: " + path);
    const std::streamsize bytes = in.tellg();
    if (bytes <= 0 || (bytes % 4) != 0) throw std::runtime_error("invalid SPIR-V size: " + path);
    in.seekg(0);
    std::vector<uint32_t> words(static_cast<size_t>(bytes) / 4);
    if (!in.read(reinterpret_cast<char*>(words.data()), bytes)) throw std::runtime_error("cannot read SPIR-V: " + path);
    if (words.empty() || words[0] != 0x07230203u) throw std::runtime_error("invalid SPIR-V magic: " + path);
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

template <typename T> T loadDeviceProc(Context& ctx, const char* name)
{
    auto proc = reinterpret_cast<T>(vkGetDeviceProcAddr(ctx.device, name));
    if (!proc) throw std::runtime_error(std::string("missing device proc: ") + name);
    return proc;
}

void destroyAS(Context& ctx, AccelerationStructure& as)
{
    if (as.handle && ctx.destroyAccelerationStructure) ctx.destroyAccelerationStructure(ctx.device, as.handle, nullptr);
    as.handle = VK_NULL_HANDLE;
    destroyBuffer(ctx, as.storage);
    as.address = 0;
}

uint32_t hash32(uint32_t x)
{
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
    return x;
}

float unitFloat(uint32_t x)
{
    return static_cast<float>(hash32(x) & 0x00ffffffu) / static_cast<float>(0x01000000u);
}

void appendFace(MeshData& mesh, Vec3 center, Vec3 u, Vec3 v, uint32_t n)
{
    const uint32_t base = static_cast<uint32_t>(mesh.vertices.size() / 3);
    for (uint32_t y = 0; y <= n; ++y) {
        const float fy = -1.0f + 2.0f * static_cast<float>(y) / static_cast<float>(n);
        for (uint32_t x = 0; x <= n; ++x) {
            const float fx = -1.0f + 2.0f * static_cast<float>(x) / static_cast<float>(n);
            const Vec3 p = center + u * fx + v * fy;
            mesh.vertices.push_back(p.x); mesh.vertices.push_back(p.y); mesh.vertices.push_back(p.z);
        }
    }
    for (uint32_t y = 0; y < n; ++y) {
        for (uint32_t x = 0; x < n; ++x) {
            const uint32_t a = base + y * (n + 1) + x;
            const uint32_t b = a + 1;
            const uint32_t c = a + (n + 1);
            const uint32_t d = c + 1;
            mesh.indices.insert(mesh.indices.end(), {a,b,d, a,d,c});
        }
    }
}

MeshData makeBoxMesh(Vec3 h)
{
    MeshData m; m.halfExtent = h;
    appendFace(m, { h.x,0,0}, {0,h.y,0}, {0,0,h.z}, kFaceSubdivisions);
    appendFace(m, {-h.x,0,0}, {0,h.y,0}, {0,0,h.z}, kFaceSubdivisions);
    appendFace(m, {0, h.y,0}, {h.x,0,0}, {0,0,h.z}, kFaceSubdivisions);
    appendFace(m, {0,-h.y,0}, {h.x,0,0}, {0,0,h.z}, kFaceSubdivisions);
    appendFace(m, {0,0, h.z}, {h.x,0,0}, {0,h.y,0}, kFaceSubdivisions);
    appendFace(m, {0,0,-h.z}, {h.x,0,0}, {0,h.y,0}, kFaceSubdivisions);
    return m;
}

std::vector<MeshData> makeMeshes()
{
    std::vector<MeshData> out;
    for (uint32_t i = 0; i < kMeshCount; ++i) {
        Vec3 h{0.42f + 0.035f * static_cast<float>(i),
               0.36f + 0.025f * static_cast<float>((i * 3u) % 7u),
               0.55f + 0.045f * static_cast<float>((i * 5u) % 6u)};
        out.push_back(makeBoxMesh(h));
    }
    return out;
}

std::vector<InstanceSpec> makeInstances(bool updated)
{
    std::vector<InstanceSpec> out;
    out.reserve(kInstanceCount);
    for (uint32_t row = 0; row < kInstanceRows; ++row) {
        for (uint32_t col = 0; col < kInstanceColumns; ++col) {
            const uint32_t id = row * kInstanceColumns + col;
            InstanceSpec s;
            s.meshIndex = id % kMeshCount;
            s.translation = {
                (static_cast<float>(col) - 5.5f) * 2.25f,
                (static_cast<float>(row) - 3.5f) * 2.25f,
                0.55f + 0.18f * static_cast<float>((id * 7u) % 5u)
            };
            if (updated && id < 24u) {
                s.translation.x += 0.35f * std::sin(static_cast<float>(id) * 0.7f);
                s.translation.y += 0.20f * std::cos(static_cast<float>(id) * 0.5f);
            }
            out.push_back(s);
        }
    }
    return out;
}

VkAccelerationStructureInstanceKHR vkInstance(const InstanceSpec& s,
                                               const std::vector<BlasResource>& blases,
                                               uint32_t id)
{
    VkAccelerationStructureInstanceKHR inst{};
    inst.transform.matrix[0][0] = 1.0f;
    inst.transform.matrix[1][1] = 1.0f;
    inst.transform.matrix[2][2] = 1.0f;
    inst.transform.matrix[0][3] = s.translation.x;
    inst.transform.matrix[1][3] = s.translation.y;
    inst.transform.matrix[2][3] = s.translation.z;
    inst.instanceCustomIndex = id;
    inst.mask = 0xff;
    inst.instanceShaderBindingTableRecordOffset = 0;
    inst.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
    inst.accelerationStructureReference = blases[s.meshIndex].as.address;
    return inst;
}

bool rayAabb(const RayInput& r, Vec3 lo, Vec3 hi, float& t)
{
    float nearT = r.tmin, farT = r.tmax;
    const float o[3] = {r.ox,r.oy,r.oz};
    const float d[3] = {r.dx,r.dy,r.dz};
    const float mn[3] = {lo.x,lo.y,lo.z};
    const float mx[3] = {hi.x,hi.y,hi.z};
    for (int a = 0; a < 3; ++a) {
        if (std::abs(d[a]) < 1e-9f) {
            if (o[a] < mn[a] || o[a] > mx[a]) return false;
            continue;
        }
        float t0 = (mn[a] - o[a]) / d[a];
        float t1 = (mx[a] - o[a]) / d[a];
        if (t0 > t1) std::swap(t0,t1);
        nearT = std::max(nearT,t0);
        farT = std::min(farT,t1);
        if (farT < nearT) return false;
    }
    t = nearT;
    return std::isfinite(t) && t >= r.tmin && t <= r.tmax;
}

OracleResult oracle(const RayInput& ray, const std::vector<MeshData>& meshes,
                    const std::vector<InstanceSpec>& instances)
{
    OracleResult best;
    float bestT = ray.tmax;
    for (uint32_t i = 0; i < instances.size(); ++i) {
        const auto& inst = instances[i];
        const Vec3 h = meshes[inst.meshIndex].halfExtent;
        const Vec3 lo = inst.translation - h;
        const Vec3 hi = inst.translation + h;
        float t = 0.0f;
        if (rayAabb(ray, lo, hi, t) && t < bestT) {
            bestT = t;
            best.hit = 1;
            best.t = t;
            best.instanceId = i;
        }
    }
    return best;
}

std::vector<RayInput> makeDivergent(uint32_t count)
{
    std::vector<RayInput> rays(count);
    for (uint32_t i = 0; i < count; ++i) {
        const float x = -14.0f + 28.0f * unitFloat(i * 11u + 1u);
        const float y = -10.0f + 20.0f * unitFloat(i * 17u + 3u);
        const float z = 7.0f + 5.0f * unitFloat(i * 19u + 5u);
        Vec3 d{1.25f * (unitFloat(i * 23u + 7u) - 0.5f),
               1.25f * (unitFloat(i * 29u + 9u) - 0.5f),
               -0.55f - 0.9f * unitFloat(i * 31u + 13u)};
        d = normalize(d);
        rays[i] = {x,y,z,0.002f,d.x,d.y,d.z,80.0f};
    }
    return rays;
}

std::vector<RayInput> makeLidar(uint32_t count)
{
    constexpr uint32_t azimuthBins = 2048;
    constexpr uint32_t channels = 64;
    std::vector<RayInput> rays(count);
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t az = i % azimuthBins;
        const uint32_t ch = (i / azimuthBins) % channels;
        const float yaw = 2.0f * kPi * static_cast<float>(az) / static_cast<float>(azimuthBins);
        const float elevDeg = -24.0f + 32.0f * static_cast<float>(ch) / static_cast<float>(channels - 1u);
        const float pitch = elevDeg * kPi / 180.0f;
        const float cp = std::cos(pitch);
        Vec3 d{cp * std::cos(yaw), cp * std::sin(yaw), std::sin(pitch)};
        rays[i] = {0.0f,0.0f,1.8f,0.03f,d.x,d.y,d.z,45.0f};
    }
    return rays;
}

float bitsToFloat(uint32_t bits)
{
    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

Validation validate(const RayResult* actual, const std::vector<OracleResult>& expected)
{
    Validation out;
    for (uint32_t i = 0; i < expected.size(); ++i) {
        const auto& e = expected[i];
        const auto& a = actual[i];
        const float t = bitsToFloat(a.tBits);
        if (a.hit) ++out.hitCount;
        bool mismatch = (a.hit != e.hit);
        if (e.hit && a.hit) {
            const float tolerance = std::max(2.0e-3f, std::abs(e.t) * 2.0e-4f);
            mismatch = mismatch || a.instanceId != e.instanceId || !std::isfinite(t) || std::abs(t - e.t) > tolerance;
        } else if (!e.hit && !a.hit) {
            mismatch = mismatch || a.tBits != 0u;
        }
        if (mismatch) {
            if (out.mismatchCount == 0) {
                out.firstMismatch = i;
                out.firstActualHit = a.hit;
                out.firstActualInstance = a.instanceId;
                out.firstActualT = t;
                out.firstExpectedHit = e.hit;
                out.firstExpectedInstance = e.instanceId;
                out.firstExpectedT = e.t;
            }
            ++out.mismatchCount;
        }
    }
    return out;
}

} // namespace

int main(int argc, char** argv)
{
    if (argc != 5) {
        std::cerr << "usage: p15-scene-ray <ray-query.spv> <raygen.spv> <raymiss.spv> <rayhit.spv>\n";
        return 64;
    }

    Context ctx;
    std::vector<BlasResource> blases(kMeshCount);
    Buffer instancesBuffer, tlasScratch, rayUpload, rayDevice, resultDevice, resultReadback, sbt;
    AccelerationStructure tlas;
    VkCommandPool commandPool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkQueryPool queryPool = VK_NULL_HANDLE;
    VkDescriptorSetLayout descriptorLayout = VK_NULL_HANDLE;
    VkDescriptorPool descriptorPool = VK_NULL_HANDLE;
    VkDescriptorSet descriptorSet = VK_NULL_HANDLE;
    VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
    VkShaderModule queryShader = VK_NULL_HANDLE, raygenShader = VK_NULL_HANDLE, missShader = VK_NULL_HANDLE, hitShader = VK_NULL_HANDLE;
    VkPipeline queryPipeline = VK_NULL_HANDLE, rtPipeline = VK_NULL_HANDLE;

    try {
        uint32_t loaderApi = VK_API_VERSION_1_0;
        auto enumVersion = reinterpret_cast<PFN_vkEnumerateInstanceVersion>(vkGetInstanceProcAddr(VK_NULL_HANDLE,"vkEnumerateInstanceVersion"));
        if (enumVersion) vkCheck(enumVersion(&loaderApi), "vkEnumerateInstanceVersion");
        if (loaderApi < VK_API_VERSION_1_2) throw std::runtime_error("Vulkan loader API is older than 1.2");

        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "isaac-radeon-p15-scene-ray";
        app.applicationVersion = 1;
        app.pEngineName = "none";
        app.engineVersion = 1;
        app.apiVersion = VK_API_VERSION_1_2;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo = &app;
        vkCheck(vkCreateInstance(&ici,nullptr,&ctx.instance),"vkCreateInstance");

        uint32_t physicalCount = 0;
        vkCheck(vkEnumeratePhysicalDevices(ctx.instance,&physicalCount,nullptr),"vkEnumeratePhysicalDevices(count)");
        std::vector<VkPhysicalDevice> physicals(physicalCount);
        vkCheck(vkEnumeratePhysicalDevices(ctx.instance,&physicalCount,physicals.data()),"vkEnumeratePhysicalDevices(list)");
        std::vector<VkPhysicalDevice> matches;
        for (auto p : physicals) {
            VkPhysicalDeviceProperties props{}; vkGetPhysicalDeviceProperties(p,&props);
            if (props.vendorID == kAmdVendor && props.deviceID == kRx7800XtDevice) matches.push_back(p);
        }
        if (matches.size() != 1) throw std::runtime_error("expected exactly one AMD RX 7800 XT (1002:747e)");
        ctx.physical = matches.front();
        vkGetPhysicalDeviceProperties(ctx.physical,&ctx.properties);
        vkGetPhysicalDeviceMemoryProperties(ctx.physical,&ctx.memoryProperties);
        VkPhysicalDeviceProperties2 props2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        props2.pNext = &ctx.rtProperties;
        vkGetPhysicalDeviceProperties2(ctx.physical,&props2);

        uint32_t extCount = 0;
        vkCheck(vkEnumerateDeviceExtensionProperties(ctx.physical,nullptr,&extCount,nullptr),"vkEnumerateDeviceExtensionProperties(count)");
        std::vector<VkExtensionProperties> extProps(extCount);
        vkCheck(vkEnumerateDeviceExtensionProperties(ctx.physical,nullptr,&extCount,extProps.data()),"vkEnumerateDeviceExtensionProperties(list)");
        for (const auto& e : extProps) ctx.extensions.insert(e.extensionName);
        const std::array<const char*,4> requiredExts = {
            VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
            VK_KHR_RAY_QUERY_EXTENSION_NAME,
            VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME,
            VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME};
        for (const char* ext : requiredExts) if (!ctx.extensions.count(ext)) throw std::runtime_error(std::string("missing extension: ")+ext);

        VkPhysicalDeviceBufferDeviceAddressFeatures bdaQ{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES};
        VkPhysicalDeviceAccelerationStructureFeaturesKHR asQ{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
        VkPhysicalDeviceRayQueryFeaturesKHR rqQ{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
        VkPhysicalDeviceRayTracingPipelineFeaturesKHR rtQ{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR};
        bdaQ.pNext=&asQ; asQ.pNext=&rqQ; rqQ.pNext=&rtQ;
        VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2}; f2.pNext=&bdaQ;
        vkGetPhysicalDeviceFeatures2(ctx.physical,&f2);
        if (!bdaQ.bufferDeviceAddress || !asQ.accelerationStructure || !rqQ.rayQuery || !rtQ.rayTracingPipeline)
            throw std::runtime_error("required Vulkan ray feature bit is false");

        uint32_t queueCount=0; vkGetPhysicalDeviceQueueFamilyProperties(ctx.physical,&queueCount,nullptr);
        std::vector<VkQueueFamilyProperties> queues(queueCount); vkGetPhysicalDeviceQueueFamilyProperties(ctx.physical,&queueCount,queues.data());
        uint32_t fallback=UINT32_MAX;
        for (uint32_t i=0;i<queueCount;++i) {
            if (!queues[i].queueCount || !(queues[i].queueFlags & VK_QUEUE_COMPUTE_BIT)) continue;
            if (fallback==UINT32_MAX) fallback=i;
            if (queues[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) { ctx.queueFamily=i; break; }
        }
        if (ctx.queueFamily==UINT32_MAX) ctx.queueFamily=fallback;
        if (ctx.queueFamily==UINT32_MAX) throw std::runtime_error("no compute-capable Vulkan queue");
        ctx.queueProperties=queues[ctx.queueFamily];
        if (!ctx.queueProperties.timestampValidBits) throw std::runtime_error("queue lacks timestamps");

        VkPhysicalDeviceBufferDeviceAddressFeatures bdaE{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES};
        VkPhysicalDeviceAccelerationStructureFeaturesKHR asE{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
        VkPhysicalDeviceRayQueryFeaturesKHR rqE{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
        VkPhysicalDeviceRayTracingPipelineFeaturesKHR rtE{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR};
        bdaE.bufferDeviceAddress=VK_TRUE; asE.accelerationStructure=VK_TRUE; rqE.rayQuery=VK_TRUE; rtE.rayTracingPipeline=VK_TRUE;
        bdaE.pNext=&asE; asE.pNext=&rqE; rqE.pNext=&rtE;
        float priority=1.0f;
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}; qci.queueFamilyIndex=ctx.queueFamily; qci.queueCount=1; qci.pQueuePriorities=&priority;
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO}; dci.pNext=&bdaE; dci.queueCreateInfoCount=1; dci.pQueueCreateInfos=&qci;
        dci.enabledExtensionCount=requiredExts.size(); dci.ppEnabledExtensionNames=requiredExts.data();
        vkCheck(vkCreateDevice(ctx.physical,&dci,nullptr,&ctx.device),"vkCreateDevice");
        vkGetDeviceQueue(ctx.device,ctx.queueFamily,0,&ctx.queue);

        ctx.createAccelerationStructure=loadDeviceProc<PFN_vkCreateAccelerationStructureKHR>(ctx,"vkCreateAccelerationStructureKHR");
        ctx.destroyAccelerationStructure=loadDeviceProc<PFN_vkDestroyAccelerationStructureKHR>(ctx,"vkDestroyAccelerationStructureKHR");
        ctx.getAccelerationStructureBuildSizes=loadDeviceProc<PFN_vkGetAccelerationStructureBuildSizesKHR>(ctx,"vkGetAccelerationStructureBuildSizesKHR");
        ctx.cmdBuildAccelerationStructures=loadDeviceProc<PFN_vkCmdBuildAccelerationStructuresKHR>(ctx,"vkCmdBuildAccelerationStructuresKHR");
        ctx.getAccelerationStructureDeviceAddress=loadDeviceProc<PFN_vkGetAccelerationStructureDeviceAddressKHR>(ctx,"vkGetAccelerationStructureDeviceAddressKHR");
        ctx.createRayTracingPipelines=loadDeviceProc<PFN_vkCreateRayTracingPipelinesKHR>(ctx,"vkCreateRayTracingPipelinesKHR");
        ctx.getRayTracingShaderGroupHandles=loadDeviceProc<PFN_vkGetRayTracingShaderGroupHandlesKHR>(ctx,"vkGetRayTracingShaderGroupHandlesKHR");
        ctx.cmdTraceRays=loadDeviceProc<PFN_vkCmdTraceRaysKHR>(ctx,"vkCmdTraceRaysKHR");

        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; cpci.flags=VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT; cpci.queueFamilyIndex=ctx.queueFamily;
        vkCheck(vkCreateCommandPool(ctx.device,&cpci,nullptr,&commandPool),"vkCreateCommandPool");
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO}; cbai.commandPool=commandPool; cbai.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount=1;
        vkCheck(vkAllocateCommandBuffers(ctx.device,&cbai,&cmd),"vkAllocateCommandBuffers");
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; vkCheck(vkCreateFence(ctx.device,&fci,nullptr,&fence),"vkCreateFence");

        const auto meshes=makeMeshes();
        const VkBufferUsageFlags geomUsage=VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR|VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        double blasBuildMs=0.0; VkDeviceSize totalBlasBytes=0; uint64_t baseTriangles=0;
        for (uint32_t mi=0;mi<kMeshCount;++mi) {
            auto& br=blases[mi]; const auto& m=meshes[mi];
            br.primitiveCount=static_cast<uint32_t>(m.indices.size()/3); baseTriangles += br.primitiveCount;
            br.vertices=createBuffer(ctx,m.vertices.size()*sizeof(float),geomUsage,VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,VK_MEMORY_PROPERTY_HOST_COHERENT_BIT|VK_MEMORY_PROPERTY_HOST_CACHED_BIT,true,true);
            br.indices=createBuffer(ctx,m.indices.size()*sizeof(uint32_t),geomUsage,VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,VK_MEMORY_PROPERTY_HOST_COHERENT_BIT|VK_MEMORY_PROPERTY_HOST_CACHED_BIT,true,true);
            std::memcpy(br.vertices.mapped,m.vertices.data(),m.vertices.size()*sizeof(float));
            std::memcpy(br.indices.mapped,m.indices.data(),m.indices.size()*sizeof(uint32_t)); flushHost(ctx,br.vertices); flushHost(ctx,br.indices);

            VkAccelerationStructureGeometryTrianglesDataKHR tri{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR};
            tri.vertexFormat=VK_FORMAT_R32G32B32_SFLOAT; tri.vertexData.deviceAddress=bufferAddress(ctx,br.vertices.buffer); tri.vertexStride=12;
            tri.maxVertex=static_cast<uint32_t>(m.vertices.size()/3-1); tri.indexType=VK_INDEX_TYPE_UINT32; tri.indexData.deviceAddress=bufferAddress(ctx,br.indices.buffer);
            VkAccelerationStructureGeometryKHR geom{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR}; geom.geometryType=VK_GEOMETRY_TYPE_TRIANGLES_KHR; geom.flags=VK_GEOMETRY_OPAQUE_BIT_KHR; geom.geometry.triangles=tri;
            VkAccelerationStructureBuildGeometryInfoKHR build{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
            build.type=VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR; build.flags=VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR; build.mode=VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR; build.geometryCount=1; build.pGeometries=&geom;
            VkAccelerationStructureBuildSizesInfoKHR sizes{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
            ctx.getAccelerationStructureBuildSizes(ctx.device,VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,&build,&br.primitiveCount,&sizes);
            br.asBytes=sizes.accelerationStructureSize; totalBlasBytes += br.asBytes;
            br.as.storage=createBuffer(ctx,sizes.accelerationStructureSize,VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR|VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,false,true);
            VkAccelerationStructureCreateInfoKHR aci{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR}; aci.buffer=br.as.storage.buffer; aci.size=sizes.accelerationStructureSize; aci.type=VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
            vkCheck(ctx.createAccelerationStructure(ctx.device,&aci,nullptr,&br.as.handle),"vkCreateAccelerationStructureKHR(BLAS)");
            br.scratch=createBuffer(ctx,sizes.buildScratchSize,VK_BUFFER_USAGE_STORAGE_BUFFER_BIT|VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,false,true);
            build.dstAccelerationStructure=br.as.handle; build.scratchData.deviceAddress=bufferAddress(ctx,br.scratch.buffer);
            VkAccelerationStructureBuildRangeInfoKHR range{}; range.primitiveCount=br.primitiveCount; const VkAccelerationStructureBuildRangeInfoKHR* ranges[]={&range};
            beginCommand(cmd); auto start=std::chrono::steady_clock::now(); ctx.cmdBuildAccelerationStructures(cmd,1,&build,ranges); submitAndWait(ctx,cmd,fence); auto end=std::chrono::steady_clock::now();
            blasBuildMs += std::chrono::duration<double,std::milli>(end-start).count();
            VkAccelerationStructureDeviceAddressInfoKHR ai{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR}; ai.accelerationStructure=br.as.handle;
            br.as.address=ctx.getAccelerationStructureDeviceAddress(ctx.device,&ai); if (!br.as.address) throw std::runtime_error("BLAS address is zero");
        }

        auto instances=makeInstances(false);
        std::vector<VkAccelerationStructureInstanceKHR> vkInstances(kInstanceCount);
        for (uint32_t i=0;i<kInstanceCount;++i) vkInstances[i]=vkInstance(instances[i],blases,i);
        instancesBuffer=createBuffer(ctx,sizeof(VkAccelerationStructureInstanceKHR)*kInstanceCount,
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR|VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,VK_MEMORY_PROPERTY_HOST_COHERENT_BIT|VK_MEMORY_PROPERTY_HOST_CACHED_BIT,true,true);
        std::memcpy(instancesBuffer.mapped,vkInstances.data(),sizeof(VkAccelerationStructureInstanceKHR)*kInstanceCount); flushHost(ctx,instancesBuffer);

        VkAccelerationStructureGeometryInstancesDataKHR instData{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR}; instData.arrayOfPointers=VK_FALSE; instData.data.deviceAddress=bufferAddress(ctx,instancesBuffer.buffer);
        VkAccelerationStructureGeometryKHR tgeom{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR}; tgeom.geometryType=VK_GEOMETRY_TYPE_INSTANCES_KHR; tgeom.geometry.instances=instData;
        VkAccelerationStructureBuildGeometryInfoKHR tbuild{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
        tbuild.type=VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR; tbuild.flags=VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR|VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
        tbuild.mode=VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR; tbuild.geometryCount=1; tbuild.pGeometries=&tgeom;
        uint32_t instancePrimitiveCount=kInstanceCount;
        VkAccelerationStructureBuildSizesInfoKHR tsizes{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
        ctx.getAccelerationStructureBuildSizes(ctx.device,VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,&tbuild,&instancePrimitiveCount,&tsizes);
        tlas.storage=createBuffer(ctx,tsizes.accelerationStructureSize,VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR|VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,false,true);
        VkAccelerationStructureCreateInfoKHR taci{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR}; taci.buffer=tlas.storage.buffer; taci.size=tsizes.accelerationStructureSize; taci.type=VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
        vkCheck(ctx.createAccelerationStructure(ctx.device,&taci,nullptr,&tlas.handle),"vkCreateAccelerationStructureKHR(TLAS)");
        const VkDeviceSize scratchBytes=std::max(tsizes.buildScratchSize,tsizes.updateScratchSize);
        tlasScratch=createBuffer(ctx,scratchBytes,VK_BUFFER_USAGE_STORAGE_BUFFER_BIT|VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,false,true);
        tbuild.dstAccelerationStructure=tlas.handle; tbuild.scratchData.deviceAddress=bufferAddress(ctx,tlasScratch.buffer);
        VkAccelerationStructureBuildRangeInfoKHR trange{}; trange.primitiveCount=kInstanceCount; const VkAccelerationStructureBuildRangeInfoKHR* tranges[]={&trange};
        beginCommand(cmd); auto tb0=std::chrono::steady_clock::now(); ctx.cmdBuildAccelerationStructures(cmd,1,&tbuild,tranges); submitAndWait(ctx,cmd,fence); auto tb1=std::chrono::steady_clock::now();
        const double tlasBuildMs=std::chrono::duration<double,std::milli>(tb1-tb0).count();
        VkAccelerationStructureDeviceAddressInfoKHR tai{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR}; tai.accelerationStructure=tlas.handle;
        tlas.address=ctx.getAccelerationStructureDeviceAddress(ctx.device,&tai); if (!tlas.address) throw std::runtime_error("TLAS address is zero");

        instances=makeInstances(true);
        for (uint32_t i=0;i<kInstanceCount;++i) vkInstances[i]=vkInstance(instances[i],blases,i);
        std::memcpy(instancesBuffer.mapped,vkInstances.data(),sizeof(VkAccelerationStructureInstanceKHR)*kInstanceCount); flushHost(ctx,instancesBuffer);
        tbuild.mode=VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR; tbuild.srcAccelerationStructure=tlas.handle; tbuild.dstAccelerationStructure=tlas.handle;
        beginCommand(cmd);
        VkMemoryBarrier hostBarrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER}; hostBarrier.srcAccessMask=VK_ACCESS_HOST_WRITE_BIT; hostBarrier.dstAccessMask=VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR;
        vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_HOST_BIT,VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,0,1,&hostBarrier,0,nullptr,0,nullptr);
        auto tu0=std::chrono::steady_clock::now(); ctx.cmdBuildAccelerationStructures(cmd,1,&tbuild,tranges); submitAndWait(ctx,cmd,fence); auto tu1=std::chrono::steady_clock::now();
        const double tlasUpdateMs=std::chrono::duration<double,std::milli>(tu1-tu0).count();

        const uint32_t maxRays=kRayCounts.back();
        const VkDeviceSize maxRayBytes=static_cast<VkDeviceSize>(maxRays)*sizeof(RayInput);
        const VkDeviceSize maxResultBytes=static_cast<VkDeviceSize>(maxRays)*sizeof(RayResult);
        rayUpload=createBuffer(ctx,maxRayBytes,VK_BUFFER_USAGE_TRANSFER_SRC_BIT,VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,VK_MEMORY_PROPERTY_HOST_COHERENT_BIT|VK_MEMORY_PROPERTY_HOST_CACHED_BIT,true,false);
        rayDevice=createBuffer(ctx,maxRayBytes,VK_BUFFER_USAGE_TRANSFER_DST_BIT|VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,false,false);
        resultDevice=createBuffer(ctx,maxResultBytes,VK_BUFFER_USAGE_STORAGE_BUFFER_BIT|VK_BUFFER_USAGE_TRANSFER_SRC_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT,VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,false,false);
        resultReadback=createBuffer(ctx,maxResultBytes,VK_BUFFER_USAGE_TRANSFER_DST_BIT,VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,VK_MEMORY_PROPERTY_HOST_COHERENT_BIT|VK_MEMORY_PROPERTY_HOST_CACHED_BIT,true,false);

        std::array<VkDescriptorSetLayoutBinding,3> bindings{};
        bindings[0]={0,VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,1,VK_SHADER_STAGE_COMPUTE_BIT|VK_SHADER_STAGE_RAYGEN_BIT_KHR,nullptr};
        bindings[1]={1,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT|VK_SHADER_STAGE_RAYGEN_BIT_KHR,nullptr};
        bindings[2]={2,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT|VK_SHADER_STAGE_RAYGEN_BIT_KHR,nullptr};
        VkDescriptorSetLayoutCreateInfo dlci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO}; dlci.bindingCount=bindings.size(); dlci.pBindings=bindings.data();
        vkCheck(vkCreateDescriptorSetLayout(ctx.device,&dlci,nullptr,&descriptorLayout),"vkCreateDescriptorSetLayout");
        std::array<VkDescriptorPoolSize,2> poolSizes{{{VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,1},{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,2}}};
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO}; dpci.maxSets=1; dpci.poolSizeCount=poolSizes.size(); dpci.pPoolSizes=poolSizes.data();
        vkCheck(vkCreateDescriptorPool(ctx.device,&dpci,nullptr,&descriptorPool),"vkCreateDescriptorPool");
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO}; dsai.descriptorPool=descriptorPool; dsai.descriptorSetCount=1; dsai.pSetLayouts=&descriptorLayout;
        vkCheck(vkAllocateDescriptorSets(ctx.device,&dsai,&descriptorSet),"vkAllocateDescriptorSets");
        VkWriteDescriptorSetAccelerationStructureKHR asWrite{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR}; asWrite.accelerationStructureCount=1; asWrite.pAccelerationStructures=&tlas.handle;
        VkDescriptorBufferInfo rayInfo{rayDevice.buffer,0,maxRayBytes}, resultInfo{resultDevice.buffer,0,maxResultBytes};
        std::array<VkWriteDescriptorSet,3> writes{};
        writes[0].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; writes[0].pNext=&asWrite; writes[0].dstSet=descriptorSet; writes[0].dstBinding=0; writes[0].descriptorCount=1; writes[0].descriptorType=VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
        writes[1].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; writes[1].dstSet=descriptorSet; writes[1].dstBinding=1; writes[1].descriptorCount=1; writes[1].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; writes[1].pBufferInfo=&rayInfo;
        writes[2].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; writes[2].dstSet=descriptorSet; writes[2].dstBinding=2; writes[2].descriptorCount=1; writes[2].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; writes[2].pBufferInfo=&resultInfo;
        vkUpdateDescriptorSets(ctx.device,writes.size(),writes.data(),0,nullptr);
        VkPushConstantRange push{}; push.stageFlags=VK_SHADER_STAGE_COMPUTE_BIT; push.size=sizeof(uint32_t);
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO}; plci.setLayoutCount=1; plci.pSetLayouts=&descriptorLayout; plci.pushConstantRangeCount=1; plci.pPushConstantRanges=&push;
        vkCheck(vkCreatePipelineLayout(ctx.device,&plci,nullptr,&pipelineLayout),"vkCreatePipelineLayout");

        queryShader=createShader(ctx,argv[1]); raygenShader=createShader(ctx,argv[2]); missShader=createShader(ctx,argv[3]); hitShader=createShader(ctx,argv[4]);
        VkPipelineShaderStageCreateInfo qstage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO}; qstage.stage=VK_SHADER_STAGE_COMPUTE_BIT; qstage.module=queryShader; qstage.pName="main";
        VkComputePipelineCreateInfo qpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO}; qpi.stage=qstage; qpi.layout=pipelineLayout;
        vkCheck(vkCreateComputePipelines(ctx.device,VK_NULL_HANDLE,1,&qpi,nullptr,&queryPipeline),"vkCreateComputePipelines(ray-query)");

        std::array<VkPipelineShaderStageCreateInfo,3> stages{}; for (auto& s:stages) s.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[0].stage=VK_SHADER_STAGE_RAYGEN_BIT_KHR; stages[0].module=raygenShader; stages[0].pName="main";
        stages[1].stage=VK_SHADER_STAGE_MISS_BIT_KHR; stages[1].module=missShader; stages[1].pName="main";
        stages[2].stage=VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR; stages[2].module=hitShader; stages[2].pName="main";
        std::array<VkRayTracingShaderGroupCreateInfoKHR,3> groups{};
        for (auto& g:groups) { g.sType=VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR; g.generalShader=VK_SHADER_UNUSED_KHR; g.closestHitShader=VK_SHADER_UNUSED_KHR; g.anyHitShader=VK_SHADER_UNUSED_KHR; g.intersectionShader=VK_SHADER_UNUSED_KHR; }
        groups[0].type=VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR; groups[0].generalShader=0;
        groups[1].type=VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR; groups[1].generalShader=1;
        groups[2].type=VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR; groups[2].closestHitShader=2;
        VkRayTracingPipelineCreateInfoKHR rtci{VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR}; rtci.stageCount=stages.size(); rtci.pStages=stages.data(); rtci.groupCount=groups.size(); rtci.pGroups=groups.data(); rtci.maxPipelineRayRecursionDepth=1; rtci.layout=pipelineLayout;
        vkCheck(ctx.createRayTracingPipelines(ctx.device,VK_NULL_HANDLE,VK_NULL_HANDLE,1,&rtci,nullptr,&rtPipeline),"vkCreateRayTracingPipelinesKHR");

        const uint32_t handleSize=ctx.rtProperties.shaderGroupHandleSize, handleAlignment=ctx.rtProperties.shaderGroupHandleAlignment, baseAlignment=ctx.rtProperties.shaderGroupBaseAlignment;
        const VkDeviceSize stride=alignUp(handleSize,handleAlignment); if (stride>ctx.rtProperties.maxShaderGroupStride) throw std::runtime_error("SBT stride too large");
        const VkDeviceSize raygenOffset=0, missOffset=alignUp(stride,baseAlignment), hitOffset=alignUp(missOffset+stride,baseAlignment), sbtSize=hitOffset+stride;
        std::vector<uint8_t> handles(static_cast<size_t>(handleSize)*groups.size());
        vkCheck(ctx.getRayTracingShaderGroupHandles(ctx.device,rtPipeline,0,groups.size(),handles.size(),handles.data()),"vkGetRayTracingShaderGroupHandlesKHR");
        sbt=createBuffer(ctx,sbtSize,VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR|VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,VK_MEMORY_PROPERTY_HOST_COHERENT_BIT|VK_MEMORY_PROPERTY_HOST_CACHED_BIT,true,true);
        std::memset(sbt.mapped,0,sbtSize); auto* sb=static_cast<uint8_t*>(sbt.mapped); std::memcpy(sb+raygenOffset,handles.data(),handleSize); std::memcpy(sb+missOffset,handles.data()+handleSize,handleSize); std::memcpy(sb+hitOffset,handles.data()+2*handleSize,handleSize); flushHost(ctx,sbt);
        const VkDeviceAddress sbtBase=bufferAddress(ctx,sbt.buffer);
        VkStridedDeviceAddressRegionKHR raygenRegion{sbtBase+raygenOffset,stride,stride}, missRegion{sbtBase+missOffset,stride,stride}, hitRegion{sbtBase+hitOffset,stride,stride}, callableRegion{};

        VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO}; qpci.queryType=VK_QUERY_TYPE_TIMESTAMP; qpci.queryCount=2;
        vkCheck(vkCreateQueryPool(ctx.device,&qpci,nullptr,&queryPool),"vkCreateQueryPool");

        auto uploadRays=[&](const std::vector<RayInput>& rays) {
            const VkDeviceSize bytes=rays.size()*sizeof(RayInput); std::memcpy(rayUpload.mapped,rays.data(),bytes); flushHost(ctx,rayUpload);
            beginCommand(cmd); VkBufferCopy copy{0,0,bytes}; vkCmdCopyBuffer(cmd,rayUpload.buffer,rayDevice.buffer,1,&copy);
            bufferBarrier(cmd,rayDevice.buffer,bytes,VK_ACCESS_TRANSFER_WRITE_BIT,VK_ACCESS_SHADER_READ_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR);
            submitAndWait(ctx,cmd,fence);
        };
        auto recordQuery=[&](VkCommandBuffer c,uint32_t count) {
            vkCmdBindPipeline(c,VK_PIPELINE_BIND_POINT_COMPUTE,queryPipeline); vkCmdBindDescriptorSets(c,VK_PIPELINE_BIND_POINT_COMPUTE,pipelineLayout,0,1,&descriptorSet,0,nullptr);
            vkCmdPushConstants(c,pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(count),&count); vkCmdDispatch(c,(count+kLocalSize-1)/kLocalSize,1,1);
        };
        auto recordRt=[&](VkCommandBuffer c,uint32_t count) {
            vkCmdBindPipeline(c,VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR,rtPipeline); vkCmdBindDescriptorSets(c,VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR,pipelineLayout,0,1,&descriptorSet,0,nullptr);
            ctx.cmdTraceRays(c,&raygenRegion,&missRegion,&hitRegion,&callableRegion,count,1,1);
        };
        auto validateMode=[&](bool query,uint32_t count,const std::vector<OracleResult>& expected)->Validation {
            const VkDeviceSize bytes=static_cast<VkDeviceSize>(count)*sizeof(RayResult);
            beginCommand(cmd); vkCmdFillBuffer(cmd,resultDevice.buffer,0,bytes,0);
            bufferBarrier(cmd,resultDevice.buffer,bytes,VK_ACCESS_TRANSFER_WRITE_BIT,VK_ACCESS_SHADER_WRITE_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR);
            if (query) recordQuery(cmd,count); else recordRt(cmd,count);
            bufferBarrier(cmd,resultDevice.buffer,bytes,VK_ACCESS_SHADER_WRITE_BIT,VK_ACCESS_TRANSFER_READ_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR,VK_PIPELINE_STAGE_TRANSFER_BIT);
            VkBufferCopy copy{0,0,bytes}; vkCmdCopyBuffer(cmd,resultDevice.buffer,resultReadback.buffer,1,&copy); submitAndWait(ctx,cmd,fence); invalidateHost(ctx,resultReadback);
            return validate(static_cast<const RayResult*>(resultReadback.mapped),expected);
        };
        auto benchmarkMode=[&](bool query,uint32_t count)->double {
            beginCommand(cmd); if (query) recordQuery(cmd,count); else recordRt(cmd,count); submitAndWait(ctx,cmd,fence);
            double total=0.0;
            for (uint32_t it=0;it<kBenchmarkIterations;++it) {
                beginCommand(cmd); vkCmdResetQueryPool(cmd,queryPool,0,2); vkCmdWriteTimestamp(cmd,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,queryPool,0);
                if (query) recordQuery(cmd,count); else recordRt(cmd,count);
                vkCmdWriteTimestamp(cmd,VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,queryPool,1); submitAndWait(ctx,cmd,fence);
                std::array<uint64_t,2> ts{}; vkCheck(vkGetQueryPoolResults(ctx.device,queryPool,0,2,sizeof(ts),ts.data(),sizeof(uint64_t),VK_QUERY_RESULT_64_BIT|VK_QUERY_RESULT_WAIT_BIT),"vkGetQueryPoolResults");
                if (ts[1]<ts[0]) throw std::runtime_error("timestamp wrapped");
                total += static_cast<double>(ts[1]-ts[0])*ctx.properties.limits.timestampPeriod/1.0e6;
            }
            return total/kBenchmarkIterations;
        };

        std::vector<BenchEntry> entries; uint64_t totalMismatch=0;
        for (const std::string pattern : {std::string("divergent"),std::string("lidar64")}) {
            for (uint32_t count : kRayCounts) {
                auto rays = pattern=="divergent" ? makeDivergent(count) : makeLidar(count);
                const auto cpu0=std::chrono::steady_clock::now(); std::vector<OracleResult> expected(count); uint64_t expectedHits=0;
                for (uint32_t i=0;i<count;++i) { expected[i]=oracle(rays[i],meshes,instances); expectedHits += expected[i].hit; }
                const auto cpu1=std::chrono::steady_clock::now(); uploadRays(rays);
                BenchEntry e; e.pattern=pattern; e.rayCount=count; e.expectedHits=expectedHits; e.cpuOracleMs=std::chrono::duration<double,std::milli>(cpu1-cpu0).count();
                e.queryValidation=validateMode(true,count,expected); e.rtValidation=validateMode(false,count,expected);
                e.queryMs=benchmarkMode(true,count); e.rtMs=benchmarkMode(false,count);
                e.queryRaysPerSecond=static_cast<double>(count)/(e.queryMs/1000.0); e.rtRaysPerSecond=static_cast<double>(count)/(e.rtMs/1000.0);
                totalMismatch += e.queryValidation.mismatchCount + e.rtValidation.mismatchCount; entries.push_back(e);
            }
        }

        uint64_t logicalTriangles=0; for (const auto& s:instances) logicalTriangles += blases[s.meshIndex].primitiveCount;
        std::ostringstream json; json<<std::boolalpha<<std::setprecision(12);
        json<<'{'
            <<"\"device_name\":\""<<ctx.properties.deviceName<<"\","
            <<"\"vendor_id\":"<<ctx.properties.vendorID<<','<<"\"device_id\":"<<ctx.properties.deviceID<<','
            <<"\"loader_api\":\""<<versionString(loaderApi)<<"\",\"device_api\":\""<<versionString(ctx.properties.apiVersion)<<"\","
            <<"\"queue_family\":"<<ctx.queueFamily<<",\"queue_flags\":"<<ctx.queueProperties.queueFlags<<','
            <<"\"mesh_count\":"<<kMeshCount<<",\"instance_count\":"<<kInstanceCount<<",\"face_subdivisions\":"<<kFaceSubdivisions<<','
            <<"\"base_triangle_count\":"<<baseTriangles<<",\"logical_triangle_count\":"<<logicalTriangles<<','
            <<"\"blas_build_ms\":"<<blasBuildMs<<",\"tlas_build_ms\":"<<tlasBuildMs<<",\"tlas_update_ms\":"<<tlasUpdateMs<<','
            <<"\"tlas_update_mode\":\"VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR\","
            <<"\"updated_instance_count\":24,\"total_blas_bytes\":"<<totalBlasBytes<<",\"tlas_bytes\":"<<tsizes.accelerationStructureSize<<','
            <<"\"buffer_device_address\":true,\"acceleration_structure\":true,\"ray_query\":true,\"ray_tracing_pipeline\":true,"
            <<"\"benchmark_iterations\":"<<kBenchmarkIterations<<",\"cpu_oracle\":\"analytic_instance_aabb_matching_tessellated_boxes\","
            <<"\"total_mismatch_count\":"<<totalMismatch<<",\"benchmarks\":[";
        for (size_t i=0;i<entries.size();++i) {
            if (i) json<<','; const auto& e=entries[i];
            json<<'{'
                <<"\"pattern\":\""<<e.pattern<<"\",\"ray_count\":"<<e.rayCount<<",\"expected_hits\":"<<e.expectedHits<<','
                <<"\"cpu_oracle_ms\":"<<e.cpuOracleMs<<",\"query_hits\":"<<e.queryValidation.hitCount<<",\"query_mismatch_count\":"<<e.queryValidation.mismatchCount<<','
                <<"\"query_ms\":"<<e.queryMs<<",\"query_rays_per_second\":"<<e.queryRaysPerSecond<<','
                <<"\"rt_hits\":"<<e.rtValidation.hitCount<<",\"rt_mismatch_count\":"<<e.rtValidation.mismatchCount<<','
                <<"\"rt_ms\":"<<e.rtMs<<",\"rt_rays_per_second\":"<<e.rtRaysPerSecond<<'}';
        }
        json<<"]}"; std::cout<<"P15_SCENE_RAY="<<json.str()<<'\n';

        if (queryPool) vkDestroyQueryPool(ctx.device,queryPool,nullptr);
        if (rtPipeline) vkDestroyPipeline(ctx.device,rtPipeline,nullptr); if (queryPipeline) vkDestroyPipeline(ctx.device,queryPipeline,nullptr);
        if (hitShader) vkDestroyShaderModule(ctx.device,hitShader,nullptr); if (missShader) vkDestroyShaderModule(ctx.device,missShader,nullptr); if (raygenShader) vkDestroyShaderModule(ctx.device,raygenShader,nullptr); if (queryShader) vkDestroyShaderModule(ctx.device,queryShader,nullptr);
        if (pipelineLayout) vkDestroyPipelineLayout(ctx.device,pipelineLayout,nullptr); if (descriptorPool) vkDestroyDescriptorPool(ctx.device,descriptorPool,nullptr); if (descriptorLayout) vkDestroyDescriptorSetLayout(ctx.device,descriptorLayout,nullptr);
        destroyBuffer(ctx,sbt); destroyBuffer(ctx,resultReadback); destroyBuffer(ctx,resultDevice); destroyBuffer(ctx,rayDevice); destroyBuffer(ctx,rayUpload); destroyBuffer(ctx,tlasScratch); destroyBuffer(ctx,instancesBuffer); destroyAS(ctx,tlas);
        for (auto& br:blases) { destroyBuffer(ctx,br.scratch); destroyAS(ctx,br.as); destroyBuffer(ctx,br.indices); destroyBuffer(ctx,br.vertices); }
        if (fence) vkDestroyFence(ctx.device,fence,nullptr); if (commandPool) vkDestroyCommandPool(ctx.device,commandPool,nullptr); vkDestroyDevice(ctx.device,nullptr); vkDestroyInstance(ctx.instance,nullptr);
        return totalMismatch==0 ? 0 : 3;
    } catch (const std::exception& e) {
        std::cerr<<"P15_SCENE_RAY_ERROR="<<e.what()<<'\n';
        if (ctx.device) {
            vkDeviceWaitIdle(ctx.device);
            if (queryPool) vkDestroyQueryPool(ctx.device,queryPool,nullptr); if (rtPipeline) vkDestroyPipeline(ctx.device,rtPipeline,nullptr); if (queryPipeline) vkDestroyPipeline(ctx.device,queryPipeline,nullptr);
            if (hitShader) vkDestroyShaderModule(ctx.device,hitShader,nullptr); if (missShader) vkDestroyShaderModule(ctx.device,missShader,nullptr); if (raygenShader) vkDestroyShaderModule(ctx.device,raygenShader,nullptr); if (queryShader) vkDestroyShaderModule(ctx.device,queryShader,nullptr);
            if (pipelineLayout) vkDestroyPipelineLayout(ctx.device,pipelineLayout,nullptr); if (descriptorPool) vkDestroyDescriptorPool(ctx.device,descriptorPool,nullptr); if (descriptorLayout) vkDestroyDescriptorSetLayout(ctx.device,descriptorLayout,nullptr);
            destroyBuffer(ctx,sbt); destroyBuffer(ctx,resultReadback); destroyBuffer(ctx,resultDevice); destroyBuffer(ctx,rayDevice); destroyBuffer(ctx,rayUpload); destroyBuffer(ctx,tlasScratch); destroyBuffer(ctx,instancesBuffer); destroyAS(ctx,tlas);
            for (auto& br:blases) { destroyBuffer(ctx,br.scratch); destroyAS(ctx,br.as); destroyBuffer(ctx,br.indices); destroyBuffer(ctx,br.vertices); }
            if (fence) vkDestroyFence(ctx.device,fence,nullptr); if (commandPool) vkDestroyCommandPool(ctx.device,commandPool,nullptr); vkDestroyDevice(ctx.device,nullptr);
        }
        if (ctx.instance) vkDestroyInstance(ctx.instance,nullptr);
        return 1;
    }
}
