#include <vulkan/vulkan.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <unistd.h>

#if __has_include(<linux/dma-buf.h>)
#include <linux/dma-buf.h>
#define P22_HAVE_DMA_BUF_UAPI 1
#else
#define P22_HAVE_DMA_BUF_UAPI 0
#endif

namespace {

constexpr uint32_t kAmdVendor = 0x1002;
constexpr uint32_t kRx7800XtDevice = 0x747e;
constexpr VkBufferUsageFlags kP19PointUsage =
    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
    VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
    VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;

struct Result {
    bool exactGpu = false;
    bool bufferDeviceAddress = false;
    uint32_t vendorId = 0;
    uint32_t deviceId = 0;
    std::string deviceName;

    bool extExternalMemoryFd = false;
    bool extDmaBuf = false;
    bool dmaBufFeatureExportable = false;
    bool dmaBufFeatureImportable = false;
    bool dmaBufCompatibleHandle = false;
    bool actualExport = false;
    bool actualImport = false;
    uint64_t allocationBytes = 0;
    uint32_t sourceMemoryType = UINT32_MAX;
    uint32_t importMemoryType = UINT32_MAX;
    uint32_t importMemoryTypeBits = 0;
    int64_t fstatSize = -1;
    int64_t seekEndSize = -1;

    bool dmaBufUapiHeader = P22_HAVE_DMA_BUF_UAPI != 0;
    bool syncFileMacros = false;
    bool syncFileExport = false;
    bool syncFileImport = false;
    int syncFileExportErrno = 0;
    int syncFileImportErrno = 0;

    std::string drmRenderNode;
    bool libdrmLoaded = false;
    bool drmTimelineSymbols = false;
    bool drmSyncobjCreated = false;
    bool drmTimelineSignal = false;
    bool drmTimelineWait = false;
    int drmCreateErrno = 0;
    int drmSignalErrno = 0;
    int drmWaitErrno = 0;

    std::string fatalStage;
    int fatalCode = 0;
};

std::string jsonEscape(const std::string& in) {
    std::ostringstream out;
    for (unsigned char c : in) {
        switch (c) {
            case '\\': out << "\\\\"; break;
            case '"': out << "\\\""; break;
            case '\n': out << "\\n"; break;
            case '\r': out << "\\r"; break;
            case '\t': out << "\\t"; break;
            default:
                if (c < 0x20) {
                    out << "\\u" << std::hex << std::setw(4) << std::setfill('0')
                        << int(c) << std::dec;
                } else {
                    out << char(c);
                }
        }
    }
    return out.str();
}

void printResult(const Result& r) {
    auto b = [](bool v) { return v ? "true" : "false"; };
    std::cout
        << "P22_LINUX_NATIVE_CAPS={"
        << "\"exact_gpu\":" << b(r.exactGpu)
        << ",\"buffer_device_address\":" << b(r.bufferDeviceAddress)
        << ",\"vendor_id\":" << r.vendorId
        << ",\"device_id\":" << r.deviceId
        << ",\"device_name\":\"" << jsonEscape(r.deviceName) << "\""
        << ",\"ext_external_memory_fd\":" << b(r.extExternalMemoryFd)
        << ",\"ext_external_memory_dma_buf\":" << b(r.extDmaBuf)
        << ",\"dma_buf_feature_exportable\":" << b(r.dmaBufFeatureExportable)
        << ",\"dma_buf_feature_importable\":" << b(r.dmaBufFeatureImportable)
        << ",\"dma_buf_compatible_handle\":" << b(r.dmaBufCompatibleHandle)
        << ",\"actual_dma_buf_export\":" << b(r.actualExport)
        << ",\"actual_dma_buf_import\":" << b(r.actualImport)
        << ",\"allocation_bytes\":" << r.allocationBytes
        << ",\"source_memory_type\":" << r.sourceMemoryType
        << ",\"import_memory_type\":" << r.importMemoryType
        << ",\"import_memory_type_bits\":" << r.importMemoryTypeBits
        << ",\"fd_fstat_size\":" << r.fstatSize
        << ",\"fd_seek_end_size\":" << r.seekEndSize
        << ",\"dma_buf_uapi_header\":" << b(r.dmaBufUapiHeader)
        << ",\"sync_file_macros\":" << b(r.syncFileMacros)
        << ",\"sync_file_export\":" << b(r.syncFileExport)
        << ",\"sync_file_import\":" << b(r.syncFileImport)
        << ",\"sync_file_export_errno\":" << r.syncFileExportErrno
        << ",\"sync_file_import_errno\":" << r.syncFileImportErrno
        << ",\"drm_render_node\":\"" << jsonEscape(r.drmRenderNode) << "\""
        << ",\"libdrm_loaded\":" << b(r.libdrmLoaded)
        << ",\"drm_timeline_symbols\":" << b(r.drmTimelineSymbols)
        << ",\"drm_syncobj_created\":" << b(r.drmSyncobjCreated)
        << ",\"drm_timeline_signal\":" << b(r.drmTimelineSignal)
        << ",\"drm_timeline_wait\":" << b(r.drmTimelineWait)
        << ",\"drm_create_errno\":" << r.drmCreateErrno
        << ",\"drm_signal_errno\":" << r.drmSignalErrno
        << ",\"drm_wait_errno\":" << r.drmWaitErrno
        << ",\"fatal_stage\":\"" << jsonEscape(r.fatalStage) << "\""
        << ",\"fatal_code\":" << r.fatalCode
        << "}\n";
}

bool hasDeviceExtension(VkPhysicalDevice physical, const char* name) {
    uint32_t count = 0;
    if (vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, nullptr) != VK_SUCCESS)
        return false;
    std::vector<VkExtensionProperties> props(count);
    if (vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, props.data()) != VK_SUCCESS)
        return false;
    return std::any_of(props.begin(), props.end(), [&](const auto& p) {
        return std::strcmp(p.extensionName, name) == 0;
    });
}

uint32_t chooseQueueFamily(VkPhysicalDevice physical) {
    uint32_t count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, nullptr);
    std::vector<VkQueueFamilyProperties> props(count);
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, props.data());
    for (uint32_t i = 0; i < count; ++i) {
        if (props[i].queueCount > 0 &&
            (props[i].queueFlags & (VK_QUEUE_COMPUTE_BIT | VK_QUEUE_GRAPHICS_BIT)))
            return i;
    }
    for (uint32_t i = 0; i < count; ++i)
        if (props[i].queueCount > 0) return i;
    throw std::runtime_error("no Vulkan queue family");
}

uint32_t chooseMemoryType(VkPhysicalDevice physical, uint32_t bits,
                          VkMemoryPropertyFlags preferred) {
    VkPhysicalDeviceMemoryProperties props{};
    vkGetPhysicalDeviceMemoryProperties(physical, &props);
    uint32_t fallback = UINT32_MAX;
    for (uint32_t i = 0; i < props.memoryTypeCount; ++i) {
        if ((bits & (1u << i)) == 0) continue;
        if (fallback == UINT32_MAX) fallback = i;
        if ((props.memoryTypes[i].propertyFlags & preferred) == preferred) return i;
    }
    if (fallback == UINT32_MAX) throw std::runtime_error("no compatible Vulkan memory type");
    return fallback;
}

VkDevice createDevice(VkPhysicalDevice physical, uint32_t queueFamily,
                      const std::vector<const char*>& extensions) {
    float priority = 1.0f;
    VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    q.queueFamilyIndex = queueFamily;
    q.queueCount = 1;
    q.pQueuePriorities = &priority;
    VkPhysicalDeviceBufferDeviceAddressFeatures bda{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES};
    bda.bufferDeviceAddress = VK_TRUE;
    VkDeviceCreateInfo d{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    d.pNext = &bda;
    d.queueCreateInfoCount = 1;
    d.pQueueCreateInfos = &q;
    d.enabledExtensionCount = uint32_t(extensions.size());
    d.ppEnabledExtensionNames = extensions.data();
    VkDevice device = VK_NULL_HANDLE;
    VkResult rc = vkCreateDevice(physical, &d, nullptr, &device);
    if (rc != VK_SUCCESS) throw std::runtime_error("vkCreateDevice rc=" + std::to_string(rc));
    return device;
}

VkBuffer createExternalBuffer(VkDevice device, VkDeviceSize bytes) {
    VkExternalMemoryBufferCreateInfo ext{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
    ext.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.pNext = &ext;
    bi.size = bytes;
    bi.usage = kP19PointUsage;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkResult rc = vkCreateBuffer(device, &bi, nullptr, &buffer);
    if (rc != VK_SUCCESS) throw std::runtime_error("vkCreateBuffer(DMA_BUF) rc=" + std::to_string(rc));
    return buffer;
}

std::string readTrimmed(const std::filesystem::path& p) {
    std::ifstream in(p);
    std::string s;
    in >> s;
    return s;
}

uint32_t parseHex(const std::string& s) {
    return uint32_t(std::stoul(s, nullptr, 0));
}

std::string findExactRenderNode() {
    namespace fs = std::filesystem;
    const fs::path root("/sys/class/drm");
    std::error_code ec;
    if (!fs::exists(root, ec)) return {};
    for (const auto& entry : fs::directory_iterator(root, ec)) {
        if (ec) break;
        const std::string name = entry.path().filename().string();
        if (name.rfind("renderD", 0) != 0) continue;
        try {
            const auto vendor = parseHex(readTrimmed(entry.path() / "device/vendor"));
            const auto device = parseHex(readTrimmed(entry.path() / "device/device"));
            if (vendor == kAmdVendor && device == kRx7800XtDevice)
                return "/dev/dri/" + name;
        } catch (...) {
        }
    }
    return {};
}

void probeDrmTimeline(Result& r) {
    r.drmRenderNode = findExactRenderNode();
    if (r.drmRenderNode.empty()) return;
    int fd = ::open(r.drmRenderNode.c_str(), O_RDWR | O_CLOEXEC);
    if (fd < 0) {
        r.drmCreateErrno = errno;
        return;
    }
    void* lib = dlopen("libdrm.so.2", RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
        ::close(fd);
        return;
    }
    r.libdrmLoaded = true;

    using CreateFn = int (*)(int, uint32_t, uint32_t*);
    using DestroyFn = int (*)(int, uint32_t);
    using SignalFn = int (*)(int, const uint32_t*, uint64_t*, uint32_t);
    using WaitFn = int (*)(int, uint32_t*, uint64_t*, unsigned, int64_t, unsigned, uint32_t*);

    auto createFn = reinterpret_cast<CreateFn>(dlsym(lib, "drmSyncobjCreate"));
    auto destroyFn = reinterpret_cast<DestroyFn>(dlsym(lib, "drmSyncobjDestroy"));
    auto signalFn = reinterpret_cast<SignalFn>(dlsym(lib, "drmSyncobjTimelineSignal"));
    auto waitFn = reinterpret_cast<WaitFn>(dlsym(lib, "drmSyncobjTimelineWait"));
    r.drmTimelineSymbols = createFn && destroyFn && signalFn && waitFn;
    if (!r.drmTimelineSymbols) {
        dlclose(lib);
        ::close(fd);
        return;
    }

    uint32_t handle = 0;
    errno = 0;
    if (createFn(fd, 0, &handle) != 0) {
        r.drmCreateErrno = errno;
        dlclose(lib);
        ::close(fd);
        return;
    }
    r.drmSyncobjCreated = true;

    uint32_t handles[1] = {handle};
    uint64_t points[1] = {7};
    errno = 0;
    if (signalFn(fd, handles, points, 1) == 0) {
        r.drmTimelineSignal = true;
    } else {
        r.drmSignalErrno = errno;
    }

    if (r.drmTimelineSignal) {
        uint32_t first = UINT32_MAX;
        errno = 0;
        if (waitFn(fd, handles, points, 1, 0, 0, &first) == 0) {
            r.drmTimelineWait = true;
        } else {
            r.drmWaitErrno = errno;
        }
    }

    destroyFn(fd, handle);
    dlclose(lib);
    ::close(fd);
}

void probeSyncFile(Result& r, int dmaBufFd) {
#if P22_HAVE_DMA_BUF_UAPI && defined(DMA_BUF_IOCTL_EXPORT_SYNC_FILE) && defined(DMA_BUF_IOCTL_IMPORT_SYNC_FILE)
    r.syncFileMacros = true;
    struct dma_buf_export_sync_file exported{};
    exported.flags = DMA_BUF_SYNC_RW;
    exported.fd = -1;
    errno = 0;
    if (::ioctl(dmaBufFd, DMA_BUF_IOCTL_EXPORT_SYNC_FILE, &exported) == 0 && exported.fd >= 0) {
        r.syncFileExport = true;
        struct dma_buf_import_sync_file imported{};
        imported.flags = DMA_BUF_SYNC_RW;
        imported.fd = exported.fd;
        errno = 0;
        if (::ioctl(dmaBufFd, DMA_BUF_IOCTL_IMPORT_SYNC_FILE, &imported) == 0) {
            r.syncFileImport = true;
        } else {
            r.syncFileImportErrno = errno;
        }
        ::close(exported.fd);
    } else {
        r.syncFileExportErrno = errno;
    }
#else
    (void)dmaBufFd;
#endif
}

} // namespace

int main() {
    Result result;
    VkInstance instance = VK_NULL_HANDLE;
    VkDevice sourceDevice = VK_NULL_HANDLE;
    VkDevice importDevice = VK_NULL_HANDLE;
    VkBuffer sourceBuffer = VK_NULL_HANDLE;
    VkBuffer importBuffer = VK_NULL_HANDLE;
    VkDeviceMemory sourceMemory = VK_NULL_HANDLE;
    VkDeviceMemory importMemory = VK_NULL_HANDLE;
    int exportedFd = -1;
    int importFd = -1;

    auto cleanup = [&]() {
        if (importDevice && importMemory) vkFreeMemory(importDevice, importMemory, nullptr);
        if (importDevice && importBuffer) vkDestroyBuffer(importDevice, importBuffer, nullptr);
        if (sourceDevice && sourceMemory) vkFreeMemory(sourceDevice, sourceMemory, nullptr);
        if (sourceDevice && sourceBuffer) vkDestroyBuffer(sourceDevice, sourceBuffer, nullptr);
        if (importDevice) vkDestroyDevice(importDevice, nullptr);
        if (sourceDevice) vkDestroyDevice(sourceDevice, nullptr);
        if (importFd >= 0) ::close(importFd);
        if (exportedFd >= 0) ::close(exportedFd);
        if (instance) vkDestroyInstance(instance, nullptr);
    };

    try {
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "isaac-radeon-p22-linux-native-caps";
        app.apiVersion = VK_API_VERSION_1_2;
        VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ci.pApplicationInfo = &app;
        VkResult rc = vkCreateInstance(&ci, nullptr, &instance);
        if (rc != VK_SUCCESS) throw std::runtime_error("vkCreateInstance rc=" + std::to_string(rc));

        uint32_t physicalCount = 0;
        rc = vkEnumeratePhysicalDevices(instance, &physicalCount, nullptr);
        if (rc != VK_SUCCESS || physicalCount == 0)
            throw std::runtime_error("no Vulkan physical devices");
        std::vector<VkPhysicalDevice> physicals(physicalCount);
        vkEnumeratePhysicalDevices(instance, &physicalCount, physicals.data());
        VkPhysicalDevice physical = VK_NULL_HANDLE;
        for (auto candidate : physicals) {
            VkPhysicalDeviceProperties p{};
            vkGetPhysicalDeviceProperties(candidate, &p);
            if (p.vendorID == kAmdVendor && p.deviceID == kRx7800XtDevice) {
                physical = candidate;
                result.vendorId = p.vendorID;
                result.deviceId = p.deviceID;
                result.deviceName = p.deviceName;
                result.exactGpu = true;
                break;
            }
        }
        if (!physical) {
            throw std::runtime_error("exact RX 7800 XT Vulkan device 1002:747e not found");
        }

        VkPhysicalDeviceBufferDeviceAddressFeatures bdaSupport{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES};
        VkPhysicalDeviceFeatures2 featureQuery{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        featureQuery.pNext = &bdaSupport;
        vkGetPhysicalDeviceFeatures2(physical, &featureQuery);
        result.bufferDeviceAddress = bdaSupport.bufferDeviceAddress == VK_TRUE;

        result.extExternalMemoryFd = hasDeviceExtension(physical, VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME);
        result.extDmaBuf = hasDeviceExtension(physical, VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME);

        VkPhysicalDeviceExternalBufferInfo externalInfo{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO};
        externalInfo.usage = kP19PointUsage;
        externalInfo.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
        VkExternalBufferProperties externalProps{
            VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES};
        vkGetPhysicalDeviceExternalBufferProperties(physical, &externalInfo, &externalProps);
        const auto features = externalProps.externalMemoryProperties.externalMemoryFeatures;
        result.dmaBufFeatureExportable =
            (features & VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT) != 0;
        result.dmaBufFeatureImportable =
            (features & VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT) != 0;
        result.dmaBufCompatibleHandle =
            (externalProps.externalMemoryProperties.compatibleHandleTypes &
             VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT) != 0;

        if (!result.bufferDeviceAddress || !result.extExternalMemoryFd || !result.extDmaBuf ||
            !result.dmaBufFeatureExportable || !result.dmaBufFeatureImportable ||
            !result.dmaBufCompatibleHandle) {
            result.fatalStage = "capability_absent_before_allocation";
            probeDrmTimeline(result);
            printResult(result);
            cleanup();
            return 0;
        }

        const uint32_t queueFamily = chooseQueueFamily(physical);
        const std::vector<const char*> extensions = {
            VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,
            VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME,
        };
        sourceDevice = createDevice(physical, queueFamily, extensions);
        importDevice = createDevice(physical, queueFamily, extensions);

        constexpr VkDeviceSize bytes = 4u * 1024u * 1024u;
        sourceBuffer = createExternalBuffer(sourceDevice, bytes);
        VkMemoryRequirements sourceReq{};
        vkGetBufferMemoryRequirements(sourceDevice, sourceBuffer, &sourceReq);
        result.allocationBytes = sourceReq.size;
        result.sourceMemoryType = chooseMemoryType(
            physical, sourceReq.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

        VkExportMemoryAllocateInfo exportInfo{
            VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO};
        exportInfo.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
        VkMemoryAllocateFlagsInfo sourceFlags{
            VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
        sourceFlags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        sourceFlags.pNext = &exportInfo;
        VkMemoryAllocateInfo sourceAlloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        sourceAlloc.pNext = &sourceFlags;
        sourceAlloc.allocationSize = sourceReq.size;
        sourceAlloc.memoryTypeIndex = result.sourceMemoryType;
        rc = vkAllocateMemory(sourceDevice, &sourceAlloc, nullptr, &sourceMemory);
        if (rc != VK_SUCCESS)
            throw std::runtime_error("vkAllocateMemory(export DMA_BUF) rc=" + std::to_string(rc));
        rc = vkBindBufferMemory(sourceDevice, sourceBuffer, sourceMemory, 0);
        if (rc != VK_SUCCESS)
            throw std::runtime_error("vkBindBufferMemory(export DMA_BUF) rc=" + std::to_string(rc));

        auto getMemoryFd = reinterpret_cast<PFN_vkGetMemoryFdKHR>(
            vkGetDeviceProcAddr(sourceDevice, "vkGetMemoryFdKHR"));
        auto getMemoryFdProps = reinterpret_cast<PFN_vkGetMemoryFdPropertiesKHR>(
            vkGetDeviceProcAddr(importDevice, "vkGetMemoryFdPropertiesKHR"));
        if (!getMemoryFd || !getMemoryFdProps)
            throw std::runtime_error("external-memory FD entry points missing");

        VkMemoryGetFdInfoKHR fdInfo{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR};
        fdInfo.memory = sourceMemory;
        fdInfo.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
        rc = getMemoryFd(sourceDevice, &fdInfo, &exportedFd);
        if (rc != VK_SUCCESS || exportedFd < 0)
            throw std::runtime_error("vkGetMemoryFdKHR(DMA_BUF) rc=" + std::to_string(rc));
        result.actualExport = true;

        struct stat st{};
        if (::fstat(exportedFd, &st) == 0) result.fstatSize = st.st_size;
        errno = 0;
        off_t end = ::lseek(exportedFd, 0, SEEK_END);
        if (end >= 0) result.seekEndSize = end;
        (void)::lseek(exportedFd, 0, SEEK_SET);

        VkMemoryFdPropertiesKHR fdProps{VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR};
        rc = getMemoryFdProps(importDevice,
                              VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
                              exportedFd, &fdProps);
        if (rc != VK_SUCCESS)
            throw std::runtime_error("vkGetMemoryFdPropertiesKHR(DMA_BUF) rc=" + std::to_string(rc));
        result.importMemoryTypeBits = fdProps.memoryTypeBits;

        importBuffer = createExternalBuffer(importDevice, bytes);
        VkMemoryRequirements importReq{};
        vkGetBufferMemoryRequirements(importDevice, importBuffer, &importReq);
        const uint32_t importBits = importReq.memoryTypeBits & fdProps.memoryTypeBits;
        result.importMemoryType = chooseMemoryType(
            physical, importBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

        importFd = ::dup(exportedFd);
        if (importFd < 0) throw std::runtime_error("dup(DMA_BUF) failed");
        VkImportMemoryFdInfoKHR importInfo{VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR};
        importInfo.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
        importInfo.fd = importFd;
        VkMemoryAllocateFlagsInfo importFlags{
            VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
        importFlags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        importFlags.pNext = &importInfo;
        VkMemoryAllocateInfo importAlloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        importAlloc.pNext = &importFlags;
        importAlloc.allocationSize = importReq.size;
        importAlloc.memoryTypeIndex = result.importMemoryType;
        rc = vkAllocateMemory(importDevice, &importAlloc, nullptr, &importMemory);
        if (rc != VK_SUCCESS)
            throw std::runtime_error("vkAllocateMemory(import DMA_BUF) rc=" + std::to_string(rc));
        importFd = -1; // consumed by successful Vulkan import
        rc = vkBindBufferMemory(importDevice, importBuffer, importMemory, 0);
        if (rc != VK_SUCCESS)
            throw std::runtime_error("vkBindBufferMemory(import DMA_BUF) rc=" + std::to_string(rc));
        result.actualImport = true;

        probeSyncFile(result, exportedFd);
        probeDrmTimeline(result);
        printResult(result);
        cleanup();
        return 0;
    } catch (const std::exception& e) {
        result.fatalStage = e.what();
        result.fatalCode = errno;
        probeDrmTimeline(result);
        printResult(result);
        cleanup();
        return 2;
    }
}
