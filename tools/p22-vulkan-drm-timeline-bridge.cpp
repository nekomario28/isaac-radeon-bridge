#include <vulkan/vulkan.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <ctime>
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
#include <unistd.h>

namespace {

constexpr uint32_t kAmdVendor = 0x1002;
constexpr uint32_t kRx7800XtDevice = 0x747e;

struct Result {
    bool exactGpu = false;
    std::string deviceName;
    bool timelineFeature = false;
    bool externalSemaphoreFd = false;
    bool opaqueFdExportable = false;
    bool opaqueFdImportable = false;
    bool semaphoreCreated = false;
    bool semaphoreFdExported = false;
    std::string drmRenderNode;
    bool libdrmLoaded = false;
    bool fdToHandleSymbol = false;
    bool timelineSymbols = false;
    bool wholeSyncobjImported = false;
    int wholeSyncobjImportErrno = 0;
    bool vulkanQueueSignal7 = false;
    bool drmWait7 = false;
    int drmWait7Errno = 0;
    bool drmSignal9 = false;
    int drmSignal9Errno = 0;
    bool vulkanWait9 = false;
    uint64_t vulkanCounterAfterDrmSignal = 0;
    bool sharedTimelineBidirectional = false;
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
        << "P22_VULKAN_DRM_TIMELINE_BRIDGE={"
        << "\"exact_gpu\":" << b(r.exactGpu)
        << ",\"device_name\":\"" << jsonEscape(r.deviceName) << "\""
        << ",\"timeline_feature\":" << b(r.timelineFeature)
        << ",\"external_semaphore_fd\":" << b(r.externalSemaphoreFd)
        << ",\"opaque_fd_exportable\":" << b(r.opaqueFdExportable)
        << ",\"opaque_fd_importable\":" << b(r.opaqueFdImportable)
        << ",\"semaphore_created\":" << b(r.semaphoreCreated)
        << ",\"semaphore_fd_exported\":" << b(r.semaphoreFdExported)
        << ",\"drm_render_node\":\"" << jsonEscape(r.drmRenderNode) << "\""
        << ",\"libdrm_loaded\":" << b(r.libdrmLoaded)
        << ",\"fd_to_handle_symbol\":" << b(r.fdToHandleSymbol)
        << ",\"timeline_symbols\":" << b(r.timelineSymbols)
        << ",\"whole_syncobj_imported\":" << b(r.wholeSyncobjImported)
        << ",\"whole_syncobj_import_errno\":" << r.wholeSyncobjImportErrno
        << ",\"vulkan_queue_signal_7\":" << b(r.vulkanQueueSignal7)
        << ",\"drm_wait_7\":" << b(r.drmWait7)
        << ",\"drm_wait_7_errno\":" << r.drmWait7Errno
        << ",\"drm_signal_9\":" << b(r.drmSignal9)
        << ",\"drm_signal_9_errno\":" << r.drmSignal9Errno
        << ",\"vulkan_wait_9\":" << b(r.vulkanWait9)
        << ",\"vulkan_counter_after_drm_signal\":" << r.vulkanCounterAfterDrmSignal
        << ",\"shared_timeline_bidirectional\":" << b(r.sharedTimelineBidirectional)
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
        if (props[i].queueCount > 0 && (props[i].queueFlags & VK_QUEUE_COMPUTE_BIT))
            return i;
    }
    for (uint32_t i = 0; i < count; ++i) if (props[i].queueCount > 0) return i;
    throw std::runtime_error("no Vulkan queue family");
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
            if (parseHex(readTrimmed(entry.path() / "device/vendor")) == kAmdVendor &&
                parseHex(readTrimmed(entry.path() / "device/device")) == kRx7800XtDevice)
                return "/dev/dri/" + name;
        } catch (...) {
        }
    }
    return {};
}

} // namespace

int main() {
    Result result;
    VkInstance instance = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkSemaphore timeline = VK_NULL_HANDLE;
    int semaphoreFd = -1;
    int drmFd = -1;
    void* libdrm = nullptr;
    uint32_t syncobjHandle = 0;

    using FDToHandleFn = int (*)(int, int, uint32_t*);
    using DestroyFn = int (*)(int, uint32_t);
    using TimelineSignalFn = int (*)(int, const uint32_t*, uint64_t*, uint32_t);
    using TimelineWaitFn = int (*)(int, uint32_t*, uint64_t*, unsigned, int64_t, unsigned, uint32_t*);
    FDToHandleFn fdToHandle = nullptr;
    DestroyFn destroy = nullptr;
    TimelineSignalFn timelineSignal = nullptr;
    TimelineWaitFn timelineWait = nullptr;

    auto cleanup = [&]() {
        if (syncobjHandle && destroy && drmFd >= 0) destroy(drmFd, syncobjHandle);
        if (libdrm) dlclose(libdrm);
        if (drmFd >= 0) ::close(drmFd);
        if (semaphoreFd >= 0) ::close(semaphoreFd);
        if (device && timeline) vkDestroySemaphore(device, timeline, nullptr);
        if (device) vkDestroyDevice(device, nullptr);
        if (instance) vkDestroyInstance(instance, nullptr);
    };

    try {
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "isaac-radeon-p22-vulkan-drm-timeline-bridge";
        app.apiVersion = VK_API_VERSION_1_2;
        VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ci.pApplicationInfo = &app;
        VkResult rc = vkCreateInstance(&ci, nullptr, &instance);
        if (rc != VK_SUCCESS) throw std::runtime_error("vkCreateInstance rc=" + std::to_string(rc));

        uint32_t physicalCount = 0;
        rc = vkEnumeratePhysicalDevices(instance, &physicalCount, nullptr);
        if (rc != VK_SUCCESS || physicalCount == 0) throw std::runtime_error("no Vulkan physical devices");
        std::vector<VkPhysicalDevice> physicals(physicalCount);
        vkEnumeratePhysicalDevices(instance, &physicalCount, physicals.data());
        VkPhysicalDevice physical = VK_NULL_HANDLE;
        for (auto candidate : physicals) {
            VkPhysicalDeviceProperties p{};
            vkGetPhysicalDeviceProperties(candidate, &p);
            if (p.vendorID == kAmdVendor && p.deviceID == kRx7800XtDevice) {
                physical = candidate;
                result.exactGpu = true;
                result.deviceName = p.deviceName;
                break;
            }
        }
        if (!physical) throw std::runtime_error("exact RX 7800 XT Vulkan device 1002:747e not found");

        VkPhysicalDeviceTimelineSemaphoreFeatures timelineFeatures{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES};
        VkPhysicalDeviceFeatures2 features2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        features2.pNext = &timelineFeatures;
        vkGetPhysicalDeviceFeatures2(physical, &features2);
        result.timelineFeature = timelineFeatures.timelineSemaphore == VK_TRUE;
        result.externalSemaphoreFd = hasDeviceExtension(
            physical, VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME);

        VkPhysicalDeviceExternalSemaphoreInfo externalInfo{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_SEMAPHORE_INFO};
        externalInfo.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
        VkExternalSemaphoreProperties externalProps{
            VK_STRUCTURE_TYPE_EXTERNAL_SEMAPHORE_PROPERTIES};
        vkGetPhysicalDeviceExternalSemaphoreProperties(physical, &externalInfo, &externalProps);
        result.opaqueFdExportable =
            (externalProps.externalSemaphoreFeatures & VK_EXTERNAL_SEMAPHORE_FEATURE_EXPORTABLE_BIT) != 0;
        result.opaqueFdImportable =
            (externalProps.externalSemaphoreFeatures & VK_EXTERNAL_SEMAPHORE_FEATURE_IMPORTABLE_BIT) != 0;

        if (!result.timelineFeature || !result.externalSemaphoreFd ||
            !result.opaqueFdExportable || !result.opaqueFdImportable) {
            result.fatalStage = "base_vulkan_timeline_capability_absent";
            printResult(result);
            cleanup();
            return 0;
        }

        const uint32_t queueFamily = chooseQueueFamily(physical);
        float priority = 1.0f;
        VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        q.queueFamilyIndex = queueFamily;
        q.queueCount = 1;
        q.pQueuePriorities = &priority;
        const char* extensions[] = {VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME};
        VkPhysicalDeviceTimelineSemaphoreFeatures enableTimeline{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES};
        enableTimeline.timelineSemaphore = VK_TRUE;
        VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        di.pNext = &enableTimeline;
        di.queueCreateInfoCount = 1;
        di.pQueueCreateInfos = &q;
        di.enabledExtensionCount = 1;
        di.ppEnabledExtensionNames = extensions;
        rc = vkCreateDevice(physical, &di, nullptr, &device);
        if (rc != VK_SUCCESS) throw std::runtime_error("vkCreateDevice rc=" + std::to_string(rc));
        VkQueue queue = VK_NULL_HANDLE;
        vkGetDeviceQueue(device, queueFamily, 0, &queue);

        VkSemaphoreTypeCreateInfo typeInfo{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
        typeInfo.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        typeInfo.initialValue = 0;
        VkExportSemaphoreCreateInfo exportInfo{
            VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO};
        exportInfo.pNext = &typeInfo;
        exportInfo.handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
        VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        si.pNext = &exportInfo;
        rc = vkCreateSemaphore(device, &si, nullptr, &timeline);
        if (rc != VK_SUCCESS) throw std::runtime_error("vkCreateSemaphore rc=" + std::to_string(rc));
        result.semaphoreCreated = true;

        auto getSemaphoreFd = reinterpret_cast<PFN_vkGetSemaphoreFdKHR>(
            vkGetDeviceProcAddr(device, "vkGetSemaphoreFdKHR"));
        if (!getSemaphoreFd) throw std::runtime_error("vkGetSemaphoreFdKHR missing");
        VkSemaphoreGetFdInfoKHR fdInfo{VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR};
        fdInfo.semaphore = timeline;
        fdInfo.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
        rc = getSemaphoreFd(device, &fdInfo, &semaphoreFd);
        if (rc != VK_SUCCESS || semaphoreFd < 0)
            throw std::runtime_error("vkGetSemaphoreFdKHR rc=" + std::to_string(rc));
        result.semaphoreFdExported = true;

        result.drmRenderNode = findExactRenderNode();
        if (result.drmRenderNode.empty()) {
            result.fatalStage = "exact_drm_render_node_missing";
            printResult(result);
            cleanup();
            return 0;
        }
        drmFd = ::open(result.drmRenderNode.c_str(), O_RDWR | O_CLOEXEC);
        if (drmFd < 0) {
            result.fatalStage = "open_drm_render_node_failed";
            result.fatalCode = errno;
            printResult(result);
            cleanup();
            return 0;
        }
        libdrm = dlopen("libdrm.so.2", RTLD_NOW | RTLD_LOCAL);
        if (!libdrm) {
            result.fatalStage = "libdrm_load_failed";
            printResult(result);
            cleanup();
            return 0;
        }
        result.libdrmLoaded = true;
        fdToHandle = reinterpret_cast<FDToHandleFn>(dlsym(libdrm, "drmSyncobjFDToHandle"));
        destroy = reinterpret_cast<DestroyFn>(dlsym(libdrm, "drmSyncobjDestroy"));
        timelineSignal = reinterpret_cast<TimelineSignalFn>(dlsym(libdrm, "drmSyncobjTimelineSignal"));
        timelineWait = reinterpret_cast<TimelineWaitFn>(dlsym(libdrm, "drmSyncobjTimelineWait"));
        result.fdToHandleSymbol = fdToHandle && destroy;
        result.timelineSymbols = timelineSignal && timelineWait;
        if (!result.fdToHandleSymbol || !result.timelineSymbols) {
            result.fatalStage = "required_libdrm_syncobj_symbol_missing";
            printResult(result);
            cleanup();
            return 0;
        }

        errno = 0;
        if (fdToHandle(drmFd, semaphoreFd, &syncobjHandle) != 0 || syncobjHandle == 0) {
            result.wholeSyncobjImportErrno = errno;
            printResult(result);
            cleanup();
            return 0;
        }
        result.wholeSyncobjImported = true;

        uint64_t signal7 = 7;
        VkTimelineSemaphoreSubmitInfo timelineSubmit{
            VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
        timelineSubmit.signalSemaphoreValueCount = 1;
        timelineSubmit.pSignalSemaphoreValues = &signal7;
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.pNext = &timelineSubmit;
        submit.signalSemaphoreCount = 1;
        submit.pSignalSemaphores = &timeline;
        rc = vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE);
        if (rc != VK_SUCCESS) throw std::runtime_error("vkQueueSubmit(signal 7) rc=" + std::to_string(rc));
        result.vulkanQueueSignal7 = true;

        uint32_t handles[1] = {syncobjHandle};
        uint64_t points[1] = {7};
        uint32_t first = UINT32_MAX;
        timespec now{};
        if (clock_gettime(CLOCK_MONOTONIC, &now) != 0)
            throw std::runtime_error("clock_gettime(CLOCK_MONOTONIC) failed");
        const int64_t drmWaitDeadlineNs =
            static_cast<int64_t>(now.tv_sec) * 1'000'000'000LL + now.tv_nsec + 5'000'000'000LL;
        errno = 0;
        if (timelineWait(drmFd, handles, points, 1, drmWaitDeadlineNs, 0, &first) == 0) {
            result.drmWait7 = true;
        } else {
            result.drmWait7Errno = errno;
        }

        points[0] = 9;
        errno = 0;
        if (timelineSignal(drmFd, handles, points, 1) == 0) {
            result.drmSignal9 = true;
        } else {
            result.drmSignal9Errno = errno;
        }

        if (result.drmSignal9) {
            VkSemaphoreWaitInfo waitInfo{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
            waitInfo.semaphoreCount = 1;
            waitInfo.pSemaphores = &timeline;
            uint64_t wait9 = 9;
            waitInfo.pValues = &wait9;
            rc = vkWaitSemaphores(device, &waitInfo, 5'000'000'000ULL);
            result.vulkanWait9 = rc == VK_SUCCESS;
            uint64_t counter = 0;
            if (vkGetSemaphoreCounterValue(device, timeline, &counter) == VK_SUCCESS)
                result.vulkanCounterAfterDrmSignal = counter;
        }

        result.sharedTimelineBidirectional =
            result.wholeSyncobjImported && result.vulkanQueueSignal7 && result.drmWait7 &&
            result.drmSignal9 && result.vulkanWait9 && result.vulkanCounterAfterDrmSignal >= 9;
        printResult(result);
        cleanup();
        return 0;
    } catch (const std::exception& e) {
        result.fatalStage = e.what();
        result.fatalCode = errno;
        printResult(result);
        cleanup();
        return 2;
    }
}
