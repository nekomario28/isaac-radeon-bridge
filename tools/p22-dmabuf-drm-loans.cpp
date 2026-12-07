#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <dlfcn.h>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include <sys/stat.h>
#include <unistd.h>

namespace {

constexpr uint32_t kAmdVendor = 0x1002;
constexpr uint32_t kRx7800XtDevice = 0x747e;
constexpr uint32_t kSlotCount = 3;
constexpr VkDeviceSize kPayloadBytes = 1024u * 1024u;
constexpr VkBufferUsageFlags kPayloadUsage =
    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
    VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
    VK_BUFFER_USAGE_TRANSFER_DST_BIT |
    VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;

void check(VkResult rc, const char* what) {
    if (rc != VK_SUCCESS)
        throw std::runtime_error(std::string(what) + " rc=" + std::to_string(int(rc)));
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

bool hasDeviceExtension(VkPhysicalDevice physical, const char* name) {
    uint32_t count = 0;
    check(vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, nullptr),
          "vkEnumerateDeviceExtensionProperties(count)");
    std::vector<VkExtensionProperties> props(count);
    check(vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, props.data()),
          "vkEnumerateDeviceExtensionProperties(list)");
    return std::any_of(props.begin(), props.end(), [&](const auto& p) {
        return std::strcmp(p.extensionName, name) == 0;
    });
}

uint32_t chooseQueueFamily(VkPhysicalDevice physical) {
    uint32_t count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, nullptr);
    std::vector<VkQueueFamilyProperties> props(count);
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, props.data());
    for (uint32_t i = 0; i < count; ++i)
        if (props[i].queueCount && (props[i].queueFlags & VK_QUEUE_COMPUTE_BIT)) return i;
    for (uint32_t i = 0; i < count; ++i)
        if (props[i].queueCount) return i;
    throw std::runtime_error("no Vulkan queue family");
}

uint32_t chooseMemoryType(VkPhysicalDevice physical, uint32_t bits,
                          VkMemoryPropertyFlags required,
                          VkMemoryPropertyFlags preferred = 0) {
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
    if (fallback == UINT32_MAX) throw std::runtime_error("no compatible memory type");
    return fallback;
}

struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    VkMemoryPropertyFlags properties = 0;
    void* mapped = nullptr;
};

struct Token {
    uint32_t slot = 0;
    uint64_t sequence = 0;
    uint64_t generation = 0;
};

struct Result {
    bool exactGpu = false;
    std::string deviceName;
    std::string drmRenderNode;
    bool dmaBufMemory = false;
    bool drmSharedTimeline = false;
    bool bdaProducerNonzero = false;
    bool bdaConsumerNonzero = false;
    bool threeLoans = false;
    bool fourthBlocked = false;
    bool outOfOrder201 = false;
    bool checksumExact = false;
    bool reuseBeforeCollectBlocked = false;
    bool explicitCollectReleased = false;
    bool staleRejected = false;
    bool cancellationSafe = false;
    bool allocationStable = false;
    bool noGlobalIdle = true;
    uint64_t consumedFrames = 0;
    uint64_t cancelledFrames = 0;
    uint64_t peakActiveLoans = 0;
    uint64_t backpressureEvents = 0;
    uint64_t collectCalls = 0;
    uint64_t drmReadyWaits = 0;
    uint64_t drmCompletionSignals = 0;
    uint64_t producerPayloadReadbackBytes = 0;
    uint64_t consumerEvidenceReadbackBytes = 0;
    uint64_t externalAllocationEvents = 0;
    uint64_t finalActiveLoans = 0;
    uint64_t finalPendingRetire = 0;
    uint64_t finalRetireValue = 0;
    std::string fatalStage;
};

void printResult(const Result& r) {
    auto b = [](bool v) { return v ? "true" : "false"; };
    std::cout << "P22_DMABUF_DRM_LOANS={"
              << "\"exact_gpu\":" << b(r.exactGpu)
              << ",\"device_name\":\"" << r.deviceName << "\""
              << ",\"drm_render_node\":\"" << r.drmRenderNode << "\""
              << ",\"dma_buf_memory\":" << b(r.dmaBufMemory)
              << ",\"drm_shared_timeline\":" << b(r.drmSharedTimeline)
              << ",\"bda_producer_nonzero\":" << b(r.bdaProducerNonzero)
              << ",\"bda_consumer_nonzero\":" << b(r.bdaConsumerNonzero)
              << ",\"three_loans\":" << b(r.threeLoans)
              << ",\"fourth_blocked\":" << b(r.fourthBlocked)
              << ",\"out_of_order_2_0_1\":" << b(r.outOfOrder201)
              << ",\"checksum_exact\":" << b(r.checksumExact)
              << ",\"reuse_before_collect_blocked\":" << b(r.reuseBeforeCollectBlocked)
              << ",\"explicit_collect_released\":" << b(r.explicitCollectReleased)
              << ",\"stale_rejected\":" << b(r.staleRejected)
              << ",\"cancellation_safe\":" << b(r.cancellationSafe)
              << ",\"allocation_stable\":" << b(r.allocationStable)
              << ",\"no_global_idle\":" << b(r.noGlobalIdle)
              << ",\"consumed_frames\":" << r.consumedFrames
              << ",\"cancelled_frames\":" << r.cancelledFrames
              << ",\"peak_active_loans\":" << r.peakActiveLoans
              << ",\"backpressure_events\":" << r.backpressureEvents
              << ",\"collect_calls\":" << r.collectCalls
              << ",\"drm_ready_waits\":" << r.drmReadyWaits
              << ",\"drm_completion_signals\":" << r.drmCompletionSignals
              << ",\"producer_payload_readback_bytes\":" << r.producerPayloadReadbackBytes
              << ",\"consumer_evidence_readback_bytes\":" << r.consumerEvidenceReadbackBytes
              << ",\"external_allocation_events\":" << r.externalAllocationEvents
              << ",\"final_active_loans\":" << r.finalActiveLoans
              << ",\"final_pending_retire\":" << r.finalPendingRetire
              << ",\"final_retire_value\":" << r.finalRetireValue
              << ",\"fatal_stage\":\"" << r.fatalStage << "\"}\n";
}

class Prototype {
public:
    explicit Prototype(Result& result) : r_(result) { init(); }
    ~Prototype() { cleanup(); }

    Token submit() {
        uint32_t slot = UINT32_MAX;
        for (uint32_t i = 0; i < kSlotCount; ++i) {
            if (!slots_[i].busy) { slot = i; break; }
        }
        if (slot == UINT32_MAX) {
            ++r_.backpressureEvents;
            throw std::runtime_error("POOL_FULL");
        }
        auto& s = slots_[slot];
        s.busy = true;
        s.completed = false;
        s.cancelled = false;
        s.reacquireScheduled = false;
        s.sequence = ++nextSequence_;
        s.generation = ++s.nextGeneration;
        s.readyValue = s.generation * 2u - 1u;
        s.completionValue = s.generation * 2u;
        s.retireValue = 0;
        s.pattern = 0x5a000000u ^ uint32_t(s.sequence * 0x01010101u);
        ++activeLoans_;
        r_.peakActiveLoans = std::max(r_.peakActiveLoans, activeLoans_);

        check(vkResetCommandBuffer(s.producerCmd, 0), "vkResetCommandBuffer(producer fill/release)");
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        check(vkBeginCommandBuffer(s.producerCmd, &begin), "vkBeginCommandBuffer(producer fill/release)");
        vkCmdFillBuffer(s.producerCmd, s.producer.buffer, 0, kPayloadBytes, s.pattern);
        VkBufferMemoryBarrier release{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
        release.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        release.dstAccessMask = 0;
        release.srcQueueFamilyIndex = queueFamily_;
        release.dstQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL;
        release.buffer = s.producer.buffer;
        release.offset = 0;
        release.size = kPayloadBytes;
        vkCmdPipelineBarrier(s.producerCmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                             0, 0, nullptr, 1, &release, 0, nullptr);
        check(vkEndCommandBuffer(s.producerCmd), "vkEndCommandBuffer(producer fill/release)");

        uint64_t signalValue = s.readyValue;
        VkTimelineSemaphoreSubmitInfo timeline{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
        timeline.signalSemaphoreValueCount = 1;
        timeline.pSignalSemaphoreValues = &signalValue;
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.pNext = &timeline;
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &s.producerCmd;
        submit.signalSemaphoreCount = 1;
        submit.pSignalSemaphores = &s.timeline;
        check(vkQueueSubmit(producerQueue_, 1, &submit, VK_NULL_HANDLE),
              "vkQueueSubmit(producer fill/release)");
        return Token{slot, s.sequence, s.generation};
    }

    uint64_t consume(const Token& token) {
        auto& s = checked(token);
        drmWait(s, s.readyValue);
        consumerRoundTrip(s, true);
        drmSignal(s, s.completionValue);
        scheduleProducerReacquire(s);
        s.completed = true;
        ++r_.consumedFrames;
        const uint64_t words = kPayloadBytes / sizeof(uint32_t);
        const uint64_t expected = uint64_t(s.pattern) * words;
        if (!s.lastPayloadExact || s.lastChecksum != expected)
            throw std::runtime_error("consumer payload mismatch");
        return s.lastChecksum;
    }

    void cancel(const Token& token) {
        auto& s = checked(token);
        drmWait(s, s.readyValue);
        consumerRoundTrip(s, false);
        drmSignal(s, s.completionValue);
        scheduleProducerReacquire(s);
        s.cancelled = true;
        ++r_.cancelledFrames;
    }

    uint32_t collect() {
        ++r_.collectCalls;
        uint64_t target = 0;
        for (const auto& s : slots_)
            if (s.busy && s.reacquireScheduled) target = std::max(target, s.retireValue);
        if (target) {
            VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
            wi.semaphoreCount = 1;
            wi.pSemaphores = &retireTimeline_;
            wi.pValues = &target;
            check(vkWaitSemaphores(producerDevice_, &wi, 5'000'000'000ull),
                  "vkWaitSemaphores(explicit collect)");
        }
        uint64_t completed = 0;
        check(vkGetSemaphoreCounterValue(producerDevice_, retireTimeline_, &completed),
              "vkGetSemaphoreCounterValue(retire)");
        uint32_t reclaimed = 0;
        for (auto& s : slots_) {
            if (!s.busy || !s.reacquireScheduled || s.retireValue > completed) continue;
            s.busy = false;
            s.completed = false;
            s.cancelled = false;
            s.reacquireScheduled = false;
            --activeLoans_;
            ++reclaimed;
        }
        r_.finalRetireValue = completed;
        return reclaimed;
    }

    bool slotBusy(uint32_t slot) const { return slots_.at(slot).busy; }
    uint64_t activeLoans() const { return activeLoans_; }
    uint64_t pendingRetire() const {
        uint64_t n = 0;
        for (const auto& s : slots_) if (s.busy && s.reacquireScheduled) ++n;
        return n;
    }

    void validate(const Token& token) { (void)checked(token); }
    uint64_t allocationEvents() const { return allocationEvents_; }

private:
    using FDToHandleFn = int (*)(int, int, uint32_t*);
    using DestroyFn = int (*)(int, uint32_t);
    using TimelineSignalFn = int (*)(int, const uint32_t*, uint64_t*, uint32_t);
    using TimelineWaitFn = int (*)(int, uint32_t*, uint64_t*, unsigned, int64_t, unsigned, uint32_t*);

    struct Slot {
        Buffer producer;
        Buffer consumer;
        Buffer readback;
        VkSemaphore timeline = VK_NULL_HANDLE;
        int dmaBufFd = -1;
        int timelineFd = -1;
        uint32_t drmHandle = 0;
        VkCommandBuffer producerCmd = VK_NULL_HANDLE;
        VkCommandBuffer consumerCmd = VK_NULL_HANDLE;
        VkFence consumerFence = VK_NULL_HANDLE;
        uint64_t nextGeneration = 0;
        uint64_t sequence = 0;
        uint64_t generation = 0;
        uint64_t readyValue = 0;
        uint64_t completionValue = 0;
        uint64_t retireValue = 0;
        uint32_t pattern = 0;
        uint64_t lastChecksum = 0;
        bool lastPayloadExact = false;
        bool busy = false;
        bool completed = false;
        bool cancelled = false;
        bool reacquireScheduled = false;
    };

    Result& r_;
    VkInstance instance_ = VK_NULL_HANDLE;
    VkPhysicalDevice physical_ = VK_NULL_HANDLE;
    VkDevice producerDevice_ = VK_NULL_HANDLE;
    VkDevice consumerDevice_ = VK_NULL_HANDLE;
    VkQueue producerQueue_ = VK_NULL_HANDLE;
    VkQueue consumerQueue_ = VK_NULL_HANDLE;
    uint32_t queueFamily_ = UINT32_MAX;
    VkCommandPool producerPool_ = VK_NULL_HANDLE;
    VkCommandPool consumerPool_ = VK_NULL_HANDLE;
    VkSemaphore retireTimeline_ = VK_NULL_HANDLE;
    std::array<Slot, kSlotCount> slots_{};
    int drmFd_ = -1;
    void* libdrm_ = nullptr;
    FDToHandleFn fdToHandle_ = nullptr;
    DestroyFn destroySyncobj_ = nullptr;
    TimelineSignalFn timelineSignal_ = nullptr;
    TimelineWaitFn timelineWait_ = nullptr;
    uint64_t nextSequence_ = 0;
    uint64_t nextRetireValue_ = 0;
    uint64_t activeLoans_ = 0;
    uint64_t allocationEvents_ = 0;

    static int64_t monotonicDeadlineNs(int seconds) {
        timespec ts{};
        if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0)
            throw std::runtime_error("clock_gettime(CLOCK_MONOTONIC) failed");
        return int64_t(ts.tv_sec + seconds) * 1'000'000'000ll + ts.tv_nsec;
    }

    void init() {
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "isaac-radeon-p22-dmabuf-drm-loans";
        app.apiVersion = VK_API_VERSION_1_2;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo = &app;
        check(vkCreateInstance(&ici, nullptr, &instance_), "vkCreateInstance");

        uint32_t count = 0;
        check(vkEnumeratePhysicalDevices(instance_, &count, nullptr), "vkEnumeratePhysicalDevices(count)");
        std::vector<VkPhysicalDevice> devices(count);
        check(vkEnumeratePhysicalDevices(instance_, &count, devices.data()), "vkEnumeratePhysicalDevices(list)");
        for (auto d : devices) {
            VkPhysicalDeviceProperties p{};
            vkGetPhysicalDeviceProperties(d, &p);
            if (p.vendorID == kAmdVendor && p.deviceID == kRx7800XtDevice) {
                physical_ = d;
                r_.exactGpu = true;
                r_.deviceName = p.deviceName;
                break;
            }
        }
        if (!physical_) throw std::runtime_error("exact RX 7800 XT 1002:747e not found");
        for (const char* ext : {VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,
                                VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME,
                                VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME})
            if (!hasDeviceExtension(physical_, ext))
                throw std::runtime_error(std::string("missing device extension ") + ext);

        VkPhysicalDeviceBufferDeviceAddressFeatures bda{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES};
        VkPhysicalDeviceTimelineSemaphoreFeatures timeline{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES};
        bda.pNext = &timeline;
        VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        f2.pNext = &bda;
        vkGetPhysicalDeviceFeatures2(physical_, &f2);
        if (!bda.bufferDeviceAddress || !timeline.timelineSemaphore)
            throw std::runtime_error("BDA or timeline feature unavailable");

        queueFamily_ = chooseQueueFamily(physical_);
        const std::vector<const char*> exts = {
            VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,
            VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME,
            VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME,
        };
        producerDevice_ = createDevice(exts);
        consumerDevice_ = createDevice(exts);
        vkGetDeviceQueue(producerDevice_, queueFamily_, 0, &producerQueue_);
        vkGetDeviceQueue(consumerDevice_, queueFamily_, 0, &consumerQueue_);
        producerPool_ = createCommandPool(producerDevice_);
        consumerPool_ = createCommandPool(consumerDevice_);

        VkSemaphoreTypeCreateInfo retireType{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
        retireType.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        VkSemaphoreCreateInfo retireInfo{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        retireInfo.pNext = &retireType;
        check(vkCreateSemaphore(producerDevice_, &retireInfo, nullptr, &retireTimeline_),
              "vkCreateSemaphore(retire)");

        r_.drmRenderNode = findExactRenderNode();
        if (r_.drmRenderNode.empty()) throw std::runtime_error("exact DRM render node missing");
        drmFd_ = ::open(r_.drmRenderNode.c_str(), O_RDWR | O_CLOEXEC);
        if (drmFd_ < 0) throw std::runtime_error("open DRM render node failed errno=" + std::to_string(errno));
        libdrm_ = dlopen("libdrm.so.2", RTLD_NOW | RTLD_LOCAL);
        if (!libdrm_) throw std::runtime_error("dlopen(libdrm.so.2) failed");
        fdToHandle_ = reinterpret_cast<FDToHandleFn>(dlsym(libdrm_, "drmSyncobjFDToHandle"));
        destroySyncobj_ = reinterpret_cast<DestroyFn>(dlsym(libdrm_, "drmSyncobjDestroy"));
        timelineSignal_ = reinterpret_cast<TimelineSignalFn>(dlsym(libdrm_, "drmSyncobjTimelineSignal"));
        timelineWait_ = reinterpret_cast<TimelineWaitFn>(dlsym(libdrm_, "drmSyncobjTimelineWait"));
        if (!fdToHandle_ || !destroySyncobj_ || !timelineSignal_ || !timelineWait_)
            throw std::runtime_error("required libdrm syncobj symbols unavailable");

        for (uint32_t i = 0; i < kSlotCount; ++i) initSlot(slots_[i]);
        r_.dmaBufMemory = true;
        r_.drmSharedTimeline = true;
    }

    VkDevice createDevice(const std::vector<const char*>& extensions) {
        float priority = 1.0f;
        VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        q.queueFamilyIndex = queueFamily_;
        q.queueCount = 1;
        q.pQueuePriorities = &priority;
        VkPhysicalDeviceBufferDeviceAddressFeatures bda{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES};
        bda.bufferDeviceAddress = VK_TRUE;
        VkPhysicalDeviceTimelineSemaphoreFeatures timeline{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES};
        timeline.timelineSemaphore = VK_TRUE;
        bda.pNext = &timeline;
        VkDeviceCreateInfo ci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        ci.pNext = &bda;
        ci.queueCreateInfoCount = 1;
        ci.pQueueCreateInfos = &q;
        ci.enabledExtensionCount = uint32_t(extensions.size());
        ci.ppEnabledExtensionNames = extensions.data();
        VkDevice device = VK_NULL_HANDLE;
        check(vkCreateDevice(physical_, &ci, nullptr, &device), "vkCreateDevice");
        return device;
    }

    VkCommandPool createCommandPool(VkDevice device) {
        VkCommandPoolCreateInfo ci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        ci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        ci.queueFamilyIndex = queueFamily_;
        VkCommandPool pool = VK_NULL_HANDLE;
        check(vkCreateCommandPool(device, &ci, nullptr, &pool), "vkCreateCommandPool");
        return pool;
    }

    VkCommandBuffer allocateCommand(VkDevice device, VkCommandPool pool) {
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool = pool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        check(vkAllocateCommandBuffers(device, &ai, &cmd), "vkAllocateCommandBuffers");
        return cmd;
    }

    Buffer createExternalProducerBuffer(int& exportedFd) {
        Buffer out{};
        out.size = kPayloadBytes;
        VkExternalMemoryBufferCreateInfo external{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
        external.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.pNext = &external;
        bi.size = kPayloadBytes;
        bi.usage = kPayloadUsage;
        bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        check(vkCreateBuffer(producerDevice_, &bi, nullptr, &out.buffer), "vkCreateBuffer(producer DMA_BUF)");
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(producerDevice_, out.buffer, &req);
        const uint32_t type = chooseMemoryType(physical_, req.memoryTypeBits,
                                               VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VkExportMemoryAllocateInfo exportInfo{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO};
        exportInfo.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
        VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
        flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        flags.pNext = &exportInfo;
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.pNext = &flags;
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = type;
        check(vkAllocateMemory(producerDevice_, &ai, nullptr, &out.memory), "vkAllocateMemory(producer DMA_BUF)");
        check(vkBindBufferMemory(producerDevice_, out.buffer, out.memory, 0), "vkBindBufferMemory(producer DMA_BUF)");
        auto getFd = reinterpret_cast<PFN_vkGetMemoryFdKHR>(vkGetDeviceProcAddr(producerDevice_, "vkGetMemoryFdKHR"));
        if (!getFd) throw std::runtime_error("vkGetMemoryFdKHR missing");
        VkMemoryGetFdInfoKHR fi{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR};
        fi.memory = out.memory;
        fi.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
        check(getFd(producerDevice_, &fi, &exportedFd), "vkGetMemoryFdKHR(DMA_BUF)");
        if (exportedFd < 0) throw std::runtime_error("invalid DMA_BUF fd");
        ++allocationEvents_;
        return out;
    }

    Buffer importConsumerBuffer(int dmaBufFd) {
        Buffer out{};
        out.size = kPayloadBytes;
        VkExternalMemoryBufferCreateInfo external{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
        external.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.pNext = &external;
        bi.size = kPayloadBytes;
        bi.usage = kPayloadUsage;
        bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        check(vkCreateBuffer(consumerDevice_, &bi, nullptr, &out.buffer), "vkCreateBuffer(consumer DMA_BUF)");
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(consumerDevice_, out.buffer, &req);
        auto getProps = reinterpret_cast<PFN_vkGetMemoryFdPropertiesKHR>(
            vkGetDeviceProcAddr(consumerDevice_, "vkGetMemoryFdPropertiesKHR"));
        if (!getProps) throw std::runtime_error("vkGetMemoryFdPropertiesKHR missing");
        VkMemoryFdPropertiesKHR props{VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR};
        check(getProps(consumerDevice_, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
                       dmaBufFd, &props), "vkGetMemoryFdPropertiesKHR(DMA_BUF)");
        const uint32_t bits = req.memoryTypeBits & props.memoryTypeBits;
        const uint32_t type = chooseMemoryType(physical_, bits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        int fd = ::dup(dmaBufFd);
        if (fd < 0) throw std::runtime_error("dup(DMA_BUF) failed");
        VkImportMemoryFdInfoKHR importInfo{VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR};
        importInfo.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
        importInfo.fd = fd;
        VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
        flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        flags.pNext = &importInfo;
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.pNext = &flags;
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = type;
        VkResult rc = vkAllocateMemory(consumerDevice_, &ai, nullptr, &out.memory);
        if (rc != VK_SUCCESS) {
            ::close(fd);
            check(rc, "vkAllocateMemory(import DMA_BUF)");
        }
        check(vkBindBufferMemory(consumerDevice_, out.buffer, out.memory, 0), "vkBindBufferMemory(import DMA_BUF)");
        ++allocationEvents_;
        return out;
    }

    Buffer createReadback() {
        Buffer out{};
        out.size = kPayloadBytes;
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.size = kPayloadBytes;
        bi.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        check(vkCreateBuffer(consumerDevice_, &bi, nullptr, &out.buffer), "vkCreateBuffer(readback)");
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(consumerDevice_, out.buffer, &req);
        const uint32_t type = chooseMemoryType(physical_, req.memoryTypeBits,
                                               VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                                               VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
        VkPhysicalDeviceMemoryProperties mp{};
        vkGetPhysicalDeviceMemoryProperties(physical_, &mp);
        out.properties = mp.memoryTypes[type].propertyFlags;
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = type;
        check(vkAllocateMemory(consumerDevice_, &ai, nullptr, &out.memory), "vkAllocateMemory(readback)");
        check(vkBindBufferMemory(consumerDevice_, out.buffer, out.memory, 0), "vkBindBufferMemory(readback)");
        check(vkMapMemory(consumerDevice_, out.memory, 0, kPayloadBytes, 0, &out.mapped), "vkMapMemory(readback)");
        return out;
    }

    VkSemaphore createExternalTimeline(int& fd) {
        VkSemaphoreTypeCreateInfo type{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
        type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        VkExportSemaphoreCreateInfo exportInfo{VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO};
        exportInfo.pNext = &type;
        exportInfo.handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
        VkSemaphoreCreateInfo ci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        ci.pNext = &exportInfo;
        VkSemaphore sem = VK_NULL_HANDLE;
        check(vkCreateSemaphore(producerDevice_, &ci, nullptr, &sem), "vkCreateSemaphore(slot timeline)");
        auto getFd = reinterpret_cast<PFN_vkGetSemaphoreFdKHR>(
            vkGetDeviceProcAddr(producerDevice_, "vkGetSemaphoreFdKHR"));
        if (!getFd) throw std::runtime_error("vkGetSemaphoreFdKHR missing");
        VkSemaphoreGetFdInfoKHR fi{VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR};
        fi.semaphore = sem;
        fi.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
        check(getFd(producerDevice_, &fi, &fd), "vkGetSemaphoreFdKHR(slot timeline)");
        return sem;
    }

    void initSlot(Slot& s) {
        s.producer = createExternalProducerBuffer(s.dmaBufFd);
        s.consumer = importConsumerBuffer(s.dmaBufFd);
        s.readback = createReadback();
        s.timeline = createExternalTimeline(s.timelineFd);
        if (fdToHandle_(drmFd_, s.timelineFd, &s.drmHandle) != 0 || !s.drmHandle)
            throw std::runtime_error("drmSyncobjFDToHandle failed errno=" + std::to_string(errno));
        s.producerCmd = allocateCommand(producerDevice_, producerPool_);
        s.consumerCmd = allocateCommand(consumerDevice_, consumerPool_);
        VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        check(vkCreateFence(consumerDevice_, &fi, nullptr, &s.consumerFence), "vkCreateFence(consumer)");

        VkBufferDeviceAddressInfo pai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
        pai.buffer = s.producer.buffer;
        VkBufferDeviceAddressInfo cai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
        cai.buffer = s.consumer.buffer;
        r_.bdaProducerNonzero = r_.bdaProducerNonzero || vkGetBufferDeviceAddress(producerDevice_, &pai) != 0;
        r_.bdaConsumerNonzero = r_.bdaConsumerNonzero || vkGetBufferDeviceAddress(consumerDevice_, &cai) != 0;
    }

    Slot& checked(const Token& token) {
        if (token.slot >= kSlotCount) throw std::runtime_error("stale token slot");
        auto& s = slots_[token.slot];
        if (!s.busy || s.sequence != token.sequence || s.generation != token.generation)
            throw std::runtime_error("stale token generation");
        if (s.completed || s.cancelled) throw std::runtime_error("loan already completed");
        return s;
    }

    void drmWait(Slot& s, uint64_t point) {
        uint32_t handle = s.drmHandle;
        uint64_t value = point;
        uint32_t first = UINT32_MAX;
        errno = 0;
        if (timelineWait_(drmFd_, &handle, &value, 1, monotonicDeadlineNs(5), 0, &first) != 0)
            throw std::runtime_error("drmSyncobjTimelineWait ready failed errno=" + std::to_string(errno));
        ++r_.drmReadyWaits;
    }

    void drmSignal(Slot& s, uint64_t point) {
        uint32_t handle = s.drmHandle;
        uint64_t value = point;
        errno = 0;
        if (timelineSignal_(drmFd_, &handle, &value, 1) != 0)
            throw std::runtime_error("drmSyncobjTimelineSignal completion failed errno=" + std::to_string(errno));
        ++r_.drmCompletionSignals;
    }

    void consumerRoundTrip(Slot& s, bool copyPayload) {
        check(vkResetCommandBuffer(s.consumerCmd, 0), "vkResetCommandBuffer(consumer)");
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        check(vkBeginCommandBuffer(s.consumerCmd, &begin), "vkBeginCommandBuffer(consumer)");
        VkBufferMemoryBarrier acquire{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
        acquire.srcAccessMask = 0;
        acquire.dstAccessMask = copyPayload ? VK_ACCESS_TRANSFER_READ_BIT : 0;
        acquire.srcQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL;
        acquire.dstQueueFamilyIndex = queueFamily_;
        acquire.buffer = s.consumer.buffer;
        acquire.offset = 0;
        acquire.size = kPayloadBytes;
        vkCmdPipelineBarrier(s.consumerCmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                             copyPayload ? VK_PIPELINE_STAGE_TRANSFER_BIT : VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                             0, 0, nullptr, 1, &acquire, 0, nullptr);
        if (copyPayload) {
            VkBufferCopy copy{0, 0, kPayloadBytes};
            vkCmdCopyBuffer(s.consumerCmd, s.consumer.buffer, s.readback.buffer, 1, &copy);
            VkMemoryBarrier host{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            host.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            host.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
            vkCmdPipelineBarrier(s.consumerCmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &host, 0, nullptr, 0, nullptr);
        }
        VkBufferMemoryBarrier release{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
        release.srcAccessMask = copyPayload ? VK_ACCESS_TRANSFER_READ_BIT : 0;
        release.dstAccessMask = 0;
        release.srcQueueFamilyIndex = queueFamily_;
        release.dstQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL;
        release.buffer = s.consumer.buffer;
        release.offset = 0;
        release.size = kPayloadBytes;
        vkCmdPipelineBarrier(s.consumerCmd,
                             copyPayload ? VK_PIPELINE_STAGE_TRANSFER_BIT : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                             VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                             0, 0, nullptr, 1, &release, 0, nullptr);
        check(vkEndCommandBuffer(s.consumerCmd), "vkEndCommandBuffer(consumer)");
        check(vkResetFences(consumerDevice_, 1, &s.consumerFence), "vkResetFences(consumer)");
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &s.consumerCmd;
        check(vkQueueSubmit(consumerQueue_, 1, &submit, s.consumerFence), "vkQueueSubmit(consumer)");
        check(vkWaitForFences(consumerDevice_, 1, &s.consumerFence, VK_TRUE, 5'000'000'000ull),
              "vkWaitForFences(consumer)");
        if (!copyPayload) return;
        if ((s.readback.properties & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) == 0) {
            VkMappedMemoryRange range{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
            range.memory = s.readback.memory;
            range.size = VK_WHOLE_SIZE;
            check(vkInvalidateMappedMemoryRanges(consumerDevice_, 1, &range), "vkInvalidateMappedMemoryRanges(readback)");
        }
        const auto* words = static_cast<const uint32_t*>(s.readback.mapped);
        const size_t count = size_t(kPayloadBytes / sizeof(uint32_t));
        uint64_t sum = 0;
        bool exact = true;
        for (size_t i = 0; i < count; ++i) {
            sum += words[i];
            if (words[i] != s.pattern) exact = false;
        }
        s.lastChecksum = sum;
        s.lastPayloadExact = exact;
        r_.consumerEvidenceReadbackBytes += kPayloadBytes;
    }

    void scheduleProducerReacquire(Slot& s) {
        check(vkResetCommandBuffer(s.producerCmd, 0), "vkResetCommandBuffer(producer reacquire)");
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        check(vkBeginCommandBuffer(s.producerCmd, &begin), "vkBeginCommandBuffer(producer reacquire)");
        VkBufferMemoryBarrier acquire{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
        acquire.srcAccessMask = 0;
        acquire.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        acquire.srcQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL;
        acquire.dstQueueFamilyIndex = queueFamily_;
        acquire.buffer = s.producer.buffer;
        acquire.offset = 0;
        acquire.size = kPayloadBytes;
        vkCmdPipelineBarrier(s.producerCmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                             VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             0, 0, nullptr, 1, &acquire, 0, nullptr);
        check(vkEndCommandBuffer(s.producerCmd), "vkEndCommandBuffer(producer reacquire)");

        s.retireValue = ++nextRetireValue_;
        uint64_t waitValue = s.completionValue;
        uint64_t signalValue = s.retireValue;
        VkTimelineSemaphoreSubmitInfo timeline{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
        timeline.waitSemaphoreValueCount = 1;
        timeline.pWaitSemaphoreValues = &waitValue;
        timeline.signalSemaphoreValueCount = 1;
        timeline.pSignalSemaphoreValues = &signalValue;
        VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.pNext = &timeline;
        submit.waitSemaphoreCount = 1;
        submit.pWaitSemaphores = &s.timeline;
        submit.pWaitDstStageMask = &waitStage;
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &s.producerCmd;
        submit.signalSemaphoreCount = 1;
        submit.pSignalSemaphores = &retireTimeline_;
        check(vkQueueSubmit(producerQueue_, 1, &submit, VK_NULL_HANDLE), "vkQueueSubmit(producer reacquire)");
        s.reacquireScheduled = true;
    }

    void cleanupBuffer(VkDevice device, Buffer& b) {
        if (b.mapped) vkUnmapMemory(device, b.memory);
        if (b.buffer) vkDestroyBuffer(device, b.buffer, nullptr);
        if (b.memory) vkFreeMemory(device, b.memory, nullptr);
        b = {};
    }

    void cleanup() {
        if (consumerDevice_) {
            for (auto& s : slots_) {
                if (s.consumerFence) vkDestroyFence(consumerDevice_, s.consumerFence, nullptr);
                cleanupBuffer(consumerDevice_, s.readback);
                cleanupBuffer(consumerDevice_, s.consumer);
            }
            if (consumerPool_) vkDestroyCommandPool(consumerDevice_, consumerPool_, nullptr);
            vkDestroyDevice(consumerDevice_, nullptr);
            consumerDevice_ = VK_NULL_HANDLE;
        }
        if (producerDevice_) {
            for (auto& s : slots_) {
                if (s.drmHandle && destroySyncobj_ && drmFd_ >= 0) destroySyncobj_(drmFd_, s.drmHandle);
                if (s.timeline) vkDestroySemaphore(producerDevice_, s.timeline, nullptr);
                if (s.timelineFd >= 0) ::close(s.timelineFd);
                if (s.dmaBufFd >= 0) ::close(s.dmaBufFd);
                cleanupBuffer(producerDevice_, s.producer);
            }
            if (retireTimeline_) vkDestroySemaphore(producerDevice_, retireTimeline_, nullptr);
            if (producerPool_) vkDestroyCommandPool(producerDevice_, producerPool_, nullptr);
            vkDestroyDevice(producerDevice_, nullptr);
            producerDevice_ = VK_NULL_HANDLE;
        }
        if (libdrm_) dlclose(libdrm_);
        libdrm_ = nullptr;
        if (drmFd_ >= 0) ::close(drmFd_);
        drmFd_ = -1;
        if (instance_) vkDestroyInstance(instance_, nullptr);
        instance_ = VK_NULL_HANDLE;
    }
};

} // namespace

int main() {
    Result result;
    try {
        Prototype prototype(result);
        const uint64_t allocationsAfterInit = prototype.allocationEvents();
        result.externalAllocationEvents = allocationsAfterInit;

        std::array<Token, 3> initial{};
        initial[0] = prototype.submit();
        initial[1] = prototype.submit();
        initial[2] = prototype.submit();
        result.threeLoans = initial[0].slot != initial[1].slot &&
                            initial[0].slot != initial[2].slot &&
                            initial[1].slot != initial[2].slot;
        try {
            (void)prototype.submit();
        } catch (const std::exception& e) {
            result.fourthBlocked = std::string(e.what()) == "POOL_FULL";
        }

        bool checksums = true;
        checksums &= prototype.consume(initial[2]) != 0;
        checksums &= prototype.consume(initial[0]) != 0;
        checksums &= prototype.consume(initial[1]) != 0;
        result.outOfOrder201 = true;
        result.checksumExact = checksums;
        try {
            (void)prototype.submit();
        } catch (const std::exception& e) {
            result.reuseBeforeCollectBlocked = std::string(e.what()) == "POOL_FULL";
        }
        const uint32_t reclaimed = prototype.collect();
        result.explicitCollectReleased = reclaimed == 3 && prototype.activeLoans() == 0;

        const Token fresh = prototype.submit();
        try {
            prototype.validate(initial[0]);
        } catch (...) {
            result.staleRejected = fresh.slot == initial[0].slot &&
                                   fresh.generation > initial[0].generation;
        }
        (void)prototype.consume(fresh);
        prototype.collect();

        const Token cancelled = prototype.submit();
        prototype.cancel(cancelled);
        const bool cancelSlotBlocked = prototype.slotBusy(cancelled.slot);
        prototype.collect();
        result.cancellationSafe = cancelSlotBlocked && !prototype.slotBusy(cancelled.slot);

        result.allocationStable = prototype.allocationEvents() == allocationsAfterInit;
        result.finalActiveLoans = prototype.activeLoans();
        result.finalPendingRetire = prototype.pendingRetire();
        if (!(result.exactGpu && result.dmaBufMemory && result.drmSharedTimeline &&
              result.bdaProducerNonzero && result.bdaConsumerNonzero &&
              result.threeLoans && result.fourthBlocked && result.outOfOrder201 &&
              result.checksumExact && result.reuseBeforeCollectBlocked &&
              result.explicitCollectReleased && result.staleRejected &&
              result.cancellationSafe && result.allocationStable &&
              result.finalActiveLoans == 0 && result.finalPendingRetire == 0))
            throw std::runtime_error("phase1 correctness invariant failed");
        printResult(result);
        return 0;
    } catch (const std::exception& e) {
        result.fatalStage = e.what();
        printResult(result);
        std::cout.flush();
        std::_Exit(2);
    }
}
