// Copyright 2026 isaac-radeon-bridge contributors
// SPDX-License-Identifier: Apache-2.0

#include "radeon_pathtracer_vk.hpp"

namespace radeon_pt {

void PathTracerEngine::check(VkResult r, const char* what) {
    if (r != VK_SUCCESS) {
        std::ostringstream o;
        o << what << " failed with VkResult " << int(r);
        throw std::runtime_error(o.str());
    }
}

uint32_t PathTracerEngine::memoryType(
    uint32_t bits,
    VkMemoryPropertyFlags required,
    VkMemoryPropertyFlags preferred,
    VkMemoryPropertyFlags bonus) const {
    int score = -1;
    uint32_t best = UINT32_MAX;
    for (uint32_t i = 0; i < memProps_.memoryTypeCount; ++i) {
        if (!(bits & (1u << i))) continue;
        auto f = memProps_.memoryTypes[i].propertyFlags;
        if ((f & required) != required) continue;
        int s = __builtin_popcount(f & preferred) + 4 * __builtin_popcount(f & bonus);
        if (s > score) { score = s; best = i; }
    }
    if (best == UINT32_MAX) throw std::runtime_error("no suitable Vulkan memory type");
    return best;
}

PathTracerEngine::Buffer PathTracerEngine::makeBuffer(
    VkDeviceSize size,
    VkBufferUsageFlags usage,
    VkMemoryPropertyFlags required,
    VkMemoryPropertyFlags preferred,
    bool map,
    bool devAddr,
    VkMemoryPropertyFlags bonus) {
    Buffer b{};
    b.size = std::max<VkDeviceSize>(size, 16);
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = b.size;
    bi.usage = usage;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    check(vkCreateBuffer(device_, &bi, nullptr, &b.buffer), "vkCreateBuffer");
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(device_, b.buffer, &req);
    uint32_t mt = memoryType(req.memoryTypeBits, required, preferred, bonus);
    b.properties = memProps_.memoryTypes[mt].propertyFlags;
    VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    flags.flags = devAddr ? VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT : 0;
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.pNext = devAddr ? &flags : nullptr;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = mt;
    VkResult allocRes = vkAllocateMemory(device_, &ai, nullptr, &b.memory);
    if (allocRes == VK_ERROR_OUT_OF_DEVICE_MEMORY && bonus != 0) {
        uint32_t fallbackMt = memoryType(req.memoryTypeBits, required, preferred, 0);
        if (fallbackMt != mt) {
            mt = fallbackMt;
            b.properties = memProps_.memoryTypes[mt].propertyFlags;
            ai.memoryTypeIndex = mt;
            allocRes = vkAllocateMemory(device_, &ai, nullptr, &b.memory);
        }
    }
    if (allocRes != VK_SUCCESS) {
        vkDestroyBuffer(device_, b.buffer, nullptr);
        b.buffer = VK_NULL_HANDLE;
        check(allocRes, "vkAllocateMemory");
    }
    check(vkBindBufferMemory(device_, b.buffer, b.memory, 0), "vkBindBufferMemory");
    if (map) {
        check(vkMapMemory(device_, b.memory, 0, VK_WHOLE_SIZE, 0, &b.mapped), "vkMapMemory");
    }
    return b;
}

PathTracerEngine::Buffer PathTracerEngine::makeUploadSsbo(const void* data, VkDeviceSize bytes) {
    // Prefer ReBAR DEVICE_LOCAL|HOST_VISIBLE VRAM on RDNA2/3/4 so GPU ray/texture/material
    // fetches hit 256+ GB/s VRAM instead of crossing PCIe to system RAM!
    Buffer b = makeBuffer(
        bytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
        true,
        false,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (data && bytes > 0) {
        std::memcpy(b.mapped, data, bytes);
        flush(b);
    }
    return b;
}

void PathTracerEngine::freeBuffer(Buffer& b) {
    if (!device_) return;
    if (b.mapped) vkUnmapMemory(device_, b.memory);
    if (b.buffer) vkDestroyBuffer(device_, b.buffer, nullptr);
    if (b.memory) vkFreeMemory(device_, b.memory, nullptr);
    b = {};
}

void PathTracerEngine::flush(const Buffer& b) const {
    if (b.properties & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) return;
    VkMappedMemoryRange r{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
    r.memory = b.memory;
    r.size = VK_WHOLE_SIZE;
    check(vkFlushMappedMemoryRanges(device_, 1, &r), "vkFlushMappedMemoryRanges");
}

void PathTracerEngine::invalidate(const Buffer& b) const {
    if (b.properties & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) return;
    VkMappedMemoryRange r{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
    r.memory = b.memory;
    r.size = VK_WHOLE_SIZE;
    check(vkInvalidateMappedMemoryRanges(device_, 1, &r), "vkInvalidateMappedMemoryRanges");
}

VkDeviceAddress PathTracerEngine::addressOf(VkBuffer b) const {
    VkBufferDeviceAddressInfo i{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    i.buffer = b;
    return vkGetBufferDeviceAddress(device_, &i);
}

void PathTracerEngine::beginCmd() {
    check(vkResetCommandBuffer(cmd_, 0), "vkResetCommandBuffer");
    VkCommandBufferBeginInfo b{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    check(vkBeginCommandBuffer(cmd_, &b), "vkBeginCommandBuffer");
}

void PathTracerEngine::submitCmd() {
    check(vkEndCommandBuffer(cmd_), "vkEndCommandBuffer");
    check(vkResetFences(device_, 1, &fence_), "vkResetFences");
    VkSubmitInfo s{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    s.commandBufferCount = 1;
    s.pCommandBuffers = &cmd_;
    check(vkQueueSubmit(queue_, 1, &s, fence_), "vkQueueSubmit");
    check(vkWaitForFences(device_, 1, &fence_, VK_TRUE, UINT64_MAX), "vkWaitForFences");
}

std::vector<uint32_t> PathTracerEngine::readSpv(const std::string& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("cannot open SPIR-V: " + path);
    auto n = in.tellg();
    if (n <= 0 || n % 4 != 0) throw std::runtime_error("invalid SPIR-V size: " + path);
    in.seekg(0);
    std::vector<uint32_t> words(size_t(n) / 4);
    if (!in.read(reinterpret_cast<char*>(words.data()), n) || words[0] != 0x07230203u) {
        throw std::runtime_error("invalid SPIR-V header: " + path);
    }
    return words;
}

void PathTracerEngine::ensureStagingBuf(Buffer& buf, VkDeviceSize bytes) {
    if (buf.buffer != VK_NULL_HANDLE && buf.size >= bytes) return;
    freeBuffer(buf);
    buf = makeBuffer(
        bytes,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
        true, false);
}

PathTracerEngine::Buffer PathTracerEngine::makeExportableDevSsbo(VkDeviceSize bytes, uint64_t& allocSizeOut) {
    allocSizeOut = 0;
    if (!extMemFdSupported_) {
        return makeBuffer(
            bytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            false, false);
    }
    Buffer b{};
    b.size = bytes;
    VkExternalMemoryBufferCreateInfo emci{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
    emci.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;

    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.pNext = &emci;
    bci.size = bytes;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    check(vkCreateBuffer(device_, &bci, nullptr, &b.buffer), "vkCreateBuffer(export)");

    VkMemoryRequirements mr{};
    vkGetBufferMemoryRequirements(device_, b.buffer, &mr);

    VkExportMemoryAllocateInfo emai{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO};
    emai.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
    VkMemoryDedicatedAllocateInfo mdai{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
    mdai.pNext = &emai;
    mdai.buffer = b.buffer;

    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.pNext = &mdai;
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = memoryType(
        mr.memoryTypeBits,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    b.properties = memProps_.memoryTypes[mai.memoryTypeIndex].propertyFlags;
    check(vkAllocateMemory(device_, &mai, nullptr, &b.memory), "vkAllocateMemory(export)");
    check(vkBindBufferMemory(device_, b.buffer, b.memory, 0), "vkBindBufferMemory(export)");
    allocSizeOut = mr.size;
    return b;
}

bool PathTracerEngine::exportBufferFd(
    const Buffer& b,
    uint64_t allocSize,
    int& outFd,
    uint64_t& outAllocSize,
    uint64_t& outDataSize) const {
    outFd = -1;
    outAllocSize = 0;
    outDataSize = 0;
    if (!extMemFdSupported_ || !getMemoryFd_ || !b.memory || allocSize == 0) return false;
    VkMemoryGetFdInfoKHR gi{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR};
    gi.memory = b.memory;
    gi.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
    if (getMemoryFd_(device_, &gi, &outFd) != VK_SUCCESS || outFd < 0) return false;
    outAllocSize = allocSize;
    outDataSize = b.size;
    return true;
}

uint16_t PathTracerEngine::encodeHalfBits(float f) {
    if (!std::isfinite(f)) {
        if (std::isnan(f)) return 0u;
        return (f < 0.0f) ? uint16_t(0xFBFFu) : uint16_t(0x7BFFu);
    }
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t sign = (u >> 16u) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((u >> 23u) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant = (mant | 0x00800000u) >> static_cast<uint32_t>(1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x00001000u) >> 13u));
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    // Use addition (not bitwise OR!) so mantissa rounding carry increments odd exponents instead of dropping by 2x!
    uint32_t mag = (static_cast<uint32_t>(exp) << 10u) + ((mant + 0x00001000u) >> 13u);
    if (mag >= 0x7C00u) mag = 0x7BFFu;
    return static_cast<uint16_t>(sign | mag);
}

void PathTracerEngine::init(
    const std::string& spirvPath,
    const std::string& denoiseSpvPath,
    const std::string& aaSpvPath,
    const std::string& restirGiSpvPath) {
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "isaac-radeon-pathtracer";
    app.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    check(vkCreateInstance(&ici, nullptr, &instance_), "vkCreateInstance");

    uint32_t n = 0;
    check(vkEnumeratePhysicalDevices(instance_, &n, nullptr), "vkEnumeratePhysicalDevices");
    std::vector<VkPhysicalDevice> ps(n);
    check(vkEnumeratePhysicalDevices(instance_, &n, ps.data()), "vkEnumeratePhysicalDevices(list)");

    int bestScore = -1;
    bool bestHasExtMemFd = false;
    bool bestHasPciBusInfo = false;
    bool bestHasCoopMatrix = false;
    for (auto p : ps) {
        VkPhysicalDeviceProperties pr{};
        vkGetPhysicalDeviceProperties(p, &pr);
        uint32_t ec = 0;
        vkEnumerateDeviceExtensionProperties(p, nullptr, &ec, nullptr);
        std::vector<VkExtensionProperties> eps(ec);
        vkEnumerateDeviceExtensionProperties(p, nullptr, &ec, eps.data());
        bool hasAS = false, hasRQ = false, hasDHO = false, hasExtMemFd = false, hasPciBusInfo = false;
        bool hasCoopExt = false, hasFp16Ext = false, has16BitExt = false, hasVmmExt = false;
        for (const auto& e : eps) {
            if (std::strcmp(e.extensionName, VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME) == 0) hasAS = true;
            if (std::strcmp(e.extensionName, VK_KHR_RAY_QUERY_EXTENSION_NAME) == 0) hasRQ = true;
            if (std::strcmp(e.extensionName, VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME) == 0) hasDHO = true;
            if (std::strcmp(e.extensionName, VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME) == 0) hasExtMemFd = true;
            if (std::strcmp(e.extensionName, VK_EXT_PCI_BUS_INFO_EXTENSION_NAME) == 0) hasPciBusInfo = true;
            if (std::strcmp(e.extensionName, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) == 0) hasCoopExt = true;
            if (std::strcmp(e.extensionName, VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME) == 0) hasFp16Ext = true;
            if (std::strcmp(e.extensionName, VK_KHR_16BIT_STORAGE_EXTENSION_NAME) == 0) has16BitExt = true;
            if (std::strcmp(e.extensionName, VK_KHR_VULKAN_MEMORY_MODEL_EXTENSION_NAME) == 0) hasVmmExt = true;
        }
        if (!hasAS || !hasRQ || !hasDHO) continue;

        VkPhysicalDeviceBufferDeviceAddressFeatures bq{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES};
        VkPhysicalDeviceAccelerationStructureFeaturesKHR aq{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
        VkPhysicalDeviceRayQueryFeaturesKHR rq{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
        bq.pNext = &aq;
        aq.pNext = &rq;
        VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        f2.pNext = &bq;
        vkGetPhysicalDeviceFeatures2(p, &f2);
        if (!bq.bufferDeviceAddress || !aq.accelerationStructure || !rq.rayQuery) continue;

        bool coopOk = false;
        if (hasCoopExt && hasFp16Ext && has16BitExt && hasVmmExt) {
            VkPhysicalDeviceCooperativeMatrixFeaturesKHR cmf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
            VkPhysicalDeviceShaderFloat16Int8Features f16f{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
            VkPhysicalDevice16BitStorageFeatures s16f{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES};
            VkPhysicalDeviceVulkanMemoryModelFeatures vmmf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES};
            cmf.pNext = &f16f;
            f16f.pNext = &s16f;
            s16f.pNext = &vmmf;
            VkPhysicalDeviceFeatures2 cf2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
            cf2.pNext = &cmf;
            vkGetPhysicalDeviceFeatures2(p, &cf2);
            if (cmf.cooperativeMatrix && f16f.shaderFloat16 && s16f.storageBuffer16BitAccess &&
                vmmf.vulkanMemoryModel && vmmf.vulkanMemoryModelDeviceScope) {
                auto pfnGetCoop = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
                    vkGetInstanceProcAddr(instance_, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
                if (pfnGetCoop) {
                    uint32_t propCount = 0;
                    pfnGetCoop(p, &propCount, nullptr);
                    std::vector<VkCooperativeMatrixPropertiesKHR> props(
                        propCount, {VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR});
                    if (propCount > 0 && pfnGetCoop(p, &propCount, props.data()) == VK_SUCCESS) {
                        for (const auto& mp : props) {
                            if (mp.MSize == 16u && mp.NSize == 16u && mp.KSize == 16u &&
                                mp.AType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                                mp.BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                                mp.CType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                                mp.ResultType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                                mp.scope == VK_SCOPE_SUBGROUP_KHR) {
                                coopOk = true;
                                break;
                            }
                        }
                    }
                }
            }
        }

        int score = 1;
        if (pr.vendorID == 0x1002) score += 100;
        if (pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) score += 50;
        if (score > bestScore) {
            bestScore = score;
            physical_ = p;
            deviceName_ = pr.deviceName;
            isIntegratedApu_ = (pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU);
            bestHasExtMemFd = hasExtMemFd;
            bestHasPciBusInfo = hasPciBusInfo;
            bestHasCoopMatrix = coopOk;
        }
    }
    coopMatrixSupported_ = bestHasCoopMatrix;
    stats_.neuralWmmaSupported = coopMatrixSupported_;
    if (!physical_) {
        throw std::runtime_error("no Vulkan physical device with VK_KHR_ray_query found");
    }
    if (bestHasPciBusInfo) {
        VkPhysicalDevicePCIBusInfoPropertiesEXT pciInfo{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT};
        VkPhysicalDeviceProperties2 props2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        props2.pNext = &pciInfo;
        vkGetPhysicalDeviceProperties2(physical_, &props2);
        char bdf[32];
        std::snprintf(
            bdf,
            sizeof(bdf),
            "%04x:%02x:%02x.%x",
            pciInfo.pciDomain & 0xFFFFu,
            pciInfo.pciBus & 0xFFu,
            pciInfo.pciDevice & 0xFFu,
            pciInfo.pciFunction & 0xFu);
        devicePciBusId_ = bdf;
    }
    stats_.deviceName = deviceName_;
    stats_.isIntegratedGpu = isIntegratedApu_;
    vkGetPhysicalDeviceMemoryProperties(physical_, &memProps_);

    VkPhysicalDeviceProperties devProps{};
    vkGetPhysicalDeviceProperties(physical_, &devProps);

    uint32_t qc = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physical_, &qc, nullptr);
    std::vector<VkQueueFamilyProperties> qs(qc);
    vkGetPhysicalDeviceQueueFamilyProperties(physical_, &qc, qs.data());
    for (uint32_t i = 0; i < qc; ++i) {
        if (qs[i].queueCount && (qs[i].queueFlags & VK_QUEUE_COMPUTE_BIT)) {
            queueFamily_ = i;
            if (qs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) break;
        }
    }
    if (queueFamily_ == UINT32_MAX) throw std::runtime_error("no Vulkan compute queue");
    if (qs[queueFamily_].timestampValidBits > 0u && devProps.limits.timestampPeriod > 0.0f) {
        timestampPeriodNs_ = devProps.limits.timestampPeriod;
    }

    std::vector<const char*> requiredExts = {
        VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
        VK_KHR_RAY_QUERY_EXTENSION_NAME,
        VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME,
    };
    if (bestHasExtMemFd) {
        requiredExts.push_back(VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME);
    }
    if (coopMatrixSupported_) {
        requiredExts.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
        requiredExts.push_back(VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME);
        requiredExts.push_back(VK_KHR_16BIT_STORAGE_EXTENSION_NAME);
        requiredExts.push_back(VK_KHR_VULKAN_MEMORY_MODEL_EXTENSION_NAME);
    }
    VkPhysicalDeviceBufferDeviceAddressFeatures be{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES};
    VkPhysicalDeviceAccelerationStructureFeaturesKHR ae{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
    VkPhysicalDeviceRayQueryFeaturesKHR re{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
    VkPhysicalDeviceDescriptorIndexingFeatures di{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES};
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cme{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
    VkPhysicalDeviceShaderFloat16Int8Features f16e{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
    VkPhysicalDevice16BitStorageFeatures s16e{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES};
    VkPhysicalDeviceVulkanMemoryModelFeatures vmme{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES};
    be.bufferDeviceAddress = VK_TRUE;
    ae.accelerationStructure = VK_TRUE;
    re.rayQuery = VK_TRUE;
    di.shaderSampledImageArrayNonUniformIndexing = VK_TRUE;
    di.descriptorBindingPartiallyBound = VK_TRUE;
    be.pNext = &ae;
    ae.pNext = &re;
    re.pNext = &di;
    if (coopMatrixSupported_) {
        cme.cooperativeMatrix = VK_TRUE;
        f16e.shaderFloat16 = VK_TRUE;
        s16e.storageBuffer16BitAccess = VK_TRUE;
        vmme.vulkanMemoryModel = VK_TRUE;
        vmme.vulkanMemoryModelDeviceScope = VK_TRUE;
        di.pNext = &cme;
        cme.pNext = &f16e;
        f16e.pNext = &s16e;
        s16e.pNext = &vmme;
    }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = queueFamily_;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;

    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &be;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = static_cast<uint32_t>(requiredExts.size());
    dci.ppEnabledExtensionNames = requiredExts.data();
    check(vkCreateDevice(physical_, &dci, nullptr, &device_), "vkCreateDevice");
    vkGetDeviceQueue(device_, queueFamily_, 0, &queue_);

    createAS_ = loadProc<PFN_vkCreateAccelerationStructureKHR>("vkCreateAccelerationStructureKHR");
    destroyAS_ = loadProc<PFN_vkDestroyAccelerationStructureKHR>("vkDestroyAccelerationStructureKHR");
    getASSizes_ = loadProc<PFN_vkGetAccelerationStructureBuildSizesKHR>("vkGetAccelerationStructureBuildSizesKHR");
    cmdBuildAS_ = loadProc<PFN_vkCmdBuildAccelerationStructuresKHR>("vkCmdBuildAccelerationStructuresKHR");
    getASAddress_ = loadProc<PFN_vkGetAccelerationStructureDeviceAddressKHR>("vkGetAccelerationStructureDeviceAddressKHR");
    cmdWriteASProps_ = reinterpret_cast<PFN_vkCmdWriteAccelerationStructuresPropertiesKHR>(
        vkGetDeviceProcAddr(device_, "vkCmdWriteAccelerationStructuresPropertiesKHR"));
    cmdCopyAS_ = reinterpret_cast<PFN_vkCmdCopyAccelerationStructureKHR>(
        vkGetDeviceProcAddr(device_, "vkCmdCopyAccelerationStructureKHR"));
    if (bestHasExtMemFd) {
        getMemoryFd_ = reinterpret_cast<PFN_vkGetMemoryFdKHR>(
            vkGetDeviceProcAddr(device_, "vkGetMemoryFdKHR"));
        extMemFdSupported_ = (getMemoryFd_ != nullptr);
    }

    VkCommandPoolCreateInfo cp{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cp.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cp.queueFamilyIndex = queueFamily_;
    check(vkCreateCommandPool(device_, &cp, nullptr, &commandPool_), "vkCreateCommandPool");

    VkCommandBufferAllocateInfo ca{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ca.commandPool = commandPool_;
    ca.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ca.commandBufferCount = 1;
    check(vkAllocateCommandBuffers(device_, &ca, &cmd_), "vkAllocateCommandBuffers");

    VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    check(vkCreateFence(device_, &fi, nullptr, &fence_), "vkCreateFence");

    if (timestampPeriodNs_ > 0.0f) {
        VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qpi.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qpi.queryCount = kMaxTimestampQueries;
        if (vkCreateQueryPool(device_, &qpi, nullptr, &tsQueryPool_) != VK_SUCCESS) {
            tsQueryPool_ = VK_NULL_HANDLE;
        }
    }

    // Descriptor layout: 0=TLAS, 1..9=SSBO, 10=UBO, 11=SSBO, 12=bindless sampler2D[1024], 13..41=SSBO
    std::array<VkDescriptorSetLayoutBinding, 42> bindings{};
    bindings[0] = {0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    for (uint32_t i = 1; i <= 41; ++i) {
        if (i == 12) {
            bindings[i] = {
                i,
                VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                kMaxTextures,
                VK_SHADER_STAGE_COMPUTE_BIT,
                nullptr,
            };
        } else {
            bindings[i] = {
                i,
                (i == 10) ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                1,
                VK_SHADER_STAGE_COMPUTE_BIT,
                nullptr,
            };
        }
    }

    std::array<VkDescriptorBindingFlags, 42> bindingFlags{};
    bindingFlags[12] = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT;
    VkDescriptorSetLayoutBindingFlagsCreateInfo bfci{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO};
    bfci.bindingCount = static_cast<uint32_t>(bindingFlags.size());
    bfci.pBindingFlags = bindingFlags.data();

    VkDescriptorSetLayoutCreateInfo dl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dl.pNext = &bfci;
    dl.bindingCount = static_cast<uint32_t>(bindings.size());
    dl.pBindings = bindings.data();
    check(vkCreateDescriptorSetLayout(device_, &dl, nullptr, &descriptorLayout_), "vkCreateDescriptorSetLayout");

    std::array<VkDescriptorPoolSize, 4> psizes{{
        {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 2},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 78},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 2},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kMaxTextures * 2},
    }};
    VkDescriptorPoolCreateInfo dp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dp.maxSets = 2;
    dp.poolSizeCount = static_cast<uint32_t>(psizes.size());
    dp.pPoolSizes = psizes.data();
    check(vkCreateDescriptorPool(device_, &dp, nullptr, &descriptorPool_), "vkCreateDescriptorPool");

    std::array<VkDescriptorSetLayout, 2> mainLayouts{descriptorLayout_, descriptorLayout_};
    VkDescriptorSetAllocateInfo da{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    da.descriptorPool = descriptorPool_;
    da.descriptorSetCount = 2;
    da.pSetLayouts = mainLayouts.data();
    check(vkAllocateDescriptorSets(device_, &da, descriptorSets_.data()), "vkAllocateDescriptorSets");

    VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pl.setLayoutCount = 1;
    pl.pSetLayouts = &descriptorLayout_;
    check(vkCreatePipelineLayout(device_, &pl, nullptr, &pipelineLayout_), "vkCreatePipelineLayout");

    auto words = readSpv(spirvPath);
    VkShaderModuleCreateInfo sm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    sm.codeSize = words.size() * 4;
    sm.pCode = words.data();
    check(vkCreateShaderModule(device_, &sm, nullptr, &shader_), "vkCreateShaderModule");

    VkPipelineShaderStageCreateInfo st{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    st.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    st.module = shader_;
    st.pName = "main";

    VkComputePipelineCreateInfo pi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    pi.stage = st;
    pi.layout = pipelineLayout_;
    check(vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &pi, nullptr, &pipeline_), "vkCreateComputePipelines");

    camUbo_ = makeBuffer(
        sizeof(GpuCameraParams),
        VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        true, false);

    // Hardware trilinear samplers for 2D surface textures (REPEAT) & equirectangular HDRI (CLAMP_TO_EDGE on V)
    VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sci.magFilter = VK_FILTER_LINEAR;
    sci.minFilter = VK_FILTER_LINEAR;
    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    sci.minLod = 0.0f;
    sci.maxLod = 16.0f;
    check(vkCreateSampler(device_, &sci, nullptr, &texSamplerRepeat_), "vkCreateSampler(repeat)");
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    check(vkCreateSampler(device_, &sci, nullptr, &texSamplerHdri_), "vkCreateSampler(hdri)");

    // Initialize default 1x1 white VkImage & dummy HDRI CDF buffers so descriptors are always valid
    const uint32_t defMeta[4] = {0u, 1u, 1u, (1u << 8u)};
    const float defCdf[6] = {0.0f, 1.0f, 1.0f, 0.0f, 1.0f, 1.0f};
    texMetaBuf_ = makeUploadSsbo(defMeta, sizeof(defMeta));
    TextureInput whiteTex{};
    whiteTex.width = 1;
    whiteTex.height = 1;
    whiteTex.isSrgb = false;
    whiteTex.rgba32f = {1.0f, 1.0f, 1.0f, 1.0f};
    uint32_t defMips = 1u;
    defaultTexture_ = createGpuTexture(whiteTex, false, defMips);
    envCdfBuf_ = makeUploadSsbo(defCdf, sizeof(defCdf));
    const int32_t dummyUdim = -1;
    udimTableBuf_ = makeUploadSsbo(&dummyUdim, sizeof(dummyUdim));
    GpuViewCamera dummyViewCam{};
    viewCamerasBuf_ = makeBuffer(
        sizeof(GpuViewCamera),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        true,
        false);
    std::memcpy(viewCamerasBuf_.mapped, &dummyViewCam, sizeof(dummyViewCam));
    flush(viewCamerasBuf_);

    // Persistent World-Space Radiance Hash-Grid Cache (262,144 cells = 10 MB VRAM) & Auto-Exposure state
    auto makeInitDevSsbo = [&](VkDeviceSize bytes) {
        return makeBuffer(
            bytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            false, false);
    };
    rcReadBuf_ = makeInitDevSsbo(VkDeviceSize(kRadianceCacheEntries) * 4u * sizeof(float));
    rcAccumBuf_ = makeInitDevSsbo(VkDeviceSize(kRadianceCacheEntries) * 4u * sizeof(uint32_t));
    rcTagsBuf_ = makeInitDevSsbo(VkDeviceSize(kRadianceCacheEntries) * 2u * sizeof(uint32_t));
    {
        std::array<uint32_t, 66> initExp{};
        float one = 1.0f;
        std::memcpy(&initExp[64], &one, sizeof(one));
        exposureBuf_ = makeUploadSsbo(initExp.data(), sizeof(initExp));
    }
    {
        const auto weightsF32 = buildDefaultNeuralDenoiseWeights();
        std::vector<uint16_t> weightsF16(weightsF32.size());
        for (size_t i = 0; i < weightsF32.size(); ++i) {
            weightsF16[i] = encodeHalfBits(weightsF32[i]);
        }
        neuralWeightsBuf_ = makeUploadSsbo(weightsF16.data(), weightsF16.size() * sizeof(uint16_t));
    }
    {
        const auto rrWeightsF32 = buildDefaultRrDenoiseWeights();
        std::vector<uint16_t> rrWeightsF16(rrWeightsF32.size());
        for (size_t i = 0; i < rrWeightsF32.size(); ++i) {
            rrWeightsF16[i] = encodeHalfBits(rrWeightsF32[i]);
        }
        rrWeightsBuf_ = makeUploadSsbo(rrWeightsF16.data(), rrWeightsF16.size() * sizeof(uint16_t));
    }

    // Helper to discover sibling v8.0 SPIR-V shaders alongside spirvPath without breaking C ABI signatures
    auto siblingSpv = [&](const char* filename) -> std::string {
        const size_t slash = spirvPath.find_last_of("/\\");
        const std::string dir = (slash == std::string::npos) ? std::string(".") : spirvPath.substr(0, slash);
        return dir + "/" + filename;
    };

    // Optional A-Trous Vulkan GPU denoiser pipeline
    if (!denoiseSpvPath.empty()) {
        std::ifstream checkFile(denoiseSpvPath, std::ios::binary);
        if (checkFile.good()) {
            initDenoiser(denoiseSpvPath);
        }
    }

    // Optional FXAA 3.11 Quality edge anti-aliasing pipeline
    if (!aaSpvPath.empty()) {
        std::ifstream checkAa(aaSpvPath, std::ios::binary);
        if (checkAa.good()) {
            initFxaa(aaSpvPath);
        }
    }

    // Optional Spatiotemporal ReSTIR-GI Spatial Reuse pipeline (Pass 1.5)
    if (!restirGiSpvPath.empty()) {
        std::ifstream checkRgi(restirGiSpvPath, std::ios::binary);
        if (checkRgi.good()) {
            initRestirGiSpatial(restirGiSpvPath);
        }
    }

    // Optional v8.0 sibling pipelines: Radiance Cache Resolve, Post-FX, TAAU, Specular ReSTIR, Neural WMMA/ALU, Wavefront
    {
        const std::string rcPath = siblingSpv("radeon-pathtracer-rc-resolve.comp.spv");
        if (std::ifstream(rcPath, std::ios::binary).good()) {
            initRcResolve(rcPath);
        }
        const std::string postPath = siblingSpv("radeon-pathtracer-post.comp.spv");
        if (std::ifstream(postPath, std::ios::binary).good()) {
            initPost(postPath);
        }
        const std::string taauPath = siblingSpv("radeon-pathtracer-taau.comp.spv");
        if (std::ifstream(taauPath, std::ios::binary).good()) {
            initTaau(taauPath);
        }
        const std::string specPath = siblingSpv("radeon-pathtracer-restir-spec.comp.spv");
        if (std::ifstream(specPath, std::ios::binary).good()) {
            initRestirSpec(specPath);
        }
        const std::string nWmmaPath = siblingSpv("radeon-pathtracer-neural-wmma.comp.spv");
        const std::string nAluPath = siblingSpv("radeon-pathtracer-neural-alu.comp.spv");
        if ((coopMatrixSupported_ && std::ifstream(nWmmaPath, std::ios::binary).good()) ||
            std::ifstream(nAluPath, std::ios::binary).good()) {
            initNeuralDenoiser(coopMatrixSupported_ ? nWmmaPath : std::string(), nAluPath);
        }
        const std::string rrGbufPath = siblingSpv("radeon-pathtracer-gbuf-primary.comp.spv");
        const std::string rrWmmaPath = siblingSpv("radeon-pathtracer-wmma-rr.comp.spv");
        const std::string rrAluPath = siblingSpv("radeon-pathtracer-alu-rr.comp.spv");
        if (std::ifstream(rrGbufPath, std::ios::binary).good() &&
            ((coopMatrixSupported_ && std::ifstream(rrWmmaPath, std::ios::binary).good()) ||
             std::ifstream(rrAluPath, std::ios::binary).good())) {
            initRayRecon(rrGbufPath, coopMatrixSupported_ ? rrWmmaPath : std::string(), rrAluPath);
        }
        const std::string wfRay = siblingSpv("radeon-pathtracer-wf-raygen.comp.spv");
        const std::string wfInt = siblingSpv("radeon-pathtracer-wf-intersect.comp.spv");
        const std::string wfSrt = siblingSpv("radeon-pathtracer-wf-sort.comp.spv");
        const std::string wfShd = siblingSpv("radeon-pathtracer-wf-shade.comp.spv");
        const std::string wfShw = siblingSpv("radeon-pathtracer-wf-shadow.comp.spv");
        const std::string wfRes = siblingSpv("radeon-pathtracer-wf-resolve.comp.spv");
        if (std::ifstream(wfRay, std::ios::binary).good() &&
            std::ifstream(wfInt, std::ios::binary).good() &&
            std::ifstream(wfSrt, std::ios::binary).good() &&
            std::ifstream(wfShd, std::ios::binary).good() &&
            std::ifstream(wfShw, std::ios::binary).good() &&
            std::ifstream(wfRes, std::ios::binary).good()) {
            initWavefront(wfRay, wfInt, wfSrt, wfShd, wfShw, wfRes);
        }
        const std::string gsProj = siblingSpv("radeon-pathtracer-gs-project.comp.spv");
        const std::string gsPref = siblingSpv("radeon-pathtracer-gs-prefix.comp.spv");
        const std::string gsBin = siblingSpv("radeon-pathtracer-gs-bin.comp.spv");
        const std::string gsRast = siblingSpv("radeon-pathtracer-gs-raster.comp.spv");
        if (std::ifstream(gsProj, std::ios::binary).good() &&
            std::ifstream(gsPref, std::ios::binary).good() &&
            std::ifstream(gsBin, std::ios::binary).good() &&
            std::ifstream(gsRast, std::ios::binary).good()) {
            initGaussianSplat(gsProj, gsPref, gsBin, gsRast);
        }
    }

    // High-FPS RL / VLA vision preset (set defaults first so explicit ISAAC_RADEON_PT_* vars still override)
    rlFastEnabled_ = isaac_radeon::envBool("ISAAC_RADEON_PT_RL_FAST", rlFastEnabled_, "PT_VK");
    if (rlFastEnabled_) {
        denoiserMode_ = "atrous-fast";
        restirGiSpatialEnabled_ = false;
        restirSpecEnabled_ = false;
        radianceCacheMode_ = "on";
        bloomStrength_ = 0.0f;
    }

    // Optional Intel OIDN 2.x AI Denoiser (dlopen -> native AMD HIP GPU or CPU)
    denoiserMode_ = isaac_radeon::envChoice(
        "ISAAC_RADEON_PT_DENOISER",
        denoiserMode_.c_str(),
        {"auto", "atrous", "atrous-fast", "neural", "neural-wmma", "neural-alu", "rr", "wmma-rr", "alu-rr", "oidn", "oidn-always", "off"},
        "PT_VK");
    temporalEnabled_ = isaac_radeon::envBool("ISAAC_RADEON_PT_TEMPORAL", temporalEnabled_, "PT_VK");
    restirEnabled_ = isaac_radeon::envBool("ISAAC_RADEON_PT_RESTIR", restirEnabled_, "PT_VK");
    restirGiEnabled_ = isaac_radeon::envBool("ISAAC_RADEON_PT_RESTIR_GI", restirGiEnabled_, "PT_VK");
    restirGiSpatialEnabled_ =
        isaac_radeon::envBool("ISAAC_RADEON_PT_RESTIR_GI_SPATIAL", restirGiSpatialEnabled_, "PT_VK");
    restirSpecEnabled_ = isaac_radeon::envBool("ISAAC_RADEON_PT_RESTIR_SPEC", restirSpecEnabled_, "PT_VK");
    wavefrontMode_ = isaac_radeon::envChoice(
        "ISAAC_RADEON_PT_WAVEFRONT",
        wavefrontMode_.c_str(),
        {"0", "1", "off", "on", "auto", "true", "false"},
        "PT_VK");
    if (wavefrontMode_ == "true") wavefrontMode_ = "1";
    else if (wavefrontMode_ == "false") wavefrontMode_ = "0";
    fxaaEnabled_ = isaac_radeon::envBool("ISAAC_RADEON_PT_FXAA", fxaaEnabled_, "PT_VK");
    radianceCacheMode_ = isaac_radeon::envChoice(
        "ISAAC_RADEON_PT_RADIANCE_CACHE",
        radianceCacheMode_.c_str(),
        {"auto", "on", "off", "1", "0", "true", "false"},
        "PT_VK");
    if (radianceCacheMode_ == "1" || radianceCacheMode_ == "true") radianceCacheMode_ = "on";
    else if (radianceCacheMode_ == "0" || radianceCacheMode_ == "false") radianceCacheMode_ = "off";
    upscalerMode_ = isaac_radeon::envChoice(
        "ISAAC_RADEON_PT_UPSCALER",
        upscalerMode_.c_str(),
        {"taau", "spatial"},
        "PT_VK");
    const float parsedBloom = isaac_radeon::envFloat("ISAAC_RADEON_PT_BLOOM", -1.0f, 0.0f, 1.0f, "PT_VK");
    if (parsedBloom >= 0.0f) {
        bloomExplicit_ = true;
        bloomStrength_ = parsedBloom;
    }
    bloomThreshold_ = isaac_radeon::envFloat("ISAAC_RADEON_PT_BLOOM_THRESHOLD", bloomThreshold_, 0.5f, 20.0f, "PT_VK");
    autoExposureEnabled_ = isaac_radeon::envBool("ISAAC_RADEON_PT_AUTO_EXPOSURE", autoExposureEnabled_, "PT_VK");
    motionBlurScale_ = isaac_radeon::envFloat("ISAAC_RADEON_PT_MOTION_BLUR", motionBlurScale_, 0.0f, 1.0f, "PT_VK");
    const float parsedScale = isaac_radeon::envFloat("ISAAC_RADEON_PT_RENDER_SCALE", -1.0f, 0.5f, 1.0f, "PT_VK");
    if (parsedScale >= 0.0f) {
        renderScaleExplicit_ = true;
        renderScale_ = parsedScale;
    } else if (denoiserMode_ == "rr" || denoiserMode_ == "wmma-rr" || denoiserMode_ == "alu-rr") {
        renderScale_ = 0.5f;
    }
    stats_.renderScale = renderScale_;
    blasCompactionEnabled_ =
        isaac_radeon::envBool("ISAAC_RADEON_PT_BLAS_COMPACTION", blasCompactionEnabled_, "PT_VK");
    gpuProfileEnabled_ =
        isaac_radeon::envBool("HD_RADEON_PROFILE", false, "PT_VK") ||
        isaac_radeon::envBool("ISAAC_RADEON_PT_PROFILE", false, "PT_VK");
    if (isaac_radeon_trace_path()) {
        char escDev[192], escBdf[48], extra[512];
        isaac_radeon_json_escape(deviceName_.c_str(), escDev, sizeof(escDev));
        isaac_radeon_json_escape(devicePciBusId_.c_str(), escBdf, sizeof(escBdf));
        std::snprintf(
            extra,
            sizeof(extra),
            "\"device\":\"%s\",\"pci_bus_id\":\"%s\",\"is_igpu\":%s,\"ext_mem_fd\":%s,\"render_scale\":%.3f",
            escDev,
            escBdf,
            isIntegratedApu_ ? "true" : "false",
            extMemFdSupported_ ? "true" : "false",
            static_cast<double>(renderScale_));
        isaac_radeon_trace_event("PT_VK", "device_selected", extra);
    }
    if (denoiserMode_ != "atrous" && denoiserMode_ != "atrous-fast" && denoiserMode_ != "off" &&
        denoiserMode_ != "neural" && denoiserMode_ != "neural-wmma" && denoiserMode_ != "neural-alu" &&
        denoiserMode_ != "rr" && denoiserMode_ != "wmma-rr" && denoiserMode_ != "alu-rr") {
        oidn_.init(/*preferHip=*/true);
    }
}

void PathTracerEngine::cleanup() {
    if (!device_) {
        if (instance_) vkDestroyInstance(instance_, nullptr);
        instance_ = VK_NULL_HANDLE;
        return;
    }
    vkDeviceWaitIdle(device_);
    cleanupGaussianSplat();
    clearScene();
    clearTextures();
    destroyGpuTexture(defaultTexture_);
    if (texSamplerHdri_) { vkDestroySampler(device_, texSamplerHdri_, nullptr); texSamplerHdri_ = VK_NULL_HANDLE; }
    if (texSamplerRepeat_) { vkDestroySampler(device_, texSamplerRepeat_, nullptr); texSamplerRepeat_ = VK_NULL_HANDLE; }
    freeBuffer(viewCamerasBuf_);
    freeBuffer(udimTableBuf_);
    freeBuffer(envCdfBuf_);
    freeBuffer(texMetaBuf_);
    freeBuffer(camUbo_);
    freeBuffer(wfPixStateBuf_);
    freeBuffer(wfPixGbufBuf_);
    freeBuffer(wfPixQBuf_);
    freeBuffer(wfShadowBuf_);
    freeBuffer(wfSortedHitBuf_);
    freeBuffer(wfHitBuf_);
    freeBuffer(wfRayBuf_[1]);
    freeBuffer(wfRayBuf_[0]);
    freeBuffer(wfCountersBuf_);
    freeBuffer(spatialSpecResBuf_);
    freeBuffer(curSpecResBuf_);
    freeBuffer(rrHistSpecBuf_[1]);
    freeBuffer(rrHistSpecBuf_[0]);
    freeBuffer(rrHistDiffBuf_[1]);
    freeBuffer(rrHistDiffBuf_[0]);
    freeBuffer(rrMotionBuf_);
    freeBuffer(rrGbufEmitBuf_);
    freeBuffer(rrGbufSpecAlbBuf_);
    freeBuffer(rrGbufAlbedoBuf_);
    freeBuffer(rrGbufNDBuf_[1]);
    freeBuffer(rrGbufNDBuf_[0]);
    freeBuffer(rrWeightsBuf_);
    freeBuffer(neuralWeightsBuf_);
    freeBuffer(rcTagsBuf_);
    freeBuffer(rcAccumBuf_);
    freeBuffer(rcReadBuf_);
    freeBuffer(taauHistBuf_[1]);
    freeBuffer(taauHistBuf_[0]);
    freeBuffer(neuralHistBuf_[1]);
    freeBuffer(neuralHistBuf_[0]);
    freeBuffer(exposureBuf_);
    freeBuffer(bloomPongBuf_);
    freeBuffer(bloomPingBuf_);
    freeBuffer(postOutBuf_);
    freeBuffer(motionVecBuf_);
    freeBuffer(prevIdsBuf_);
    freeBuffer(outIdsBuf_);
    freeBuffer(outDepthBuf_);
    freeBuffer(outColorBuf_);
    freeBuffer(stageIdsBuf_);
    freeBuffer(stageDepthBuf_);
    freeBuffer(stageHalfBuf_);
    freeBuffer(stageNormalBuf_);
    freeBuffer(stageAlbedoBuf_);
    freeBuffer(stageColorBuf_);
    freeBuffer(prevGiReservoirsBuf_);
    freeBuffer(spatialGiReservoirsBuf_);
    freeBuffer(curGiReservoirsBuf_);
    freeBuffer(prevReservoirsBuf_);
    freeBuffer(curReservoirsBuf_);
    freeBuffer(prevMomentsBuf_);
    freeBuffer(momentsBuf_);
    freeBuffer(gbufAlbedoBuf_);
    freeBuffer(prevGbufNormalDepthBuf_);
    freeBuffer(gbufNormalDepthBuf_);
    freeBuffer(denoiseSpecPongBuf_);
    freeBuffer(denoiseSpecPingBuf_);
    freeBuffer(denoisePongBuf_);
    freeBuffer(denoisePingBuf_);
    freeBuffer(gbufSpecAlbedoBuf_);
    freeBuffer(emitGbufBuf_);
    freeBuffer(prevSpecAccumBuf_);
    freeBuffer(specAccumBuf_);
    freeBuffer(prevDiffAccumBuf_);
    freeBuffer(diffAccumBuf_);
    freeBuffer(accumBuf_);
    auto destroyPipe = [&](VkPipeline& p, VkShaderModule& s, VkPipelineLayout& pl, VkDescriptorPool& dp, VkDescriptorSetLayout& dl) {
        if (p) vkDestroyPipeline(device_, p, nullptr);
        if (s) vkDestroyShaderModule(device_, s, nullptr);
        if (pl) vkDestroyPipelineLayout(device_, pl, nullptr);
        if (dp) vkDestroyDescriptorPool(device_, dp, nullptr);
        if (dl) vkDestroyDescriptorSetLayout(device_, dl, nullptr);
    };
    destroyPipe(wfResolvePipeline_, wfResolveShader_, wfResolvePipelineLayout_, wfResolvePool_, wfResolveLayout_);
    destroyPipe(wfShadowPipeline_, wfShadowShader_, wfShadowPipelineLayout_, wfShadowPool_, wfShadowLayout_);
    destroyPipe(wfShadePipeline_, wfShadeShader_, wfShadePipelineLayout_, wfShadePool_, wfShadeLayout_);
    destroyPipe(wfSortPipeline_, wfSortShader_, wfSortPipelineLayout_, wfSortPool_, wfSortLayout_);
    destroyPipe(wfIntersectPipeline_, wfIntersectShader_, wfIntersectPipelineLayout_, wfIntersectPool_, wfIntersectLayout_);
    destroyPipe(wfRaygenPipeline_, wfRaygenShader_, wfRaygenPipelineLayout_, wfRaygenPool_, wfRaygenLayout_);
    if (rrAluPipeline_) vkDestroyPipeline(device_, rrAluPipeline_, nullptr);
    if (rrAluShader_) vkDestroyShaderModule(device_, rrAluShader_, nullptr);
    if (rrWmmaPipeline_) vkDestroyPipeline(device_, rrWmmaPipeline_, nullptr);
    if (rrWmmaShader_) vkDestroyShaderModule(device_, rrWmmaShader_, nullptr);
    if (rrDenoisePipelineLayout_) vkDestroyPipelineLayout(device_, rrDenoisePipelineLayout_, nullptr);
    if (rrDenoisePool_) vkDestroyDescriptorPool(device_, rrDenoisePool_, nullptr);
    if (rrDenoiseLayout_) vkDestroyDescriptorSetLayout(device_, rrDenoiseLayout_, nullptr);
    destroyPipe(rrGbufPipeline_, rrGbufShader_, rrGbufPipelineLayout_, rrGbufPool_, rrGbufLayout_);
    if (neuralWmmaPipeline_) vkDestroyPipeline(device_, neuralWmmaPipeline_, nullptr);
    if (neuralWmmaShader_) vkDestroyShaderModule(device_, neuralWmmaShader_, nullptr);
    if (neuralAluPipeline_) vkDestroyPipeline(device_, neuralAluPipeline_, nullptr);
    if (neuralAluShader_) vkDestroyShaderModule(device_, neuralAluShader_, nullptr);
    if (neuralPipelineLayout_) vkDestroyPipelineLayout(device_, neuralPipelineLayout_, nullptr);
    if (neuralPool_) vkDestroyDescriptorPool(device_, neuralPool_, nullptr);
    if (neuralLayout_) vkDestroyDescriptorSetLayout(device_, neuralLayout_, nullptr);
    destroyPipe(specResPipeline_, specResShader_, specResPipelineLayout_, specResPool_, specResLayout_);
    if (taauPipeline_) vkDestroyPipeline(device_, taauPipeline_, nullptr);
    if (taauShader_) vkDestroyShaderModule(device_, taauShader_, nullptr);
    if (taauPipelineLayout_) vkDestroyPipelineLayout(device_, taauPipelineLayout_, nullptr);
    if (taauPool_) vkDestroyDescriptorPool(device_, taauPool_, nullptr);
    if (taauLayout_) vkDestroyDescriptorSetLayout(device_, taauLayout_, nullptr);
    if (postPipeline_) vkDestroyPipeline(device_, postPipeline_, nullptr);
    if (postShader_) vkDestroyShaderModule(device_, postShader_, nullptr);
    if (postPipelineLayout_) vkDestroyPipelineLayout(device_, postPipelineLayout_, nullptr);
    if (postPool_) vkDestroyDescriptorPool(device_, postPool_, nullptr);
    if (postLayout_) vkDestroyDescriptorSetLayout(device_, postLayout_, nullptr);
    if (rcResolvePipeline_) vkDestroyPipeline(device_, rcResolvePipeline_, nullptr);
    if (rcResolveShader_) vkDestroyShaderModule(device_, rcResolveShader_, nullptr);
    if (rcResolvePipelineLayout_) vkDestroyPipelineLayout(device_, rcResolvePipelineLayout_, nullptr);
    if (rcResolvePool_) vkDestroyDescriptorPool(device_, rcResolvePool_, nullptr);
    if (rcResolveLayout_) vkDestroyDescriptorSetLayout(device_, rcResolveLayout_, nullptr);
    if (giSpatialPipeline_) vkDestroyPipeline(device_, giSpatialPipeline_, nullptr);
    if (giSpatialShader_) vkDestroyShaderModule(device_, giSpatialShader_, nullptr);
    if (giSpatialPipelineLayout_) vkDestroyPipelineLayout(device_, giSpatialPipelineLayout_, nullptr);
    if (giSpatialPool_) vkDestroyDescriptorPool(device_, giSpatialPool_, nullptr);
    if (giSpatialLayout_) vkDestroyDescriptorSetLayout(device_, giSpatialLayout_, nullptr);
    if (aaPipeline_) vkDestroyPipeline(device_, aaPipeline_, nullptr);
    if (aaShader_) vkDestroyShaderModule(device_, aaShader_, nullptr);
    if (aaPipelineLayout_) vkDestroyPipelineLayout(device_, aaPipelineLayout_, nullptr);
    if (aaPool_) vkDestroyDescriptorPool(device_, aaPool_, nullptr);
    if (aaLayout_) vkDestroyDescriptorSetLayout(device_, aaLayout_, nullptr);
    if (denoisePipeline_) vkDestroyPipeline(device_, denoisePipeline_, nullptr);
    if (denoiseShader_) vkDestroyShaderModule(device_, denoiseShader_, nullptr);
    if (denoisePipelineLayout_) vkDestroyPipelineLayout(device_, denoisePipelineLayout_, nullptr);
    if (denoisePool_) vkDestroyDescriptorPool(device_, denoisePool_, nullptr);
    if (denoiseLayout_) vkDestroyDescriptorSetLayout(device_, denoiseLayout_, nullptr);
    if (pipeline_) vkDestroyPipeline(device_, pipeline_, nullptr);
    if (shader_) vkDestroyShaderModule(device_, shader_, nullptr);
    if (pipelineLayout_) vkDestroyPipelineLayout(device_, pipelineLayout_, nullptr);
    if (descriptorPool_) vkDestroyDescriptorPool(device_, descriptorPool_, nullptr);
    if (descriptorLayout_) vkDestroyDescriptorSetLayout(device_, descriptorLayout_, nullptr);
    if (tsQueryPool_) { vkDestroyQueryPool(device_, tsQueryPool_, nullptr); tsQueryPool_ = VK_NULL_HANDLE; }
    if (fence_) vkDestroyFence(device_, fence_, nullptr);
    if (commandPool_) vkDestroyCommandPool(device_, commandPool_, nullptr);
    vkDestroyDevice(device_, nullptr);
    device_ = VK_NULL_HANDLE;
    if (instance_) vkDestroyInstance(instance_, nullptr);
    instance_ = VK_NULL_HANDLE;
}

} // namespace radeon_pt
