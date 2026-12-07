#include <vulkan/vulkan.h>

#include <cstring>
#include <vector>

// P22 Phase 2 keeps P21/P20's device contract but additionally enables the
// Linux DMA-BUF device extension on every logical device created by the P22
// build. Timeline-semaphore behavior is identical to the proven P20 wrapper.

extern "C" VkResult __real_vkCreateDevice(
    VkPhysicalDevice physicalDevice,
    const VkDeviceCreateInfo * pCreateInfo,
    const VkAllocationCallbacks * pAllocator,
    VkDevice * pDevice);

extern "C" void __real_vkGetPhysicalDeviceExternalSemaphoreProperties(
    VkPhysicalDevice physicalDevice,
    const VkPhysicalDeviceExternalSemaphoreInfo * pExternalSemaphoreInfo,
    VkExternalSemaphoreProperties * pExternalSemaphoreProperties);

namespace {

bool hasTimelineFeatureStruct(const void * pNext)
{
    auto * base = static_cast<const VkBaseInStructure *>(pNext);
    while (base != nullptr) {
        if (base->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES)
            return true;
        if (base->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES) {
            auto * v12 = reinterpret_cast<const VkPhysicalDeviceVulkan12Features *>(base);
            if (v12->timelineSemaphore == VK_TRUE) return true;
        }
        base = base->pNext;
    }
    return false;
}

bool hasDeviceExtension(VkPhysicalDevice physicalDevice, const char * name)
{
    uint32_t count = 0;
    if (vkEnumerateDeviceExtensionProperties(physicalDevice, nullptr, &count, nullptr) != VK_SUCCESS)
        return false;
    std::vector<VkExtensionProperties> props(count);
    if (vkEnumerateDeviceExtensionProperties(
            physicalDevice, nullptr, &count, props.data()) != VK_SUCCESS)
        return false;
    for (const auto & prop : props)
        if (std::strcmp(prop.extensionName, name) == 0) return true;
    return false;
}

bool containsExtension(const std::vector<const char *> & names, const char * wanted)
{
    for (const char * name : names)
        if (std::strcmp(name, wanted) == 0) return true;
    return false;
}

}  // namespace

extern "C" VkResult __wrap_vkCreateDevice(
    VkPhysicalDevice physicalDevice,
    const VkDeviceCreateInfo * pCreateInfo,
    const VkAllocationCallbacks * pAllocator,
    VkDevice * pDevice)
{
    if (pCreateInfo == nullptr) return VK_ERROR_INITIALIZATION_FAILED;

#ifndef VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME
    return VK_ERROR_EXTENSION_NOT_PRESENT;
#else
    if (!hasDeviceExtension(physicalDevice, VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME))
        return VK_ERROR_EXTENSION_NOT_PRESENT;

    std::vector<const char *> extensions;
    extensions.reserve(pCreateInfo->enabledExtensionCount + 1);
    for (uint32_t i = 0; i < pCreateInfo->enabledExtensionCount; ++i)
        extensions.push_back(pCreateInfo->ppEnabledExtensionNames[i]);
    if (!containsExtension(extensions, VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME))
        extensions.push_back(VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME);

    VkDeviceCreateInfo patched = *pCreateInfo;
    patched.enabledExtensionCount = uint32_t(extensions.size());
    patched.ppEnabledExtensionNames = extensions.data();

    VkPhysicalDeviceTimelineSemaphoreFeatures enabled{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES};
    if (!hasTimelineFeatureStruct(pCreateInfo->pNext)) {
        VkPhysicalDeviceTimelineSemaphoreFeatures supported{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES};
        VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        features.pNext = &supported;
        vkGetPhysicalDeviceFeatures2(physicalDevice, &features);
        if (!supported.timelineSemaphore) return VK_ERROR_FEATURE_NOT_PRESENT;
        enabled.timelineSemaphore = VK_TRUE;
        enabled.pNext = const_cast<void *>(pCreateInfo->pNext);
        patched.pNext = &enabled;
    }

    return __real_vkCreateDevice(physicalDevice, &patched, pAllocator, pDevice);
#endif
}

extern "C" void __wrap_vkGetPhysicalDeviceExternalSemaphoreProperties(
    VkPhysicalDevice physicalDevice,
    const VkPhysicalDeviceExternalSemaphoreInfo * pExternalSemaphoreInfo,
    VkExternalSemaphoreProperties * pExternalSemaphoreProperties)
{
    if (pExternalSemaphoreInfo == nullptr ||
        pExternalSemaphoreInfo->pNext != nullptr ||
        pExternalSemaphoreInfo->handleType !=
            VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT) {
        __real_vkGetPhysicalDeviceExternalSemaphoreProperties(
            physicalDevice, pExternalSemaphoreInfo, pExternalSemaphoreProperties);
        return;
    }

    VkSemaphoreTypeCreateInfo timeline{
        VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
    timeline.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    timeline.initialValue = 0;
    VkPhysicalDeviceExternalSemaphoreInfo patched = *pExternalSemaphoreInfo;
    patched.pNext = &timeline;
    __real_vkGetPhysicalDeviceExternalSemaphoreProperties(
        physicalDevice, &patched, pExternalSemaphoreProperties);
}
