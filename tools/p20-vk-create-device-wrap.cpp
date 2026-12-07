#include <vulkan/vulkan.h>

// P20 links this file with GNU ld wrappers. P18 already supplies a timeline
// feature struct for the producer. The distinct P20 importer does not, so the
// create-device wrapper adds the Vulkan timeline feature only when absent.
// The external-semaphore capability wrapper also makes the query describe the
// TIMELINE semaphore P20 really transports, rather than Vulkan's default BINARY
// semaphore type.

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
    if (base->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES) {
      return true;
    }
    if (base->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES) {
      auto * v12 = reinterpret_cast<const VkPhysicalDeviceVulkan12Features *>(base);
      if (v12->timelineSemaphore == VK_TRUE) return true;
    }
    base = base->pNext;
  }
  return false;
}

}  // namespace

extern "C" VkResult __wrap_vkCreateDevice(
    VkPhysicalDevice physicalDevice,
    const VkDeviceCreateInfo * pCreateInfo,
    const VkAllocationCallbacks * pAllocator,
    VkDevice * pDevice)
{
  if (pCreateInfo == nullptr || hasTimelineFeatureStruct(pCreateInfo->pNext)) {
    return __real_vkCreateDevice(physicalDevice, pCreateInfo, pAllocator, pDevice);
  }

  VkPhysicalDeviceTimelineSemaphoreFeatures supported{
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES};
  VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
  features.pNext = &supported;
  vkGetPhysicalDeviceFeatures2(physicalDevice, &features);
  if (!supported.timelineSemaphore) {
    return VK_ERROR_FEATURE_NOT_PRESENT;
  }

  VkPhysicalDeviceTimelineSemaphoreFeatures enabled{
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES};
  enabled.timelineSemaphore = VK_TRUE;
  enabled.pNext = const_cast<void *>(pCreateInfo->pNext);
  VkDeviceCreateInfo patched = *pCreateInfo;
  patched.pNext = &enabled;
  return __real_vkCreateDevice(physicalDevice, &patched, pAllocator, pDevice);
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
