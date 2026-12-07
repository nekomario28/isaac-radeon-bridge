#include <vulkan/vulkan.h>

#include <cstdint>

// Link-time transport overlay for P22 Phase 2.
//
// The proven P20 shim still decides which exact P19 allocations are externally
// exportable. This wrapper only broadens those allocations from OPAQUE_FD to
// OPAQUE_FD|DMA_BUF and lets the existing P20 importer ABI be reused with a
// DMA_BUF handle when requested. It owns no allocator, slot pool, or lifetime
// state. DMA_BUF FDs themselves are exported directly from the canonical P19
// VkDeviceMemory by the P22 transport comparator.

extern "C" VkResult __real_vkCreateBuffer(
    VkDevice device, const VkBufferCreateInfo * pCreateInfo,
    const VkAllocationCallbacks * pAllocator, VkBuffer * pBuffer);
extern "C" VkResult __real_vkAllocateMemory(
    VkDevice device, const VkMemoryAllocateInfo * pAllocateInfo,
    const VkAllocationCallbacks * pAllocator, VkDeviceMemory * pMemory);

namespace {
thread_local bool gDmaBufImportMode = false;
}  // namespace

extern "C" void irv22_set_dma_import_mode(uint32_t enabled)
{
    gDmaBufImportMode = enabled != 0;
}

extern "C" VkResult __wrap_vkCreateBuffer(
    VkDevice device, const VkBufferCreateInfo * pCreateInfo,
    const VkAllocationCallbacks * pAllocator, VkBuffer * pBuffer)
{
#ifndef VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT
    return __real_vkCreateBuffer(device, pCreateInfo, pAllocator, pBuffer);
#else
    if (pCreateInfo == nullptr || pCreateInfo->pNext == nullptr)
        return __real_vkCreateBuffer(device, pCreateInfo, pAllocator, pBuffer);

    auto * base = static_cast<const VkBaseInStructure *>(pCreateInfo->pNext);
    if (base->sType != VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO)
        return __real_vkCreateBuffer(device, pCreateInfo, pAllocator, pBuffer);

    auto * external = reinterpret_cast<const VkExternalMemoryBufferCreateInfo *>(base);
    if ((external->handleTypes & VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT) == 0)
        return __real_vkCreateBuffer(device, pCreateInfo, pAllocator, pBuffer);

    VkExternalMemoryBufferCreateInfo patchedExternal = *external;
    patchedExternal.handleTypes = gDmaBufImportMode
        ? VkExternalMemoryHandleTypeFlags(VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT)
        : VkExternalMemoryHandleTypeFlags(
              external->handleTypes | VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT);

    VkBufferCreateInfo patched = *pCreateInfo;
    patched.pNext = &patchedExternal;
    return __real_vkCreateBuffer(device, &patched, pAllocator, pBuffer);
#endif
}

extern "C" VkResult __wrap_vkAllocateMemory(
    VkDevice device, const VkMemoryAllocateInfo * pAllocateInfo,
    const VkAllocationCallbacks * pAllocator, VkDeviceMemory * pMemory)
{
#ifndef VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT
    return __real_vkAllocateMemory(device, pAllocateInfo, pAllocator, pMemory);
#else
    if (pAllocateInfo == nullptr || pAllocateInfo->pNext == nullptr)
        return __real_vkAllocateMemory(device, pAllocateInfo, pAllocator, pMemory);

    auto * base = static_cast<const VkBaseInStructure *>(pAllocateInfo->pNext);
    if (base->sType == VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO) {
        auto * exportInfo = reinterpret_cast<const VkExportMemoryAllocateInfo *>(base);
        if ((exportInfo->handleTypes & VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT) != 0) {
            VkExportMemoryAllocateInfo patchedExport = *exportInfo;
            patchedExport.handleTypes |= VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
            VkMemoryAllocateInfo patched = *pAllocateInfo;
            patched.pNext = &patchedExport;
            return __real_vkAllocateMemory(device, &patched, pAllocator, pMemory);
        }
    }

    if (gDmaBufImportMode && base->sType == VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR) {
        auto * importInfo = reinterpret_cast<const VkImportMemoryFdInfoKHR *>(base);
        if (importInfo->handleType == VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT) {
            VkImportMemoryFdInfoKHR patchedImport = *importInfo;
            patchedImport.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
            VkMemoryAllocateInfo patched = *pAllocateInfo;
            patched.pNext = &patchedImport;
            return __real_vkAllocateMemory(device, &patched, pAllocator, pMemory);
        }
    }

    return __real_vkAllocateMemory(device, pAllocateInfo, pAllocator, pMemory);
#endif
}
