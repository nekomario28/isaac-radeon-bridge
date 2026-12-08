// Copyright 2026 isaac-radeon-bridge contributors
// SPDX-License-Identifier: Apache-2.0
//
// Live Vulkan <-> ZLUDA (CUDA Driver API) zero-copy external memory &
// binary/timeline semaphore verification probe for AMD Radeon Linux.

#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;
typedef void *CUstream;
typedef void *CUexternalMemory;
typedef void *CUexternalSemaphore;
typedef void *CUmipmappedArray;
typedef void *CUarray;
typedef uint64_t CUdeviceptr;

typedef struct {
    unsigned int type;
    union {
        int fd;
        struct {
            void *handle;
            const void *name;
        } win32;
        const void *nvSciBufObject;
    } handle;
    unsigned long long size;
    unsigned int flags;
    unsigned int reserved[16];
} CUDA_EXTERNAL_MEMORY_HANDLE_DESC;

typedef struct {
    unsigned long long offset;
    unsigned long long size;
    unsigned int flags;
    unsigned int reserved[16];
} CUDA_EXTERNAL_MEMORY_BUFFER_DESC;

typedef struct {
    size_t Width;
    size_t Height;
    size_t Depth;
    unsigned int Format;
    unsigned int NumChannels;
    unsigned int Flags;
} CUDA_ARRAY3D_DESCRIPTOR;

typedef struct {
    unsigned long long offset;
    CUDA_ARRAY3D_DESCRIPTOR arrayDesc;
    unsigned int numLevels;
    unsigned int reserved[16];
} CUDA_EXTERNAL_MEMORY_MIPMAPPED_ARRAY_DESC;

typedef struct {
    unsigned int type;
    union {
        int fd;
        struct {
            void *handle;
            const void *name;
        } win32;
        const void *nvSciSyncObj;
    } handle;
    unsigned int flags;
    unsigned int reserved[16];
} CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC;

typedef struct {
    struct {
        struct {
            unsigned long long value;
        } fence;
        union {
            void *fence;
            unsigned long long reserved;
        } nvSciSync;
        struct {
            unsigned long long key;
        } keyedMutex;
        unsigned int reserved[12];
    } params;
    unsigned int flags;
    unsigned int reserved[16];
} CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS;

typedef struct {
    struct {
        struct {
            unsigned long long value;
        } fence;
        union {
            void *fence;
            unsigned long long reserved;
        } nvSciSync;
        struct {
            unsigned long long key;
            unsigned int timeoutMs;
        } keyedMutex;
        unsigned int reserved[10];
    } params;
    unsigned int flags;
    unsigned int reserved[16];
} CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS;

#define CHECK_VK(x)                                                                 \
    do {                                                                            \
        VkResult r_ = (x);                                                          \
        if (r_ != VK_SUCCESS) {                                                     \
            fprintf(stderr, "VK fail %d at %s:%d\n", r_, __FILE__, __LINE__);       \
            return 1;                                                               \
        }                                                                           \
    } while (0)

#define CHECK_CU(x)                                                                 \
    do {                                                                            \
        CUresult r_ = (x);                                                          \
        if (r_ != 0) {                                                              \
            fprintf(stderr, "CU fail %d at %s:%d\n", r_, __FILE__, __LINE__);       \
            return 1;                                                               \
        }                                                                           \
    } while (0)

static void host_cb(void *arg) {
    int *p = (int *)arg;
    *p = 12345;
}

int main(int argc, char **argv) {
    const char *libcuda_path = (argc > 1 && argv[1][0]) ? argv[1] : getenv("ZLUDA_LIBCUDA_PATH");
    if (!libcuda_path || !libcuda_path[0]) {
        libcuda_path = "libcuda.so.1";
    }
    void *lib = dlopen(libcuda_path, RTLD_NOW | RTLD_GLOBAL);
    if (!lib) {
        fprintf(stderr, "dlopen(%s) failed: %s\n", libcuda_path, dlerror());
        return 1;
    }

    CUresult (*cuInit)(unsigned int) = dlsym(lib, "cuInit");
    CUresult (*cuDeviceGet)(CUdevice *, int) = dlsym(lib, "cuDeviceGet");
    CUresult (*cuDeviceGetAttribute)(int *, int, CUdevice) = dlsym(lib, "cuDeviceGetAttribute");
    CUresult (*cuCtxCreate_v2)(CUcontext *, unsigned int, CUdevice) = dlsym(lib, "cuCtxCreate_v2");
    CUresult (*cuCtxDestroy_v2)(CUcontext) = dlsym(lib, "cuCtxDestroy_v2");
    CUresult (*cuStreamCreate)(CUstream *, unsigned int) = dlsym(lib, "cuStreamCreate");
    CUresult (*cuStreamSynchronize)(CUstream) = dlsym(lib, "cuStreamSynchronize");
    CUresult (*cuStreamDestroy_v2)(CUstream) = dlsym(lib, "cuStreamDestroy_v2");
    CUresult (*cuMemcpyDtoH_v2)(void *, CUdeviceptr, size_t) = dlsym(lib, "cuMemcpyDtoH_v2");
    CUresult (*cuMemcpyHtoD_v2)(CUdeviceptr, const void *, size_t) = dlsym(lib, "cuMemcpyHtoD_v2");
    CUresult (*cuMemFree_v2)(CUdeviceptr) = dlsym(lib, "cuMemFree_v2");
    CUresult (*cuPointerGetAttribute)(void *, int, CUdeviceptr) = dlsym(lib, "cuPointerGetAttribute");
    CUresult (*cuImportExternalMemory)(CUexternalMemory *, const CUDA_EXTERNAL_MEMORY_HANDLE_DESC *) =
        dlsym(lib, "cuImportExternalMemory");
    CUresult (*cuExternalMemoryGetMappedBuffer)(
        CUdeviceptr *, CUexternalMemory, const CUDA_EXTERNAL_MEMORY_BUFFER_DESC *) =
        dlsym(lib, "cuExternalMemoryGetMappedBuffer");
    CUresult (*cuExternalMemoryGetMappedMipmappedArray)(
        CUmipmappedArray *, CUexternalMemory, const CUDA_EXTERNAL_MEMORY_MIPMAPPED_ARRAY_DESC *) =
        dlsym(lib, "cuExternalMemoryGetMappedMipmappedArray");
    CUresult (*cuDestroyExternalMemory)(CUexternalMemory) = dlsym(lib, "cuDestroyExternalMemory");
    CUresult (*cuMipmappedArrayGetLevel)(CUarray *, CUmipmappedArray, unsigned int) =
        dlsym(lib, "cuMipmappedArrayGetLevel");
    CUresult (*cuMipmappedArrayDestroy)(CUmipmappedArray) = dlsym(lib, "cuMipmappedArrayDestroy");
    CUresult (*cuImportExternalSemaphore)(
        CUexternalSemaphore *, const CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC *) =
        dlsym(lib, "cuImportExternalSemaphore");
    CUresult (*cuSignalExternalSemaphoresAsync)(
        const CUexternalSemaphore *, const CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS *, unsigned int, CUstream) =
        dlsym(lib, "cuSignalExternalSemaphoresAsync");
    CUresult (*cuWaitExternalSemaphoresAsync)(
        const CUexternalSemaphore *, const CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS *, unsigned int, CUstream) =
        dlsym(lib, "cuWaitExternalSemaphoresAsync");
    CUresult (*cuDestroyExternalSemaphore)(CUexternalSemaphore) = dlsym(lib, "cuDestroyExternalSemaphore");
    CUresult (*cuLaunchHostFunc)(CUstream, void (*)(void *), void *) = dlsym(lib, "cuLaunchHostFunc");

    CHECK_CU(cuInit(0));
    CUdevice cdev = 0;
    CHECK_CU(cuDeviceGet(&cdev, 0));
    int posix_fd = -1;
    int tl_sem = -1;
    CHECK_CU(cuDeviceGetAttribute(&posix_fd, 103, cdev));
    CHECK_CU(cuDeviceGetAttribute(&tl_sem, 114, cdev));
    printf("ZLUDA_ATTRS posix_fd=%d timeline_semaphore=%d\n", posix_fd, tl_sem);
    if (posix_fd != 1 || tl_sem != 1) {
        return 1;
    }

    CUcontext ctx = NULL;
    CHECK_CU(cuCtxCreate_v2(&ctx, 0, cdev));
    CUstream stream = NULL;
    CHECK_CU(cuStreamCreate(&stream, 0));

    int host_cb_val = 0;
    CHECK_CU(cuLaunchHostFunc(stream, host_cb, &host_cb_val));
    CHECK_CU(cuStreamSynchronize(stream));
    if (host_cb_val != 12345) {
        fprintf(stderr, "cuLaunchHostFunc mismatch: %d\n", host_cb_val);
        return 1;
    }

    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .apiVersion = VK_API_VERSION_1_2,
    };
    const char *inst_exts[] = {
        VK_KHR_EXTERNAL_MEMORY_CAPABILITIES_EXTENSION_NAME,
        VK_KHR_EXTERNAL_SEMAPHORE_CAPABILITIES_EXTENSION_NAME,
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
        .enabledExtensionCount = 2,
        .ppEnabledExtensionNames = inst_exts,
    };
    VkInstance inst = VK_NULL_HANDLE;
    CHECK_VK(vkCreateInstance(&ici, NULL, &inst));

    uint32_t gpu_count = 0;
    CHECK_VK(vkEnumeratePhysicalDevices(inst, &gpu_count, NULL));
    if (gpu_count == 0) {
        fprintf(stderr, "No Vulkan physical devices\n");
        return 1;
    }
    VkPhysicalDevice gpus[16];
    if (gpu_count > 16) gpu_count = 16;
    CHECK_VK(vkEnumeratePhysicalDevices(inst, &gpu_count, gpus));
    VkPhysicalDevice phys = gpus[0];
    for (uint32_t i = 0; i < gpu_count; ++i) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(gpus[i], &p);
        if (p.vendorID == 0x1002 && p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
            phys = gpus[i];
            break;
        }
    }

    float qprio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = 0,
        .queueCount = 1,
        .pQueuePriorities = &qprio,
    };
    const char *dev_exts[] = {
        VK_KHR_EXTERNAL_MEMORY_EXTENSION_NAME,
        VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,
        VK_KHR_EXTERNAL_SEMAPHORE_EXTENSION_NAME,
        VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME,
        VK_KHR_TIMELINE_SEMAPHORE_EXTENSION_NAME,
    };
    VkPhysicalDeviceTimelineSemaphoreFeatures ts_feat = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES,
        .timelineSemaphore = VK_TRUE,
    };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = &ts_feat,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
        .enabledExtensionCount = 5,
        .ppEnabledExtensionNames = dev_exts,
    };
    VkDevice dev = VK_NULL_HANDLE;
    CHECK_VK(vkCreateDevice(phys, &dci, NULL, &dev));
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, 0, 0, &queue);

    PFN_vkGetMemoryFdKHR pfnGetMemFd = (PFN_vkGetMemoryFdKHR)vkGetDeviceProcAddr(dev, "vkGetMemoryFdKHR");
    PFN_vkGetSemaphoreFdKHR pfnGetSemFd = (PFN_vkGetSemaphoreFdKHR)vkGetDeviceProcAddr(dev, "vkGetSemaphoreFdKHR");

    // 1. Bidirectional zero-copy VkBuffer <-> CUdeviceptr
    VkExternalMemoryBufferCreateInfo embci = {
        .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
        .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
    };
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .pNext = &embci,
        .size = 4096,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                 VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VkBuffer buf = VK_NULL_HANDLE;
    CHECK_VK(vkCreateBuffer(dev, &bci, NULL, &buf));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(dev, buf, &req);
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    uint32_t mem_type = UINT32_MAX;
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((req.memoryTypeBits & (1u << i)) &&
            (mp.memoryTypes[i].propertyFlags &
             (VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
              VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) ==
                (VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                 VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
            mem_type = i;
            break;
        }
    }
    VkExportMemoryAllocateInfo emai = {
        .sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO,
        .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
    };
    VkMemoryDedicatedAllocateInfo mdai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
        .pNext = &emai,
        .buffer = buf,
    };
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext = &mdai,
        .allocationSize = req.size,
        .memoryTypeIndex = mem_type,
    };
    VkDeviceMemory mem = VK_NULL_HANDLE;
    CHECK_VK(vkAllocateMemory(dev, &mai, NULL, &mem));
    CHECK_VK(vkBindBufferMemory(dev, buf, mem, 0));

    uint32_t *mapped = NULL;
    CHECK_VK(vkMapMemory(dev, mem, 0, 4096, 0, (void **)&mapped));
    for (uint32_t i = 0; i < 16; ++i) mapped[i] = 0xAA000000u + i;
    vkUnmapMemory(dev, mem);

    VkMemoryGetFdInfoKHR gfdi = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR,
        .memory = mem,
        .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
    };
    int fd = -1;
    CHECK_VK(pfnGetMemFd(dev, &gfdi, &fd));

    CUDA_EXTERNAL_MEMORY_HANDLE_DESC hdesc = {0};
    hdesc.type = 1; // CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD
    hdesc.handle.fd = fd;
    hdesc.size = req.size;
    hdesc.flags = 1; // CUDA_EXTERNAL_MEMORY_DEDICATED
    CUexternalMemory ext_mem = NULL;
    CHECK_CU(cuImportExternalMemory(&ext_mem, &hdesc));
    CUDA_EXTERNAL_MEMORY_BUFFER_DESC bdesc = { .offset = 0, .size = 4096, .flags = 0 };
    CUdeviceptr dptr = 0;
    CHECK_CU(cuExternalMemoryGetMappedBuffer(&dptr, ext_mem, &bdesc));

    unsigned int mem_type_cu = 0;
    CHECK_CU(cuPointerGetAttribute(&mem_type_cu, 2, dptr));
    CUcontext ptr_ctx = NULL;
    CHECK_CU(cuPointerGetAttribute(&ptr_ctx, 1, dptr));
    if (mem_type_cu != 2 || ptr_ctx != ctx) {
        fprintf(stderr, "cuPointerGetAttribute mismatch: type=%u ctx=%p\n", mem_type_cu, ptr_ctx);
        return 1;
    }

    uint32_t out[16] = {0};
    CHECK_CU(cuMemcpyDtoH_v2(out, dptr, sizeof(out)));
    for (uint32_t i = 0; i < 16; ++i) {
        if (out[i] != 0xAA000000u + i) {
            fprintf(stderr, "VK->CUDA buffer mismatch at %u\n", i);
            return 1;
        }
    }
    for (uint32_t i = 0; i < 16; ++i) out[i] = 0x55000000u + i;
    CHECK_CU(cuMemcpyHtoD_v2(dptr, out, sizeof(out)));
    CHECK_VK(vkMapMemory(dev, mem, 0, 4096, 0, (void **)&mapped));
    for (uint32_t i = 0; i < 16; ++i) {
        if (mapped[i] != 0x55000000u + i) {
            fprintf(stderr, "CUDA->VK buffer mismatch at %u\n", i);
            return 1;
        }
    }
    vkUnmapMemory(dev, mem);
    CHECK_CU(cuMemFree_v2(dptr));
    CHECK_CU(cuDestroyExternalMemory(ext_mem));

    // 2. VkImage -> CUmipmappedArray -> Level 0
    VkExternalMemoryImageCreateInfo emici = {
        .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
        .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
    };
    VkImageCreateInfo imci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .pNext = &emici,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = VK_FORMAT_R8G8B8A8_UNORM,
        .extent = {64, 64, 1},
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    VkImage img = VK_NULL_HANDLE;
    CHECK_VK(vkCreateImage(dev, &imci, NULL, &img));
    VkMemoryRequirements ireq;
    vkGetImageMemoryRequirements(dev, img, &ireq);
    uint32_t imem_type = UINT32_MAX;
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((ireq.memoryTypeBits & (1u << i)) &&
            (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
            imem_type = i;
            break;
        }
    }
    VkMemoryDedicatedAllocateInfo imdai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
        .pNext = &emai,
        .image = img,
    };
    VkMemoryAllocateInfo imai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext = &imdai,
        .allocationSize = ireq.size,
        .memoryTypeIndex = imem_type,
    };
    VkDeviceMemory imem = VK_NULL_HANDLE;
    CHECK_VK(vkAllocateMemory(dev, &imai, NULL, &imem));
    CHECK_VK(vkBindImageMemory(dev, img, imem, 0));
    gfdi.memory = imem;
    int ifd = -1;
    CHECK_VK(pfnGetMemFd(dev, &gfdi, &ifd));

    CUDA_EXTERNAL_MEMORY_HANDLE_DESC ihdesc = {0};
    ihdesc.type = 1;
    ihdesc.handle.fd = ifd;
    ihdesc.size = ireq.size;
    ihdesc.flags = 1;
    CUexternalMemory iext = NULL;
    CHECK_CU(cuImportExternalMemory(&iext, &ihdesc));
    CUDA_EXTERNAL_MEMORY_MIPMAPPED_ARRAY_DESC mdesc = {0};
    mdesc.offset = 0;
    mdesc.arrayDesc.Width = 64;
    mdesc.arrayDesc.Height = 64;
    mdesc.arrayDesc.Depth = 0;
    mdesc.arrayDesc.Format = 1; // CU_AD_FORMAT_UNSIGNED_INT8
    mdesc.arrayDesc.NumChannels = 4;
    mdesc.numLevels = 1;
    CUmipmappedArray mip = NULL;
    CHECK_CU(cuExternalMemoryGetMappedMipmappedArray(&mip, iext, &mdesc));
    CUarray lvl0 = NULL;
    CHECK_CU(cuMipmappedArrayGetLevel(&lvl0, mip, 0));
    CHECK_CU(cuMipmappedArrayDestroy(mip));
    CHECK_CU(cuDestroyExternalMemory(iext));

    // 3. Timeline semaphore VK <-> ZLUDA
    VkExportSemaphoreCreateInfo esci = {
        .sType = VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO,
        .handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT,
    };
    VkSemaphoreTypeCreateInfo stci = {
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
        .pNext = &esci,
        .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
        .initialValue = 0,
    };
    VkSemaphoreCreateInfo tsci = {
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
        .pNext = &stci,
    };
    VkSemaphore sem_tl = VK_NULL_HANDLE;
    CHECK_VK(vkCreateSemaphore(dev, &tsci, NULL, &sem_tl));
    VkSemaphoreGetFdInfoKHR sgfi = {
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR,
        .semaphore = sem_tl,
        .handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT,
    };
    int tl_fd = -1;
    CHECK_VK(pfnGetSemFd(dev, &sgfi, &tl_fd));

    CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC shdesc = {0};
    shdesc.type = 9; // CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_TIMELINE_SEMAPHORE_FD
    shdesc.handle.fd = tl_fd;
    CUexternalSemaphore csem_tl = NULL;
    CHECK_CU(cuImportExternalSemaphore(&csem_tl, &shdesc));

    CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS sp = {0};
    sp.params.fence.value = 77;
    CHECK_CU(cuSignalExternalSemaphoresAsync(&csem_tl, &sp, 1, stream));
    CHECK_CU(cuStreamSynchronize(stream));
    uint64_t vk_val = 0;
    CHECK_VK(vkGetSemaphoreCounterValue(dev, sem_tl, &vk_val));
    if (vk_val != 77) {
        fprintf(stderr, "Timeline counter mismatch: %llu != 77\n", (unsigned long long)vk_val);
        return 1;
    }

    CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS wp = {0};
    wp.params.fence.value = 123;
    CHECK_CU(cuWaitExternalSemaphoresAsync(&csem_tl, &wp, 1, stream));
    uint64_t sig_val = 123;
    VkTimelineSemaphoreSubmitInfo tssi = {
        .sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
        .signalSemaphoreValueCount = 1,
        .pSignalSemaphoreValues = &sig_val,
    };
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .pNext = &tssi,
        .signalSemaphoreCount = 1,
        .pSignalSemaphores = &sem_tl,
    };
    CHECK_VK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
    CHECK_CU(cuStreamSynchronize(stream));
    CHECK_CU(cuDestroyExternalSemaphore(csem_tl));

    // 4. Binary semaphore VK <-> ZLUDA (NULL paramsArray)
    VkSemaphoreCreateInfo bsci = {
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
        .pNext = &esci,
    };
    VkSemaphore sem_bin = VK_NULL_HANDLE;
    CHECK_VK(vkCreateSemaphore(dev, &bsci, NULL, &sem_bin));
    sgfi.semaphore = sem_bin;
    int bin_fd = -1;
    CHECK_VK(pfnGetSemFd(dev, &sgfi, &bin_fd));

    CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC bshdesc = {0};
    bshdesc.type = 1; // CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD
    bshdesc.handle.fd = bin_fd;
    CUexternalSemaphore csem_bin = NULL;
    CHECK_CU(cuImportExternalSemaphore(&csem_bin, &bshdesc));

    VkSubmitInfo bsi_sig = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .signalSemaphoreCount = 1,
        .pSignalSemaphores = &sem_bin,
    };
    CHECK_VK(vkQueueSubmit(queue, 1, &bsi_sig, VK_NULL_HANDLE));
    CHECK_CU(cuWaitExternalSemaphoresAsync(&csem_bin, NULL, 1, stream));
    CHECK_CU(cuStreamSynchronize(stream));
    CHECK_CU(cuSignalExternalSemaphoresAsync(&csem_bin, NULL, 1, stream));
    CHECK_CU(cuStreamSynchronize(stream));
    VkPipelineStageFlags stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    VkSubmitInfo bsi_wait = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .waitSemaphoreCount = 1,
        .pWaitSemaphores = &sem_bin,
        .pWaitDstStageMask = &stage,
    };
    CHECK_VK(vkQueueSubmit(queue, 1, &bsi_wait, VK_NULL_HANDLE));
    CHECK_VK(vkQueueWaitIdle(queue));
    CHECK_CU(cuDestroyExternalSemaphore(csem_bin));

    CHECK_CU(cuStreamDestroy_v2(stream));
    CHECK_CU(cuCtxDestroy_v2(ctx));
    vkDestroySemaphore(dev, sem_bin, NULL);
    vkDestroySemaphore(dev, sem_tl, NULL);
    vkDestroyImage(dev, img, NULL);
    vkFreeMemory(dev, imem, NULL);
    vkDestroyBuffer(dev, buf, NULL);
    vkFreeMemory(dev, mem, NULL);
    vkDestroyDevice(dev, NULL);
    vkDestroyInstance(inst, NULL);
    printf("ZLUDA_VULKAN_EXTERNAL_INTEROP=PASS\n");
    return 0;
}
