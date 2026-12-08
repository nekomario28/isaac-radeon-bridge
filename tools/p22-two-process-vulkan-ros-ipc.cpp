// Copyright 2026 isaac-radeon-bridge contributors
// SPDX-License-Identifier: Apache-2.0
//
// Two-process (separate OS PIDs, separate VkDevices) AMD Radeon Vulkan zero-copy
// IPC oracle exercising the exact ROS 2 `vulkan_buffer` AF_UNIX SCM_RIGHTS +
// SO_PEERCRED rendezvous transport, DMA-BUF / opaque-FD memory export/import,
// cross-process timeline semaphore handoff, endpoint-compatibility CPU fallback
// gating, and P21 loan retirement.

#include <vulkan/vulkan.h>

#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "vulkan_buffer/rendezvous.hpp"

namespace
{

using isaac_radeon::vulkan_buffer::DescriptorData;
using isaac_radeon::vulkan_buffer::ExportedFds;
using isaac_radeon::vulkan_buffer::RendezvousServer;
using isaac_radeon::vulkan_buffer::close_fds;
using isaac_radeon::vulkan_buffer::endpoint_metadata_compatible;
using isaac_radeon::vulkan_buffer::format_backend_metadata;
using isaac_radeon::vulkan_buffer::local_machine_host_id;
using isaac_radeon::vulkan_buffer::resolve_loan_fds;

constexpr std::uint32_t kPointCount = 4096;
constexpr std::uint32_t kPointStride = 16;  // float4 (x, y, z, intensity)
constexpr std::size_t kPointBytes = static_cast<std::size_t>(kPointCount) * kPointStride;
constexpr std::size_t kMetaBytes = 4096;

struct PointXYZI
{
  float x;
  float y;
  float z;
  float intensity;
};

struct MetaHeader
{
  std::uint32_t magic;
  std::uint32_t point_count;
  std::uint64_t generation;
  std::uint64_t checksum;
};

constexpr std::uint32_t kMetaMagic = 0x5241444Eu;  // "RADN"

PointXYZI expected_point(std::uint32_t idx)
{
  const float fi = static_cast<float>(idx);
  return PointXYZI{
    0.01f * fi - 20.0f,
    std::sin(fi * 0.013f) * 4.5f,
    std::cos(fi * 0.007f) * 1.25f + 1.5f,
    static_cast<float>((idx * 37u) % 256u) / 255.0f,
  };
}

std::uint64_t compute_checksum(const PointXYZI * pts, std::uint32_t count)
{
  std::uint64_t acc = 1469598103934665603ULL;
  const auto * bytes = reinterpret_cast<const std::uint8_t *>(pts);
  const std::size_t total = static_cast<std::size_t>(count) * sizeof(PointXYZI);
  for (std::size_t i = 0; i < total; ++i) {
    acc ^= static_cast<std::uint64_t>(bytes[i]);
    acc *= 1099511628211ULL;
  }
  return acc;
}

void vk_check(VkResult r, const char * what)
{
  if (r != VK_SUCCESS) {
    std::ostringstream oss;
    oss << what << " failed with VkResult=" << static_cast<int>(r);
    throw std::runtime_error(oss.str());
  }
}

std::string uuid_to_hex(const std::uint8_t uuid[VK_UUID_SIZE])
{
  std::ostringstream oss;
  oss << std::hex << std::setfill('0');
  for (std::size_t i = 0; i < VK_UUID_SIZE; ++i) {
    oss << std::setw(2) << static_cast<unsigned int>(uuid[i]);
  }
  return oss.str();
}

struct VkContext
{
  VkInstance instance{VK_NULL_HANDLE};
  VkPhysicalDevice physical{VK_NULL_HANDLE};
  VkDevice device{VK_NULL_HANDLE};
  VkQueue queue{VK_NULL_HANDLE};
  std::uint32_t queue_family{0};
  std::string device_name;
  std::string device_uuid;
  bool has_dma_buf{false};

  PFN_vkGetMemoryFdKHR pfn_get_memory_fd{nullptr};
  PFN_vkGetSemaphoreFdKHR pfn_get_semaphore_fd{nullptr};
  PFN_vkImportSemaphoreFdKHR pfn_import_semaphore_fd{nullptr};

  ~VkContext()
  {
    if (device != VK_NULL_HANDLE) {
      vkDeviceWaitIdle(device);
      vkDestroyDevice(device, nullptr);
    }
    if (instance != VK_NULL_HANDLE) {
      vkDestroyInstance(instance, nullptr);
    }
  }
};

VkContext create_vk_context()
{
  VkContext ctx;

  VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
  app.pApplicationName = "isaac-radeon-p22-two-process-ipc";
  app.applicationVersion = VK_MAKE_VERSION(0, 4, 0);
  app.pEngineName = "isaac-radeon-bridge";
  app.engineVersion = VK_MAKE_VERSION(0, 4, 0);
  app.apiVersion = VK_API_VERSION_1_3;

  VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  ici.pApplicationInfo = &app;
  vk_check(vkCreateInstance(&ici, nullptr, &ctx.instance), "vkCreateInstance");

  std::uint32_t phys_count = 0;
  vk_check(vkEnumeratePhysicalDevices(ctx.instance, &phys_count, nullptr), "vkEnumeratePhysicalDevices(count)");
  if (phys_count == 0) {
    throw std::runtime_error("No Vulkan physical devices found");
  }
  std::vector<VkPhysicalDevice> phys(phys_count);
  vk_check(vkEnumeratePhysicalDevices(ctx.instance, &phys_count, phys.data()), "vkEnumeratePhysicalDevices");

  VkPhysicalDevice chosen = VK_NULL_HANDLE;
  int best_score = -1;
  for (auto p : phys) {
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(p, &props);
    int score = 0;
    if (props.vendorID == 0x1002u) score += 100;  // AMD
    if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) score += 50;
    if (score > best_score) {
      best_score = score;
      chosen = p;
    }
  }
  if (chosen == VK_NULL_HANDLE) {
    throw std::runtime_error("Failed to select a Vulkan physical device");
  }
  ctx.physical = chosen;

  VkPhysicalDeviceIDProperties id_props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
  VkPhysicalDeviceProperties2 props2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
  props2.pNext = &id_props;
  vkGetPhysicalDeviceProperties2(ctx.physical, &props2);
  ctx.device_name = props2.properties.deviceName;
  ctx.device_uuid = uuid_to_hex(id_props.deviceUUID);

  std::uint32_t qf_count = 0;
  vkGetPhysicalDeviceQueueFamilyProperties(ctx.physical, &qf_count, nullptr);
  std::vector<VkQueueFamilyProperties> qfs(qf_count);
  vkGetPhysicalDeviceQueueFamilyProperties(ctx.physical, &qf_count, qfs.data());
  bool found_qf = false;
  for (std::uint32_t i = 0; i < qf_count; ++i) {
    if ((qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0u) {
      ctx.queue_family = i;
      found_qf = true;
      break;
    }
  }
  if (!found_qf) {
    throw std::runtime_error("No compute-capable Vulkan queue family found");
  }

  std::uint32_t ext_count = 0;
  vk_check(vkEnumerateDeviceExtensionProperties(ctx.physical, nullptr, &ext_count, nullptr), "vkEnumerateDeviceExtensionProperties(count)");
  std::vector<VkExtensionProperties> exts(ext_count);
  vk_check(vkEnumerateDeviceExtensionProperties(ctx.physical, nullptr, &ext_count, exts.data()), "vkEnumerateDeviceExtensionProperties");

  auto has_ext = [&](const char * name) {
    for (const auto & e : exts) {
      if (std::strcmp(e.extensionName, name) == 0) {
        return true;
      }
    }
    return false;
  };

  std::vector<const char *> enabled_exts;
  for (const char * req : {
      VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,
      VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME,
    })
  {
    if (!has_ext(req)) {
      throw std::runtime_error(std::string("Missing required Vulkan device extension: ") + req);
    }
    enabled_exts.push_back(req);
  }
  if (has_ext(VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME)) {
    enabled_exts.push_back(VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME);
    ctx.has_dma_buf = true;
  }

  float prio = 1.0f;
  VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
  qci.queueFamilyIndex = ctx.queue_family;
  qci.queueCount = 1;
  qci.pQueuePriorities = &prio;

  VkPhysicalDeviceVulkan12Features vk12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
  vk12.timelineSemaphore = VK_TRUE;

  VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
  dci.pNext = &vk12;
  dci.queueCreateInfoCount = 1;
  dci.pQueueCreateInfos = &qci;
  dci.enabledExtensionCount = static_cast<std::uint32_t>(enabled_exts.size());
  dci.ppEnabledExtensionNames = enabled_exts.data();
  vk_check(vkCreateDevice(ctx.physical, &dci, nullptr, &ctx.device), "vkCreateDevice");

  vkGetDeviceQueue(ctx.device, ctx.queue_family, 0, &ctx.queue);

  ctx.pfn_get_memory_fd = reinterpret_cast<PFN_vkGetMemoryFdKHR>(
    vkGetDeviceProcAddr(ctx.device, "vkGetMemoryFdKHR"));
  ctx.pfn_get_semaphore_fd = reinterpret_cast<PFN_vkGetSemaphoreFdKHR>(
    vkGetDeviceProcAddr(ctx.device, "vkGetSemaphoreFdKHR"));
  ctx.pfn_import_semaphore_fd = reinterpret_cast<PFN_vkImportSemaphoreFdKHR>(
    vkGetDeviceProcAddr(ctx.device, "vkImportSemaphoreFdKHR"));

  if (!ctx.pfn_get_memory_fd || !ctx.pfn_get_semaphore_fd || !ctx.pfn_import_semaphore_fd) {
    throw std::runtime_error("Failed to load Vulkan external memory/semaphore FD entry points");
  }
  return ctx;
}

std::uint32_t find_memory_type(
  VkPhysicalDevice physical,
  std::uint32_t type_bits,
  VkMemoryPropertyFlags required)
{
  VkPhysicalDeviceMemoryProperties mem_props{};
  vkGetPhysicalDeviceMemoryProperties(physical, &mem_props);
  for (std::uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
    if ((type_bits & (1u << i)) != 0u &&
      (mem_props.memoryTypes[i].propertyFlags & required) == required)
    {
      return i;
    }
  }
  throw std::runtime_error("Failed to find matching Vulkan memory type");
}

struct ExportedBuffer
{
  VkBuffer buffer{VK_NULL_HANDLE};
  VkDeviceMemory memory{VK_NULL_HANDLE};
  VkDeviceSize alloc_size{0};
  int exported_fd{-1};

  void destroy(VkDevice device)
  {
    if (exported_fd >= 0) {
      ::close(exported_fd);
      exported_fd = -1;
    }
    if (buffer != VK_NULL_HANDLE) {
      vkDestroyBuffer(device, buffer, nullptr);
      buffer = VK_NULL_HANDLE;
    }
    if (memory != VK_NULL_HANDLE) {
      vkFreeMemory(device, memory, nullptr);
      memory = VK_NULL_HANDLE;
    }
  }
};

ExportedBuffer create_exportable_buffer(
  const VkContext & ctx,
  VkDeviceSize size,
  VkExternalMemoryHandleTypeFlagBits handle_type)
{
  ExportedBuffer out;

  VkExternalMemoryBufferCreateInfo ext_buf{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
  ext_buf.handleTypes = handle_type;

  VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bci.pNext = &ext_buf;
  bci.size = size;
  bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
    VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  vk_check(vkCreateBuffer(ctx.device, &bci, nullptr, &out.buffer), "vkCreateBuffer(export)");

  VkMemoryRequirements req{};
  vkGetBufferMemoryRequirements(ctx.device, out.buffer, &req);
  out.alloc_size = req.size;

  VkMemoryDedicatedAllocateInfo dedicated{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
  dedicated.buffer = out.buffer;

  VkExportMemoryAllocateInfo export_alloc{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO};
  export_alloc.pNext = &dedicated;
  export_alloc.handleTypes = handle_type;

  VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  mai.pNext = &export_alloc;
  mai.allocationSize = req.size;
  mai.memoryTypeIndex = find_memory_type(
    ctx.physical,
    req.memoryTypeBits,
    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
  vk_check(vkAllocateMemory(ctx.device, &mai, nullptr, &out.memory), "vkAllocateMemory(export)");
  vk_check(vkBindBufferMemory(ctx.device, out.buffer, out.memory, 0), "vkBindBufferMemory(export)");

  VkMemoryGetFdInfoKHR get_fd{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR};
  get_fd.memory = out.memory;
  get_fd.handleType = handle_type;
  vk_check(ctx.pfn_get_memory_fd(ctx.device, &get_fd, &out.exported_fd), "vkGetMemoryFdKHR");
  return out;
}

ExportedBuffer import_external_buffer(
  const VkContext & ctx,
  VkDeviceSize size,
  int fd,
  VkExternalMemoryHandleTypeFlagBits handle_type)
{
  ExportedBuffer out;

  VkExternalMemoryBufferCreateInfo ext_buf{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
  ext_buf.handleTypes = handle_type;

  VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bci.pNext = &ext_buf;
  bci.size = size;
  bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
    VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  vk_check(vkCreateBuffer(ctx.device, &bci, nullptr, &out.buffer), "vkCreateBuffer(import)");

  VkMemoryRequirements req{};
  vkGetBufferMemoryRequirements(ctx.device, out.buffer, &req);
  out.alloc_size = req.size;

  VkMemoryDedicatedAllocateInfo dedicated{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
  dedicated.buffer = out.buffer;

  // On Vulkan FD import, Vulkan takes ownership of the passed FD on success.
  int dup_fd = ::dup(fd);
  if (dup_fd < 0) {
    throw std::runtime_error("dup(import_fd) failed");
  }

  VkImportMemoryFdInfoKHR import_info{VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR};
  import_info.pNext = &dedicated;
  import_info.handleType = handle_type;
  import_info.fd = dup_fd;

  VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  mai.pNext = &import_info;
  mai.allocationSize = req.size;
  mai.memoryTypeIndex = find_memory_type(
    ctx.physical,
    req.memoryTypeBits,
    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);

  VkResult ar = vkAllocateMemory(ctx.device, &mai, nullptr, &out.memory);
  if (ar != VK_SUCCESS) {
    ::close(dup_fd);
    vk_check(ar, "vkAllocateMemory(import)");
  }
  vk_check(vkBindBufferMemory(ctx.device, out.buffer, out.memory, 0), "vkBindBufferMemory(import)");
  return out;
}

void signal_timeline_on_queue(VkQueue queue, VkSemaphore sem, std::uint64_t value)
{
  VkTimelineSemaphoreSubmitInfo ts{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
  ts.signalSemaphoreValueCount = 1;
  ts.pSignalSemaphoreValues = &value;

  VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  si.pNext = &ts;
  si.signalSemaphoreCount = 1;
  si.pSignalSemaphores = &sem;

  vk_check(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE), "vkQueueSubmit(timeline signal)");
}

void wait_timeline(VkDevice device, VkSemaphore sem, std::uint64_t value)
{
  VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
  wi.semaphoreCount = 1;
  wi.pSemaphores = &sem;
  wi.pValues = &value;
  constexpr std::uint64_t kTimeoutNs = 5ULL * 1000ULL * 1000ULL * 1000ULL;
  vk_check(vkWaitSemaphores(device, &wi, kTimeoutNs), "vkWaitSemaphores");
}

bool write_all(int fd, const void * data, std::size_t len)
{
  const auto * p = static_cast<const std::uint8_t *>(data);
  std::size_t off = 0;
  while (off < len) {
    ssize_t n = ::write(fd, p + off, len - off);
    if (n <= 0) {
      return false;
    }
    off += static_cast<std::size_t>(n);
  }
  return true;
}

bool read_all(int fd, void * data, std::size_t len)
{
  auto * p = static_cast<std::uint8_t *>(data);
  std::size_t off = 0;
  while (off < len) {
    ssize_t n = ::read(fd, p + off, len - off);
    if (n <= 0) {
      return false;
    }
    off += static_cast<std::size_t>(n);
  }
  return true;
}

std::string serialize_descriptor(const DescriptorData & d, bool use_dma_buf)
{
  std::ostringstream oss;
  oss << d.token << '\n'
      << d.bytes << '\n'
      << d.point_stride << '\n'
      << d.ray_count << '\n'
      << d.slot << '\n'
      << d.generation << '\n'
      << d.timeline_value << '\n'
      << d.socket_namespace << '\n'
      << d.physical_device_uuid << '\n'
      << (use_dma_buf ? 1 : 0) << '\n';
  return oss.str();
}

bool deserialize_descriptor(const std::string & s, DescriptorData & d, bool & use_dma_buf)
{
  std::istringstream iss(s);
  int dma_flag = 0;
  if (!std::getline(iss, d.token)) return false;
  if (!(iss >> d.bytes >> d.point_stride >> d.ray_count >> d.slot >> d.generation >> d.timeline_value)) {
    return false;
  }
  std::string dummy;
  std::getline(iss, dummy);  // consume trailing newline
  if (!std::getline(iss, d.socket_namespace)) return false;
  if (!std::getline(iss, d.physical_device_uuid)) return false;
  if (!(iss >> dma_flag)) return false;
  use_dma_buf = (dma_flag != 0);
  return true;
}

struct SubscriberResult
{
  std::int32_t subscriber_pid{0};
  std::uint32_t verified_points{0};
  std::uint32_t total_points{0};
  std::uint8_t uuid_matched{0};
  std::uint8_t meta_matched{0};
  std::uint8_t timeline_waited{0};
  std::uint8_t timeline_signaled{0};
  std::uint8_t ok{0};
};

int run_subscriber_child(int desc_read_fd, int res_write_fd)
{
  SubscriberResult res{};
  res.subscriber_pid = static_cast<std::int32_t>(::getpid());
  res.total_points = kPointCount;

  try {
    std::uint32_t msg_len = 0;
    if (!read_all(desc_read_fd, &msg_len, sizeof(msg_len)) || msg_len == 0 || msg_len > 65536) {
      throw std::runtime_error("Failed to read descriptor length from pipe");
    }
    std::string payload(msg_len, '\0');
    if (!read_all(desc_read_fd, payload.data(), msg_len)) {
      throw std::runtime_error("Failed to read descriptor payload from pipe");
    }

    DescriptorData desc{};
    bool use_dma_buf = false;
    if (!deserialize_descriptor(payload, desc, use_dma_buf)) {
      throw std::runtime_error("Failed to deserialize DescriptorData");
    }

    VkContext ctx = create_vk_context();
    res.uuid_matched = (ctx.device_uuid == desc.physical_device_uuid) ? 1u : 0u;
    if (!res.uuid_matched) {
      throw std::runtime_error("Subscriber device UUID did not match descriptor");
    }

    ExportedFds fds{};
    std::string err;
    if (!resolve_loan_fds(desc.socket_namespace, desc.token, fds, &err)) {
      throw std::runtime_error("resolve_loan_fds failed: " + err);
    }

    const VkExternalMemoryHandleTypeFlagBits mem_handle_type =
      use_dma_buf ? VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT
                  : VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;

    ExportedBuffer point_buf = import_external_buffer(ctx, desc.bytes, fds.point_fd, mem_handle_type);
    ExportedBuffer meta_buf = import_external_buffer(ctx, kMetaBytes, fds.meta_fd, mem_handle_type);

    VkSemaphoreTypeCreateInfo sem_type{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
    sem_type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    sem_type.initialValue = 0;
    VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    sci.pNext = &sem_type;
    VkSemaphore sem = VK_NULL_HANDLE;
    vk_check(vkCreateSemaphore(ctx.device, &sci, nullptr, &sem), "vkCreateSemaphore(import timeline)");

    int sem_fd_dup = ::dup(fds.semaphore_fd);
    if (sem_fd_dup < 0) {
      throw std::runtime_error("dup(semaphore_fd) failed");
    }
    VkImportSemaphoreFdInfoKHR imp_sem{VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR};
    imp_sem.semaphore = sem;
    imp_sem.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
    imp_sem.fd = sem_fd_dup;
    VkResult isr = ctx.pfn_import_semaphore_fd(ctx.device, &imp_sem);
    if (isr != VK_SUCCESS) {
      ::close(sem_fd_dup);
      vk_check(isr, "vkImportSemaphoreFdKHR");
    }

    // Close our original received FDs now that Vulkan holds imported references.
    close_fds(fds);

    // Wait for publisher's GPU timeline signal value (1).
    wait_timeline(ctx.device, sem, desc.timeline_value);
    res.timeline_waited = 1u;

    void * meta_ptr = nullptr;
    vk_check(vkMapMemory(ctx.device, meta_buf.memory, 0, kMetaBytes, 0, &meta_ptr), "vkMapMemory(meta)");
    MetaHeader hdr{};
    std::memcpy(&hdr, meta_ptr, sizeof(hdr));
    vkUnmapMemory(ctx.device, meta_buf.memory);

    void * pts_ptr = nullptr;
    vk_check(vkMapMemory(ctx.device, point_buf.memory, 0, desc.bytes, 0, &pts_ptr), "vkMapMemory(points)");
    const auto * pts = static_cast<const PointXYZI *>(pts_ptr);
    std::uint32_t matched = 0;
    for (std::uint32_t i = 0; i < kPointCount; ++i) {
      const PointXYZI exp = expected_point(i);
      if (std::memcmp(&pts[i], &exp, sizeof(PointXYZI)) == 0) {
        ++matched;
      }
    }
    const std::uint64_t got_checksum = compute_checksum(pts, kPointCount);
    vkUnmapMemory(ctx.device, point_buf.memory);

    res.verified_points = matched;
    res.meta_matched =
      (hdr.magic == kMetaMagic && hdr.point_count == kPointCount &&
      hdr.generation == desc.generation && hdr.checksum == got_checksum) ? 1u : 0u;

    // Signal timeline value 2 so publisher knows subscriber finished reading.
    signal_timeline_on_queue(ctx.queue, sem, desc.timeline_value + 1u);
    vk_check(vkQueueWaitIdle(ctx.queue), "vkQueueWaitIdle(subscriber)");
    res.timeline_signaled = 1u;

    vkDestroySemaphore(ctx.device, sem, nullptr);
    meta_buf.destroy(ctx.device);
    point_buf.destroy(ctx.device);

    res.ok = (res.verified_points == kPointCount && res.meta_matched == 1u &&
      res.uuid_matched == 1u && res.timeline_waited == 1u && res.timeline_signaled == 1u) ? 1u : 0u;
  } catch (const std::exception & ex) {
    std::cerr << "[subscriber pid=" << res.subscriber_pid << "] ERROR: " << ex.what() << "\n";
    res.ok = 0u;
  }

  (void)write_all(res_write_fd, &res, sizeof(res));
  return res.ok ? 0 : 1;
}

}  // namespace

int main()
{
  int desc_pipe[2]{-1, -1};
  int res_pipe[2]{-1, -1};
  if (::pipe(desc_pipe) != 0 || ::pipe(res_pipe) != 0) {
    std::perror("pipe");
    return 1;
  }

  pid_t child = ::fork();
  if (child < 0) {
    std::perror("fork");
    return 1;
  }

  if (child == 0) {
    ::close(desc_pipe[1]);
    ::close(res_pipe[0]);
    int rc = run_subscriber_child(desc_pipe[0], res_pipe[1]);
    ::close(desc_pipe[0]);
    ::close(res_pipe[1]);
    std::_Exit(rc);
  }

  // Publisher parent process.
  ::close(desc_pipe[0]);
  ::close(res_pipe[1]);

  const pid_t pub_pid = ::getpid();
  try {
    VkContext ctx = create_vk_context();
    const std::string host_id = local_machine_host_id();
    const std::string memory_kind = ctx.has_dma_buf ? "dma-buf" : "opaque-fd";
    const VkExternalMemoryHandleTypeFlagBits mem_handle_type =
      ctx.has_dma_buf ? VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT
                      : VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;

    // 1) Verify endpoint metadata negotiation & remote-host CPU fallback gating.
    const std::string local_meta = format_backend_metadata(ctx.device_uuid, host_id, memory_kind);
    const std::string remote_meta = format_backend_metadata(ctx.device_uuid, "remote-jetson-orin-nx", memory_kind);
    const std::string wrong_gpu_meta = format_backend_metadata("00000000000000000000000000000000", host_id, memory_kind);

    const bool local_compat = endpoint_metadata_compatible(ctx.device_uuid, host_id, local_meta);
    const bool remote_rejected = !endpoint_metadata_compatible(ctx.device_uuid, host_id, remote_meta);
    const bool wrong_gpu_rejected = !endpoint_metadata_compatible(ctx.device_uuid, host_id, wrong_gpu_meta);

    // 2) Allocate exportable VRAM pointcloud + meta buffers and timeline semaphore.
    ExportedBuffer point_buf = create_exportable_buffer(ctx, kPointBytes, mem_handle_type);
    ExportedBuffer meta_buf = create_exportable_buffer(ctx, kMetaBytes, mem_handle_type);

    VkSemaphoreTypeCreateInfo sem_type{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
    sem_type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    sem_type.initialValue = 0;

    VkExportSemaphoreCreateInfo exp_sem{VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO};
    exp_sem.pNext = &sem_type;
    exp_sem.handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;

    VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    sci.pNext = &exp_sem;
    VkSemaphore sem = VK_NULL_HANDLE;
    vk_check(vkCreateSemaphore(ctx.device, &sci, nullptr, &sem), "vkCreateSemaphore(export timeline)");

    VkSemaphoreGetFdInfoKHR sem_get_fd{VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR};
    sem_get_fd.semaphore = sem;
    sem_get_fd.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
    int sem_fd = -1;
    vk_check(ctx.pfn_get_semaphore_fd(ctx.device, &sem_get_fd, &sem_fd), "vkGetSemaphoreFdKHR");

    // 3) Populate VRAM point cloud + metadata checksum.
    std::uint64_t checksum = 0;
    {
      void * mapped = nullptr;
      vk_check(vkMapMemory(ctx.device, point_buf.memory, 0, kPointBytes, 0, &mapped), "vkMapMemory(pub points)");
      auto * pts = static_cast<PointXYZI *>(mapped);
      for (std::uint32_t i = 0; i < kPointCount; ++i) {
        pts[i] = expected_point(i);
      }
      checksum = compute_checksum(pts, kPointCount);
      vkUnmapMemory(ctx.device, point_buf.memory);
    }
    {
      void * mapped = nullptr;
      vk_check(vkMapMemory(ctx.device, meta_buf.memory, 0, kMetaBytes, 0, &mapped), "vkMapMemory(pub meta)");
      MetaHeader hdr{};
      hdr.magic = kMetaMagic;
      hdr.point_count = kPointCount;
      hdr.generation = 42ULL;
      hdr.checksum = checksum;
      std::memcpy(mapped, &hdr, sizeof(hdr));
      vkUnmapMemory(ctx.device, meta_buf.memory);
    }

    // 4) Start AF_UNIX SCM_RIGHTS rendezvous server and register the loan.
    const std::string sock = "@isaac_radeon_p22_ipc_" + std::to_string(static_cast<unsigned long>(pub_pid));
    RendezvousServer server(sock);
    if (!server.start()) {
      throw std::runtime_error("RendezvousServer::start() failed");
    }

    ExportedFds pub_fds{point_buf.exported_fd, meta_buf.exported_fd, sem_fd};
    auto desc_opt = server.register_loan(
      pub_fds, kPointBytes, kPointStride, kPointCount, 0u, 42ULL, 1ULL, ctx.device_uuid);
    if (!desc_opt.has_value()) {
      throw std::runtime_error("RendezvousServer::register_loan() failed");
    }
    const DescriptorData desc = *desc_opt;

    // 5) Signal timeline value 1 on publisher GPU queue.
    signal_timeline_on_queue(ctx.queue, sem, 1ULL);

    // 6) Send ONLY serialized descriptor (0 FDs, 0 payload bytes) to subscriber PID.
    const std::string wire = serialize_descriptor(desc, ctx.has_dma_buf);
    const auto wire_len = static_cast<std::uint32_t>(wire.size());
    if (!write_all(desc_pipe[1], &wire_len, sizeof(wire_len)) ||
      !write_all(desc_pipe[1], wire.data(), wire.size()))
    {
      throw std::runtime_error("Failed to send serialized descriptor to subscriber");
    }
    ::close(desc_pipe[1]);
    desc_pipe[1] = -1;

    // 7) Wait for subscriber process to signal timeline value 2 after zero-copy read.
    wait_timeline(ctx.device, sem, 2ULL);
    const bool publisher_waited_timeline_2 = true;

    // 8) P21 deferred retirement: retire token and verify stale lookup is rejected.
    const bool retired_ok = server.retire_loan(desc.token);
    ExportedFds stale_fds{};
    const bool stale_rejected = !resolve_loan_fds(desc.socket_namespace, desc.token, stale_fds);
    close_fds(stale_fds);

    SubscriberResult sub{};
    const bool got_sub = read_all(res_pipe[0], &sub, sizeof(sub));
    ::close(res_pipe[0]);
    res_pipe[0] = -1;

    int child_status = 0;
    ::waitpid(child, &child_status, 0);

    const std::uint64_t served_count = server.served_count();
    server.stop();

    ::close(sem_fd);
    vkDestroySemaphore(ctx.device, sem, nullptr);
    meta_buf.destroy(ctx.device);
    point_buf.destroy(ctx.device);

    const bool all_pass =
      got_sub &&
      WIFEXITED(child_status) && WEXITSTATUS(child_status) == 0 &&
      (sub.ok == 1u) &&
      (pub_pid != sub.subscriber_pid) &&
      local_compat && remote_rejected && wrong_gpu_rejected &&
      publisher_waited_timeline_2 && retired_ok && stale_rejected &&
      (served_count == 1u);

    std::cout
      << "P22_TWO_PROCESS_VULKAN_ROS_IPC={"
      << "\"device_name\":\"" << ctx.device_name << "\","
      << "\"device_uuid\":\"" << ctx.device_uuid << "\","
      << "\"memory_handle_kind\":\"" << memory_kind << "\","
      << "\"publisher_pid\":" << static_cast<long>(pub_pid) << ","
      << "\"subscriber_pid\":" << sub.subscriber_pid << ","
      << "\"distinct_os_processes\":" << (pub_pid != sub.subscriber_pid ? "true" : "false") << ","
      << "\"descriptor_wire_bytes\":" << wire_len << ","
      << "\"payload_bytes_copied_over_wire\":0,"
      << "\"vram_payload_bytes\":" << kPointBytes << ","
      << "\"verified_points\":" << sub.verified_points << ","
      << "\"total_points\":" << sub.total_points << ","
      << "\"meta_matched\":" << (sub.meta_matched ? "true" : "false") << ","
      << "\"uuid_matched\":" << (sub.uuid_matched ? "true" : "false") << ","
      << "\"timeline_roundtrip_1_to_2\":" << ((sub.timeline_waited && sub.timeline_signaled && publisher_waited_timeline_2) ? "true" : "false") << ","
      << "\"scm_rights_served_count\":" << served_count << ","
      << "\"local_endpoint_matched\":" << (local_compat ? "true" : "false") << ","
      << "\"remote_host_fallback_to_cpu\":" << (remote_rejected ? "true" : "false") << ","
      << "\"mismatched_gpu_fallback_to_cpu\":" << (wrong_gpu_rejected ? "true" : "false") << ","
      << "\"p21_loan_retired\":" << (retired_ok ? "true" : "false") << ","
      << "\"stale_token_rejected_after_retire\":" << (stale_rejected ? "true" : "false") << ","
      << "\"all_pass\":" << (all_pass ? "true" : "false")
      << "}\n";

    return all_pass ? 0 : 1;
  } catch (const std::exception & ex) {
    std::cerr << "[publisher pid=" << static_cast<long>(pub_pid) << "] ERROR: " << ex.what() << "\n";
    if (desc_pipe[1] >= 0) ::close(desc_pipe[1]);
    if (res_pipe[0] >= 0) ::close(res_pipe[0]);
    int child_status = 0;
    ::waitpid(child, &child_status, 0);
    return 1;
  }
}
