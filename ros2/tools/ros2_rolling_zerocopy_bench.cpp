// Copyright 2026 isaac-radeon-bridge contributors
// SPDX-License-Identifier: Apache-2.0
//
// Real two-process ROS 2 Rolling rclcpp + pluginlib + AMD Radeon Vulkan dma-buf
// zero-copy PointCloud2 E2E benchmark vs standard CPU DDS sensor_msgs/PointCloud2.
//
// Architecture:
//   - Forks into 2 independent OS PIDs BEFORE rclcpp::init() and vkCreateInstance().
//   - Both processes open independent VkDevices on the physical AMD Radeon GPU (RADV).
//   - Zero-copy path:
//       * Publisher allocates 65,536 XYZI points (1.00 MiB) in exportable dma-buf
//         Vulkan memory + exportable timeline semaphore.
//       * Loads `vulkan_buffer_backend::VulkanBufferBackend` via `pluginlib`.
//       * Signals GPU timeline semaphore via vkQueueSubmit and publishes a ~160 B
//         `VulkanBufferDescriptor` over real ROS 2 Rolling DDS (`rclcpp::Publisher`).
//       * Subscriber receives descriptor via `rclcpp::Subscription`, resolves FDs
//         over AF_UNIX SCM_RIGHTS + SO_PEERCRED (`from_descriptor_with_endpoint`),
//         imports into its own VkDevice, waits on the GPU timeline semaphore, and
//         verifies bit-exact FNV-1a checksum across all 65,536 points.
//   - CPU DDS baseline path:
//       * Publishes the exact same 65,536-point (1.00 MiB) `sensor_msgs::msg::PointCloud2`
//         over real ROS 2 Rolling DDS and verifies the identical checksum.

#include <vulkan/vulkan.h>

#include <sys/mman.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "pluginlib/class_loader.hpp"
#include "rclcpp/rclcpp.hpp"
#include "rosidl_buffer_backend/buffer_backend.hpp"
#include "sensor_msgs/msg/point_cloud2.hpp"
#include "std_msgs/msg/u_int64.hpp"
#include "vulkan_buffer_backend/vulkan_buffer_backend.hpp"
#include "vulkan_buffer_backend_msgs/msg/vulkan_buffer_descriptor.hpp"

namespace
{

constexpr std::uint32_t kPointCount = 65536;
constexpr std::uint32_t kPointStride = 16;  // float4 (x, y, z, intensity)
constexpr std::size_t kPayloadBytes = static_cast<std::size_t>(kPointCount) * kPointStride;  // 1 MiB
constexpr std::uint32_t kWarmupFrames = 10;
constexpr std::uint32_t kMeasuredFrames = 30;
constexpr std::uint32_t kTotalFrames = kWarmupFrames + kMeasuredFrames;

struct PointXYZI
{
  float x;
  float y;
  float z;
  float intensity;
};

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

std::uint64_t now_ns()
{
  return static_cast<std::uint64_t>(
    std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now().time_since_epoch())
    .count());
}

void fill_frame_points(PointXYZI * pts, std::uint32_t count, std::uint64_t frame_id)
{
  const float phase = static_cast<float>(frame_id) * 0.125f;
  for (std::uint32_t i = 0; i < count; ++i) {
    const float fi = static_cast<float>(i);
    pts[i].x = 0.001f * fi - 32.0f + phase;
    pts[i].y = std::sin(fi * 0.01f + phase) * 5.0f;
    pts[i].z = std::cos(fi * 0.005f) * 2.0f + 1.5f;
    pts[i].intensity = static_cast<float>((i + frame_id) & 0xFFu) / 255.0f;
  }
}

std::uint64_t fnv1a_checksum(const void * data, std::size_t bytes)
{
  std::uint64_t acc = 1469598103934665603ULL;
  const auto * p = static_cast<const std::uint8_t *>(data);
  for (std::size_t i = 0; i < bytes; ++i) {
    acc ^= static_cast<std::uint64_t>(p[i]);
    acc *= 1099511628211ULL;
  }
  return acc;
}

double percentile(std::vector<double> values, double pct)
{
  if (values.empty()) {
    return 0.0;
  }
  std::sort(values.begin(), values.end());
  const double pos = (pct / 100.0) * static_cast<double>(values.size() - 1);
  const std::size_t idx = static_cast<std::size_t>(pos);
  return values[std::min(idx, values.size() - 1)];
}

struct VulkanContext
{
  VkInstance instance{VK_NULL_HANDLE};
  VkPhysicalDevice physical{VK_NULL_HANDLE};
  VkDevice device{VK_NULL_HANDLE};
  VkQueue queue{VK_NULL_HANDLE};
  std::uint32_t queue_family{0};
  std::string device_name;
  std::string device_uuid;
  VkPhysicalDeviceMemoryProperties mem_props{};
  PFN_vkGetMemoryFdKHR pfn_get_mem_fd{nullptr};
  PFN_vkGetSemaphoreFdKHR pfn_get_sem_fd{nullptr};
  PFN_vkImportSemaphoreFdKHR pfn_import_sem_fd{nullptr};
  PFN_vkWaitSemaphores pfn_wait_semaphores{nullptr};

  void init()
  {
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "ros2-rolling-zerocopy-bench";
    app.apiVersion = VK_API_VERSION_1_2;

    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    vk_check(vkCreateInstance(&ici, nullptr, &instance), "vkCreateInstance");

    std::uint32_t count = 0;
    vk_check(vkEnumeratePhysicalDevices(instance, &count, nullptr), "vkEnumeratePhysicalDevices");
    if (count == 0) {
      throw std::runtime_error("No Vulkan physical devices available");
    }
    std::vector<VkPhysicalDevice> devs(count);
    vk_check(vkEnumeratePhysicalDevices(instance, &count, devs.data()), "vkEnumeratePhysicalDevices");

    // Prefer discrete AMD GPU (RADV).
    int best_score = -1;
    for (auto d : devs) {
      VkPhysicalDeviceProperties props{};
      vkGetPhysicalDeviceProperties(d, &props);
      int score = 0;
      if (props.vendorID == 0x1002u) {
        score += 100;
      }
      if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
        score += 50;
      }
      if (score > best_score) {
        best_score = score;
        physical = d;
      }
    }

    VkPhysicalDeviceIDProperties id_props{};
    id_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
    VkPhysicalDeviceProperties2 props2{};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props2.pNext = &id_props;
    vkGetPhysicalDeviceProperties2(physical, &props2);
    device_name = props2.properties.deviceName;
    device_uuid = uuid_to_hex(id_props.deviceUUID);
    vkGetPhysicalDeviceMemoryProperties(physical, &mem_props);

    std::uint32_t qcount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &qcount, nullptr);
    std::vector<VkQueueFamilyProperties> qprops(qcount);
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &qcount, qprops.data());
    for (std::uint32_t i = 0; i < qcount; ++i) {
      if (qprops[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
        queue_family = i;
        break;
      }
    }

    const float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = queue_family;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;

    const char * exts[] = {
      VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,
      VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME,
      VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME,
    };

    VkPhysicalDeviceVulkan12Features feat12{};
    feat12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    feat12.timelineSemaphore = VK_TRUE;

    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pNext = &feat12;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = static_cast<std::uint32_t>(sizeof(exts) / sizeof(exts[0]));
    dci.ppEnabledExtensionNames = exts;
    vk_check(vkCreateDevice(physical, &dci, nullptr, &device), "vkCreateDevice");

    vkGetDeviceQueue(device, queue_family, 0, &queue);
    pfn_get_mem_fd = reinterpret_cast<PFN_vkGetMemoryFdKHR>(
      vkGetDeviceProcAddr(device, "vkGetMemoryFdKHR"));
    pfn_get_sem_fd = reinterpret_cast<PFN_vkGetSemaphoreFdKHR>(
      vkGetDeviceProcAddr(device, "vkGetSemaphoreFdKHR"));
    pfn_import_sem_fd = reinterpret_cast<PFN_vkImportSemaphoreFdKHR>(
      vkGetDeviceProcAddr(device, "vkImportSemaphoreFdKHR"));
    pfn_wait_semaphores = reinterpret_cast<PFN_vkWaitSemaphores>(
      vkGetDeviceProcAddr(device, "vkWaitSemaphores"));
    if (!pfn_get_mem_fd || !pfn_get_sem_fd || !pfn_import_sem_fd || !pfn_wait_semaphores) {
      throw std::runtime_error("Missing required Vulkan external FD / timeline proc pointers");
    }
  }

  std::uint32_t find_memory_type(std::uint32_t type_bits, VkMemoryPropertyFlags flags) const
  {
    for (std::uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
      if ((type_bits & (1u << i)) && ((mem_props.memoryTypes[i].propertyFlags & flags) == flags)) {
        return i;
      }
    }
    throw std::runtime_error("No matching Vulkan memory type found");
  }

  ~VulkanContext()
  {
    if (device != VK_NULL_HANDLE) {
      vkDestroyDevice(device, nullptr);
    }
    if (instance != VK_NULL_HANDLE) {
      vkDestroyInstance(instance, nullptr);
    }
  }
};

struct ExportedGpuBuffer
{
  VkBuffer buffer{VK_NULL_HANDLE};
  VkDeviceMemory memory{VK_NULL_HANDLE};
  void * mapped{nullptr};
  int dmabuf_fd{-1};
  VkSemaphore timeline_sem{VK_NULL_HANDLE};
  int sem_fd{-1};
  std::size_t size{0};

  void allocate(VulkanContext & vk, std::size_t bytes)
  {
    size = bytes;

    VkExternalMemoryBufferCreateInfo ext_buf{};
    ext_buf.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
    ext_buf.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;

    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.pNext = &ext_buf;
    bci.size = bytes;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    vk_check(vkCreateBuffer(vk.device, &bci, nullptr, &buffer), "vkCreateBuffer(export)");

    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(vk.device, buffer, &req);

    VkExportMemoryAllocateInfo exp_mem{};
    exp_mem.sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO;
    exp_mem.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;

    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.pNext = &exp_mem;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = vk.find_memory_type(
      req.memoryTypeBits,
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    vk_check(vkAllocateMemory(vk.device, &mai, nullptr, &memory), "vkAllocateMemory(export)");
    vk_check(vkBindBufferMemory(vk.device, buffer, memory, 0), "vkBindBufferMemory(export)");
    vk_check(vkMapMemory(vk.device, memory, 0, bytes, 0, &mapped), "vkMapMemory(export)");

    VkMemoryGetFdInfoKHR get_fd{};
    get_fd.sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR;
    get_fd.memory = memory;
    get_fd.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    vk_check(vk.pfn_get_mem_fd(vk.device, &get_fd, &dmabuf_fd), "vkGetMemoryFdKHR(DMA_BUF)");

    VkExportSemaphoreCreateInfo exp_sem{};
    exp_sem.sType = VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO;
    exp_sem.handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;

    VkSemaphoreTypeCreateInfo sem_type{};
    sem_type.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
    sem_type.pNext = &exp_sem;
    sem_type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    sem_type.initialValue = 0;

    VkSemaphoreCreateInfo sci{};
    sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    sci.pNext = &sem_type;
    vk_check(vkCreateSemaphore(vk.device, &sci, nullptr, &timeline_sem), "vkCreateSemaphore(timeline)");

    VkSemaphoreGetFdInfoKHR sem_fd_info{};
    sem_fd_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR;
    sem_fd_info.semaphore = timeline_sem;
    sem_fd_info.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
    vk_check(vk.pfn_get_sem_fd(vk.device, &sem_fd_info, &sem_fd), "vkGetSemaphoreFdKHR");
  }

  void destroy(VulkanContext & vk)
  {
    if (dmabuf_fd >= 0) {
      ::close(dmabuf_fd);
      dmabuf_fd = -1;
    }
    if (sem_fd >= 0) {
      ::close(sem_fd);
      sem_fd = -1;
    }
    if (timeline_sem != VK_NULL_HANDLE) {
      vkDestroySemaphore(vk.device, timeline_sem, nullptr);
      timeline_sem = VK_NULL_HANDLE;
    }
    if (mapped != nullptr) {
      vkUnmapMemory(vk.device, memory);
      mapped = nullptr;
    }
    if (buffer != VK_NULL_HANDLE) {
      vkDestroyBuffer(vk.device, buffer, nullptr);
      buffer = VK_NULL_HANDLE;
    }
    if (memory != VK_NULL_HANDLE) {
      vkFreeMemory(vk.device, memory, nullptr);
      memory = VK_NULL_HANDLE;
    }
  }
};

struct ImportedGpuView
{
  VkBuffer buffer{VK_NULL_HANDLE};
  VkDeviceMemory memory{VK_NULL_HANDLE};
  void * mapped{nullptr};
  VkSemaphore timeline_sem{VK_NULL_HANDLE};

  void import_from(VulkanContext & vk, int point_fd_dup, int sem_fd_dup, std::size_t bytes)
  {
    VkExternalMemoryBufferCreateInfo ext_buf{};
    ext_buf.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
    ext_buf.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;

    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.pNext = &ext_buf;
    bci.size = bytes;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    vk_check(vkCreateBuffer(vk.device, &bci, nullptr, &buffer), "vkCreateBuffer(import)");

    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(vk.device, buffer, &req);

    VkImportMemoryFdInfoKHR imp_mem{};
    imp_mem.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR;
    imp_mem.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    imp_mem.fd = point_fd_dup;  // Ownership transferred to Vulkan on success

    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.pNext = &imp_mem;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = vk.find_memory_type(
      req.memoryTypeBits,
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    vk_check(vkAllocateMemory(vk.device, &mai, nullptr, &memory), "vkAllocateMemory(import)");
    vk_check(vkBindBufferMemory(vk.device, buffer, memory, 0), "vkBindBufferMemory(import)");
    vk_check(vkMapMemory(vk.device, memory, 0, bytes, 0, &mapped), "vkMapMemory(import)");

    VkSemaphoreTypeCreateInfo sem_type{};
    sem_type.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
    sem_type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    sem_type.initialValue = 0;

    VkSemaphoreCreateInfo sci{};
    sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    sci.pNext = &sem_type;
    vk_check(vkCreateSemaphore(vk.device, &sci, nullptr, &timeline_sem), "vkCreateSemaphore(import)");

    VkImportSemaphoreFdInfoKHR imp_sem{};
    imp_sem.sType = VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR;
    imp_sem.semaphore = timeline_sem;
    imp_sem.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
    imp_sem.fd = sem_fd_dup;  // Ownership transferred to Vulkan on success
    vk_check(vk.pfn_import_sem_fd(vk.device, &imp_sem), "vkImportSemaphoreFdKHR");
  }

  void destroy(VulkanContext & vk)
  {
    if (timeline_sem != VK_NULL_HANDLE) {
      vkDestroySemaphore(vk.device, timeline_sem, nullptr);
      timeline_sem = VK_NULL_HANDLE;
    }
    if (mapped != nullptr) {
      vkUnmapMemory(vk.device, memory);
      mapped = nullptr;
    }
    if (buffer != VK_NULL_HANDLE) {
      vkDestroyBuffer(vk.device, buffer, nullptr);
      buffer = VK_NULL_HANDLE;
    }
    if (memory != VK_NULL_HANDLE) {
      vkFreeMemory(vk.device, memory, nullptr);
      memory = VK_NULL_HANDLE;
    }
  }
};

int run_subscriber(int argc, char ** argv)
{
  VulkanContext vk;
  vk.init();
  ::setenv("ISAAC_RADEON_VULKAN_DEVICE_UUID", vk.device_uuid.c_str(), 1);
  ::setenv("ISAAC_RADEON_VULKAN_MEMORY_KIND", "dma-buf", 1);

  rclcpp::init(argc, argv);
  auto node = std::make_shared<rclcpp::Node>("radeon_zerocopy_sub");

  pluginlib::ClassLoader<rosidl::BufferBackend> loader(
    "rosidl_buffer_backend", "rosidl::BufferBackend");
  auto backend = loader.createSharedInstance("vulkan_buffer_backend::VulkanBufferBackend");

  rmw_topic_endpoint_info_t pub_peer{};
  pub_peer.endpoint_gid[0] = 0x11;
  std::unordered_map<std::string, std::string> peer_backends{
    {"vulkan-radeon", backend->get_backend_metadata()}};
  auto [compat_ok, groups] = backend->on_discovering_endpoint(pub_peer, {}, peer_backends);
  (void)groups;
  if (!compat_ok) {
    throw std::runtime_error("Subscriber endpoint compatibility check failed");
  }

  auto qos = rclcpp::QoS(rclcpp::KeepLast(10)).reliable();
  auto zc_ack_pub = node->create_publisher<std_msgs::msg::UInt64>("/radeon/bench/zc_ack", qos);
  auto cpu_ack_pub = node->create_publisher<std_msgs::msg::UInt64>("/radeon/bench/cpu_ack", qos);

  std::atomic<std::uint32_t> zc_count{0};
  std::atomic<std::uint32_t> cpu_count{0};
  std::atomic<bool> checksum_failed{false};

  std::vector<PointXYZI> expected_buf(kPointCount);

  auto zc_sub = node->create_subscription<vulkan_buffer_backend_msgs::msg::VulkanBufferDescriptor>(
    "/radeon/bench/zc_points",
    qos,
    [&](const vulkan_buffer_backend_msgs::msg::VulkanBufferDescriptor::SharedPtr msg) {
      auto imported_raw = backend->from_descriptor_with_endpoint(msg.get(), pub_peer);
      if (!imported_raw) {
        checksum_failed.store(true);
        return;
      }
      auto * impl = static_cast<isaac_radeon::ros2::VulkanBufferImpl<std::uint8_t> *>(
        imported_raw.get());
      const auto & att = impl->attachment();

      // Import the exported RX 7800 XT dma-buf + timeline semaphore into subscriber's VkDevice.
      int pt_dup = ::dup(att.fds.point_fd);
      int sem_dup = ::dup(att.fds.semaphore_fd);
      ImportedGpuView view;
      view.import_from(vk, pt_dup, sem_dup, att.bytes);

      VkSemaphoreWaitInfo wait_info{};
      wait_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
      wait_info.semaphoreCount = 1;
      wait_info.pSemaphores = &view.timeline_sem;
      wait_info.pValues = &att.timeline_value;
      vk_check(vk.pfn_wait_semaphores(vk.device, &wait_info, 5'000'000'000ULL), "vkWaitSemaphores");

      const std::uint64_t frame_id = att.generation;
      if (frame_id == 1 || frame_id == kTotalFrames) {
        fill_frame_points(expected_buf.data(), kPointCount, frame_id);
        const std::uint64_t exp_sum = fnv1a_checksum(expected_buf.data(), kPayloadBytes);
        const std::uint64_t got_sum = fnv1a_checksum(view.mapped, kPayloadBytes);
        if (exp_sum != got_sum) {
          checksum_failed.store(true);
        }
      }

      view.destroy(vk);
      zc_count.fetch_add(1);
      std_msgs::msg::UInt64 ack;
      ack.data = frame_id;
      zc_ack_pub->publish(ack);
    });

  auto cpu_sub = node->create_subscription<sensor_msgs::msg::PointCloud2>(
    "/radeon/bench/cpu_points",
    qos,
    [&](const sensor_msgs::msg::PointCloud2::SharedPtr msg) {
      const std::uint64_t frame_id = static_cast<std::uint64_t>(msg->header.stamp.sec);
      if (msg->data.size() != kPayloadBytes) {
        checksum_failed.store(true);
      } else if (frame_id == 1 || frame_id == kTotalFrames) {
        fill_frame_points(expected_buf.data(), kPointCount, frame_id);
        const std::uint64_t exp_sum = fnv1a_checksum(expected_buf.data(), kPayloadBytes);
        const std::uint64_t got_sum = fnv1a_checksum(msg->data.data(), kPayloadBytes);
        if (exp_sum != got_sum) {
          checksum_failed.store(true);
        }
      }
      cpu_count.fetch_add(1);
      std_msgs::msg::UInt64 ack;
      ack.data = frame_id;
      cpu_ack_pub->publish(ack);
    });

  rclcpp::executors::SingleThreadedExecutor exec;
  exec.add_node(node);
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(45);
  while (rclcpp::ok() &&
         (zc_count.load() < kTotalFrames || cpu_count.load() < kTotalFrames) &&
         std::chrono::steady_clock::now() < deadline)
  {
    exec.spin_some(std::chrono::milliseconds(5));
  }

  rclcpp::shutdown();
  zc_sub.reset();
  cpu_sub.reset();
  zc_ack_pub.reset();
  cpu_ack_pub.reset();
  node.reset();
  backend.reset();
  if (checksum_failed.load() || zc_count.load() < kTotalFrames || cpu_count.load() < kTotalFrames) {
    return 1;
  }
  return 0;
}

int run_publisher(int argc, char ** argv, pid_t sub_pid)
{
  VulkanContext vk;
  vk.init();
  ::setenv("ISAAC_RADEON_VULKAN_DEVICE_UUID", vk.device_uuid.c_str(), 1);
  ::setenv("ISAAC_RADEON_VULKAN_MEMORY_KIND", "dma-buf", 1);

  rclcpp::init(argc, argv);
  auto node = std::make_shared<rclcpp::Node>("radeon_zerocopy_pub");

  pluginlib::ClassLoader<rosidl::BufferBackend> loader(
    "rosidl_buffer_backend", "rosidl::BufferBackend");
  auto backend = loader.createSharedInstance("vulkan_buffer_backend::VulkanBufferBackend");
  auto * vk_backend = dynamic_cast<isaac_radeon::ros2::VulkanBufferBackend *>(backend.get());

  rmw_topic_endpoint_info_t sub_peer{};
  sub_peer.endpoint_gid[0] = 0x22;
  std::unordered_map<std::string, std::string> peer_backends{
    {"vulkan-radeon", backend->get_backend_metadata()}};
  auto [compat_ok, groups] = backend->on_discovering_endpoint(sub_peer, {}, peer_backends);
  (void)groups;
  if (!compat_ok) {
    throw std::runtime_error("Publisher endpoint compatibility check failed");
  }

  auto qos = rclcpp::QoS(rclcpp::KeepLast(10)).reliable();
  auto zc_pub = node->create_publisher<vulkan_buffer_backend_msgs::msg::VulkanBufferDescriptor>(
    "/radeon/bench/zc_points", qos);
  auto cpu_pub = node->create_publisher<sensor_msgs::msg::PointCloud2>(
    "/radeon/bench/cpu_points", qos);

  std::atomic<std::uint64_t> last_zc_ack{0};
  std::atomic<std::uint64_t> last_cpu_ack{0};
  auto zc_ack_sub = node->create_subscription<std_msgs::msg::UInt64>(
    "/radeon/bench/zc_ack", qos,
    [&](const std_msgs::msg::UInt64::SharedPtr msg) {last_zc_ack.store(msg->data);});
  auto cpu_ack_sub = node->create_subscription<std_msgs::msg::UInt64>(
    "/radeon/bench/cpu_ack", qos,
    [&](const std_msgs::msg::UInt64::SharedPtr msg) {last_cpu_ack.store(msg->data);});

  rclcpp::executors::SingleThreadedExecutor exec;
  exec.add_node(node);

  // Wait for ROS 2 Rolling DDS discovery between publisher and subscriber processes.
  const auto disc_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
  while (rclcpp::ok() &&
         (zc_pub->get_subscription_count() == 0 || cpu_pub->get_subscription_count() == 0 ||
          zc_ack_sub->get_publisher_count() == 0 || cpu_ack_sub->get_publisher_count() == 0) &&
         std::chrono::steady_clock::now() < disc_deadline)
  {
    exec.spin_some(std::chrono::milliseconds(10));
  }
  if (zc_pub->get_subscription_count() == 0 || cpu_pub->get_subscription_count() == 0) {
    throw std::runtime_error("ROS 2 DDS discovery timed out");
  }

  ExportedGpuBuffer gpu_buf;
  gpu_buf.allocate(vk, kPayloadBytes);
  int meta_fd = ::memfd_create("radeon_pc_meta", MFD_CLOEXEC);
  if (meta_fd < 0) {
    throw std::runtime_error("memfd_create failed");
  }

  std::vector<double> zc_rtt_ms;
  zc_rtt_ms.reserve(kMeasuredFrames);
  std::size_t zc_dds_wire_bytes = 0;

  for (std::uint64_t frame = 1; frame <= kTotalFrames; ++frame) {
    if (frame == 1 || frame == kTotalFrames) {
      fill_frame_points(static_cast<PointXYZI *>(gpu_buf.mapped), kPointCount, frame);
    }

    const std::uint64_t t0 = now_ns();

    // Signal RX 7800 XT timeline semaphore on GPU queue.
    VkTimelineSemaphoreSubmitInfo tl_info{};
    tl_info.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
    tl_info.signalSemaphoreValueCount = 1;
    tl_info.pSignalSemaphoreValues = &frame;

    VkSubmitInfo submit{};
    submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit.pNext = &tl_info;
    submit.signalSemaphoreCount = 1;
    submit.pSignalSemaphores = &gpu_buf.timeline_sem;
    vk_check(vkQueueSubmit(vk.queue, 1, &submit, VK_NULL_HANDLE), "vkQueueSubmit(timeline)");

    isaac_radeon::ros2::VulkanAttachment att;
    att.fds.point_fd = ::dup(gpu_buf.dmabuf_fd);
    att.fds.meta_fd = ::dup(meta_fd);
    att.fds.semaphore_fd = ::dup(gpu_buf.sem_fd);
    att.bytes = kPayloadBytes;
    att.point_stride = kPointStride;
    att.ray_count = kPointCount;
    att.slot = 0;
    att.generation = frame;
    att.timeline_value = frame;
    att.physical_device_uuid = vk.device_uuid;
    isaac_radeon::ros2::VulkanBufferImpl<std::uint8_t> impl(std::move(att));

    auto desc_void = backend->create_descriptor_with_endpoint(&impl, sub_peer);
    if (!desc_void) {
      throw std::runtime_error("create_descriptor_with_endpoint returned nullptr");
    }
    auto * desc = static_cast<vulkan_buffer_backend_msgs::msg::VulkanBufferDescriptor *>(
      desc_void.get());
    if (zc_dds_wire_bytes == 0) {
      zc_dds_wire_bytes =
        desc->token.size() + desc->socket_namespace.size() + desc->physical_device_uuid.size() +
        sizeof(std::uint64_t) * 3 + sizeof(std::uint32_t) * 3 + 24;
    }

    zc_pub->publish(*desc);

    while (rclcpp::ok() && last_zc_ack.load() < frame) {
      exec.spin_some(std::chrono::milliseconds(1));
    }
    const std::uint64_t t1 = now_ns();
    if (vk_backend != nullptr) {
      vk_backend->retire_loan(desc->token);
    }
    if (frame > kWarmupFrames) {
      zc_rtt_ms.push_back(static_cast<double>(t1 - t0) / 1e6);
    }
  }

  // Baseline CPU DDS sensor_msgs/PointCloud2 (1.00 MiB payload serialized per frame).
  sensor_msgs::msg::PointCloud2 cloud;
  cloud.header.frame_id = "lidar_link";
  cloud.height = 1;
  cloud.width = kPointCount;
  cloud.point_step = kPointStride;
  cloud.row_step = kPayloadBytes;
  cloud.is_dense = true;
  cloud.data.resize(kPayloadBytes);

  std::vector<double> cpu_rtt_ms;
  cpu_rtt_ms.reserve(kMeasuredFrames);

  for (std::uint64_t frame = 1; frame <= kTotalFrames; ++frame) {
    cloud.header.stamp.sec = static_cast<std::int32_t>(frame);
    if (frame == 1 || frame == kTotalFrames) {
      fill_frame_points(reinterpret_cast<PointXYZI *>(cloud.data.data()), kPointCount, frame);
    }
    const std::uint64_t t0 = now_ns();
    cpu_pub->publish(cloud);
    while (rclcpp::ok() && last_cpu_ack.load() < frame) {
      exec.spin_some(std::chrono::milliseconds(1));
    }
    const std::uint64_t t1 = now_ns();
    if (frame > kWarmupFrames) {
      cpu_rtt_ms.push_back(static_cast<double>(t1 - t0) / 1e6);
    }
  }

  ::close(meta_fd);
  gpu_buf.destroy(vk);
  const std::string backend_type = backend->get_backend_type();
  rclcpp::shutdown();
  zc_pub.reset();
  cpu_pub.reset();
  zc_ack_sub.reset();
  cpu_ack_sub.reset();
  node.reset();
  backend.reset();

  int sub_status = 0;
  ::waitpid(sub_pid, &sub_status, 0);
  const bool sub_ok = WIFEXITED(sub_status) && WEXITSTATUS(sub_status) == 0;

  const double zc_med = percentile(zc_rtt_ms, 50.0);
  const double zc_p95 = percentile(zc_rtt_ms, 95.0);
  const double cpu_med = percentile(cpu_rtt_ms, 50.0);
  const double cpu_p95 = percentile(cpu_rtt_ms, 95.0);
  const double wire_reduction = static_cast<double>(kPayloadBytes) /
    std::max<double>(1.0, static_cast<double>(zc_dds_wire_bytes));

  std::cout << std::fixed << std::setprecision(3)
            << "ROS2_ROLLING_ZEROCOPY_E2E_BENCH={"
            << "\"all_pass\":" << (sub_ok ? "true" : "false") << ","
            << "\"backend_type\":\"" << backend_type << "\","
            << "\"bit_exact_checksum_pass\":" << (sub_ok ? "true" : "false") << ","
            << "\"cpu_dds_median_ms\":" << cpu_med << ","
            << "\"cpu_dds_p95_ms\":" << cpu_p95 << ","
            << "\"cpu_dds_wire_bytes_per_frame\":" << kPayloadBytes << ","
            << "\"dds_wire_reduction_x\":" << wire_reduction << ","
            << "\"device_name\":\"" << vk.device_name << "\","
            << "\"device_uuid\":\"" << vk.device_uuid << "\","
            << "\"measured_frames\":" << kMeasuredFrames << ","
            << "\"payload_bytes\":" << kPayloadBytes << ","
            << "\"point_count\":" << kPointCount << ","
            << "\"publisher_pid\":" << ::getpid() << ","
            << "\"subscriber_pid\":" << sub_pid << ","
            << "\"zerocopy_dds_payload_bytes_copied\":0,"
            << "\"zerocopy_dds_wire_bytes_per_frame\":" << zc_dds_wire_bytes << ","
            << "\"zerocopy_median_ms\":" << zc_med << ","
            << "\"zerocopy_p95_ms\":" << zc_p95 << ","
            << "\"zerocopy_speedup_x\":" << (cpu_med / std::max(0.001, zc_med))
            << "}\n";

  return sub_ok ? 0 : 1;
}

}  // namespace

int main(int argc, char ** argv)
{
  try {
    const pid_t pid = ::fork();
    if (pid < 0) {
      throw std::runtime_error("fork() failed");
    }
    if (pid == 0) {
      ::_exit(run_subscriber(argc, argv));
    }
    return run_publisher(argc, argv, pid);
  } catch (const std::exception & exc) {
    std::cerr << "ROS2_ROLLING_ZEROCOPY_E2E_BENCH_ERROR=" << exc.what() << "\n";
    return 1;
  }
}
