// Copyright 2026 isaac-radeon-bridge contributors
// SPDX-License-Identifier: Apache-2.0

#include "vulkan_buffer_backend/vulkan_buffer_backend.hpp"

#include <unistd.h>

#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <vector>

#include "pluginlib/class_list_macros.hpp"
#include "rosidl_buffer/cpu_buffer_impl.hpp"
#include "rosidl_typesupport_cpp/message_type_support.hpp"
#include "vulkan_buffer_backend_msgs/msg/vulkan_buffer_descriptor.hpp"

namespace isaac_radeon::ros2
{

namespace
{

int dup_if_valid(int fd)
{
  if (fd < 0) {
    return -1;
  }
  return ::dup(fd);
}

std::string env_or_default(const char * name, const char * fallback)
{
  const char * val = std::getenv(name);
  if (val != nullptr && val[0] != '\0') {
    return std::string(val);
  }
  return std::string(fallback);
}

void delete_uint8_impl(void * ptr)
{
  delete static_cast<VulkanBufferImpl<std::uint8_t> *>(ptr);
}

}  // namespace

VulkanAttachment::~VulkanAttachment()
{
  isaac_radeon::vulkan_buffer::close_fds(fds);
}

VulkanAttachment::VulkanAttachment(VulkanAttachment && other) noexcept
: fds(other.fds),
  bytes(other.bytes),
  point_stride(other.point_stride),
  ray_count(other.ray_count),
  slot(other.slot),
  generation(other.generation),
  timeline_value(other.timeline_value),
  physical_device_uuid(std::move(other.physical_device_uuid)),
  cpu_staging(std::move(other.cpu_staging))
{
  other.fds = {};
  other.bytes = 0;
}

VulkanAttachment & VulkanAttachment::operator=(VulkanAttachment && other) noexcept
{
  if (this != &other) {
    isaac_radeon::vulkan_buffer::close_fds(fds);
    fds = other.fds;
    bytes = other.bytes;
    point_stride = other.point_stride;
    ray_count = other.ray_count;
    slot = other.slot;
    generation = other.generation;
    timeline_value = other.timeline_value;
    physical_device_uuid = std::move(other.physical_device_uuid);
    cpu_staging = std::move(other.cpu_staging);
    other.fds = {};
    other.bytes = 0;
  }
  return *this;
}

template<typename T>
std::unique_ptr<rosidl::BufferImplBase<T>> VulkanBufferImpl<T>::to_cpu() const
{
  std::vector<T> host_copy(size());
  if (!attachment_.cpu_staging.empty() && !host_copy.empty()) {
    const std::size_t copy_bytes =
      std::min(attachment_.cpu_staging.size(), host_copy.size() * sizeof(T));
    std::memcpy(host_copy.data(), attachment_.cpu_staging.data(), copy_bytes);
  }
  auto cpu = std::make_unique<rosidl::CpuBufferImpl<T>>();
  cpu->get_storage() = std::move(host_copy);
  return cpu;
}

template<typename T>
std::unique_ptr<rosidl::BufferImplBase<T>> VulkanBufferImpl<T>::clone() const
{
  VulkanAttachment copy;
  copy.fds.point_fd = dup_if_valid(attachment_.fds.point_fd);
  copy.fds.meta_fd = dup_if_valid(attachment_.fds.meta_fd);
  copy.fds.semaphore_fd = dup_if_valid(attachment_.fds.semaphore_fd);
  copy.bytes = attachment_.bytes;
  copy.point_stride = attachment_.point_stride;
  copy.ray_count = attachment_.ray_count;
  copy.slot = attachment_.slot;
  copy.generation = attachment_.generation;
  copy.timeline_value = attachment_.timeline_value;
  copy.physical_device_uuid = attachment_.physical_device_uuid;
  copy.cpu_staging = attachment_.cpu_staging;
  return std::make_unique<VulkanBufferImpl<T>>(std::move(copy));
}

template class VulkanBufferImpl<std::uint8_t>;

VulkanBufferBackend::VulkanBufferBackend()
: local_host_id_(isaac_radeon::vulkan_buffer::local_machine_host_id()),
  local_device_uuid_(env_or_default("ISAAC_RADEON_VULKAN_DEVICE_UUID", "radeon-local-default")),
  memory_kind_(env_or_default("ISAAC_RADEON_VULKAN_MEMORY_KIND", "dma-buf"))
{
}

VulkanBufferBackend::~VulkanBufferBackend()
{
  std::lock_guard<std::mutex> lock(mu_);
  if (rendezvous_) {
    rendezvous_->stop();
  }
}

std::string VulkanBufferBackend::get_backend_metadata() const
{
  return isaac_radeon::vulkan_buffer::format_backend_metadata(
    local_device_uuid_, local_host_id_, memory_kind_);
}

const rosidl_message_type_support_t * VulkanBufferBackend::get_descriptor_type_support() const
{
  return rosidl_typesupport_cpp::get_message_type_support_handle<
    vulkan_buffer_backend_msgs::msg::VulkanBufferDescriptor>();
}

std::shared_ptr<void> VulkanBufferBackend::create_empty_descriptor() const
{
  return std::make_shared<vulkan_buffer_backend_msgs::msg::VulkanBufferDescriptor>();
}

std::string VulkanBufferBackend::endpoint_gid_key(const rmw_topic_endpoint_info_t & info)
{
  std::ostringstream oss;
  oss << std::hex << std::setfill('0');
  for (std::size_t i = 0; i < RMW_GID_STORAGE_SIZE; ++i) {
    oss << std::setw(2) << static_cast<unsigned int>(info.endpoint_gid[i]);
  }
  return oss.str();
}

bool VulkanBufferBackend::ensure_rendezvous_started() const
{
  if (rendezvous_) {
    return true;
  }
  const std::string sock =
    "@isaac_radeon_ros2_vk_" + std::to_string(static_cast<unsigned long>(::getpid()));
  auto server = std::make_unique<isaac_radeon::vulkan_buffer::RendezvousServer>(sock);
  if (!server->start()) {
    return false;
  }
  rendezvous_ = std::move(server);
  return true;
}

std::shared_ptr<void> VulkanBufferBackend::create_descriptor_with_endpoint(
  const void * impl,
  const rmw_topic_endpoint_info_t & endpoint_info) const
{
  if (impl == nullptr) {
    return nullptr;
  }

  const std::string gid_key = endpoint_gid_key(endpoint_info);
  {
    std::lock_guard<std::mutex> lock(mu_);
    const auto it = peer_compatibility_.find(gid_key);
    // Strict zero-copy gating: if the peer has not been verified as same-host
    // + matching Radeon Vulkan GPU UUID, return nullptr so RMW falls back to
    // ordinary CPU DDS serialization (e.g. remote Jetson Orin HITL peer).
    if (it == peer_compatibility_.end() || !it->second) {
      return nullptr;
    }
    if (!ensure_rendezvous_started()) {
      return nullptr;
    }
  }

  const auto * vk_impl = static_cast<const VulkanBufferImpl<std::uint8_t> *>(impl);
  const auto & att = vk_impl->attachment();
  if (att.fds.point_fd < 0 || att.fds.meta_fd < 0 || att.fds.semaphore_fd < 0) {
    return nullptr;
  }

  const std::string uuid =
    att.physical_device_uuid.empty() ? local_device_uuid_ : att.physical_device_uuid;

  std::optional<isaac_radeon::vulkan_buffer::DescriptorData> registered;
  {
    std::lock_guard<std::mutex> lock(mu_);
    registered = rendezvous_->register_loan(
      att.fds,
      static_cast<std::uint64_t>(att.bytes),
      att.point_stride,
      att.ray_count,
      att.slot,
      att.generation,
      att.timeline_value,
      uuid);
  }
  if (!registered.has_value()) {
    return nullptr;
  }

  auto msg = std::make_shared<vulkan_buffer_backend_msgs::msg::VulkanBufferDescriptor>();
  msg->token = registered->token;
  msg->bytes = registered->bytes;
  msg->point_stride = registered->point_stride;
  msg->ray_count = registered->ray_count;
  msg->slot = registered->slot;
  msg->generation = registered->generation;
  msg->timeline_value = registered->timeline_value;
  msg->socket_namespace = registered->socket_namespace;
  msg->physical_device_uuid = registered->physical_device_uuid;
  return msg;
}

std::unique_ptr<void, void (*)(void *)> VulkanBufferBackend::from_descriptor_with_endpoint(
  const void * descriptor,
  const rmw_topic_endpoint_info_t & /*endpoint_info*/) const
{
  if (descriptor == nullptr) {
    return {nullptr, delete_uint8_impl};
  }

  const auto * msg =
    static_cast<const vulkan_buffer_backend_msgs::msg::VulkanBufferDescriptor *>(descriptor);
  if (msg->token.empty() || msg->socket_namespace.empty()) {
    return {nullptr, delete_uint8_impl};
  }
  if (!msg->physical_device_uuid.empty() && msg->physical_device_uuid != local_device_uuid_) {
    return {nullptr, delete_uint8_impl};
  }

  isaac_radeon::vulkan_buffer::ExportedFds fds{};
  if (!isaac_radeon::vulkan_buffer::resolve_loan_fds(msg->socket_namespace, msg->token, fds)) {
    return {nullptr, delete_uint8_impl};
  }

  VulkanAttachment att;
  att.fds = fds;
  att.bytes = static_cast<std::size_t>(msg->bytes);
  att.point_stride = msg->point_stride;
  att.ray_count = msg->ray_count;
  att.slot = msg->slot;
  att.generation = msg->generation;
  att.timeline_value = msg->timeline_value;
  att.physical_device_uuid = msg->physical_device_uuid;

  auto * impl = new VulkanBufferImpl<std::uint8_t>(std::move(att));
  return {impl, delete_uint8_impl};
}

std::pair<bool, std::vector<std::set<std::uint32_t>>>
VulkanBufferBackend::on_discovering_endpoint(
  const rmw_topic_endpoint_info_t & endpoint_info,
  const std::vector<rmw_topic_endpoint_info_t> & existing_endpoints,
  const std::unordered_map<std::string, std::string> & endpoint_supported_backends)
{
  bool compatible = false;
  const auto it = endpoint_supported_backends.find("vulkan-radeon");
  if (it != endpoint_supported_backends.end()) {
    compatible = isaac_radeon::vulkan_buffer::endpoint_metadata_compatible(
      local_device_uuid_, local_host_id_, it->second);
  }

  const std::string gid_key = endpoint_gid_key(endpoint_info);
  {
    std::lock_guard<std::mutex> lock(mu_);
    peer_compatibility_[gid_key] = compatible;
  }

  std::vector<std::set<std::uint32_t>> groups;
  if (compatible) {
    std::set<std::uint32_t> group;
    for (std::uint32_t i = 0; i < existing_endpoints.size(); ++i) {
      const auto existing_key = endpoint_gid_key(existing_endpoints[i]);
      std::lock_guard<std::mutex> lock(mu_);
      const auto eit = peer_compatibility_.find(existing_key);
      if (eit != peer_compatibility_.end() && eit->second) {
        group.insert(i);
      }
    }
    groups.push_back(std::move(group));
  }
  return {compatible, std::move(groups)};
}

bool VulkanBufferBackend::retire_loan(const std::string & token) const
{
  std::lock_guard<std::mutex> lock(mu_);
  if (!rendezvous_) {
    return false;
  }
  return rendezvous_->retire_loan(token);
}

}  // namespace isaac_radeon::ros2

PLUGINLIB_EXPORT_CLASS(
  isaac_radeon::ros2::VulkanBufferBackend,
  rosidl::BufferBackend)
