#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "rosidl_buffer/buffer_impl_base.hpp"
#include "rosidl_buffer_backend/buffer_backend.hpp"

namespace isaac_radeon::ros2
{

// Runtime-owned attachment. The FDs are received through SCM_RIGHTS and are not
// fields of the ROS descriptor message.
struct VulkanAttachment
{
  int point_fd{-1};
  int meta_fd{-1};
  int semaphore_fd{-1};
  std::size_t bytes{0};
  std::uint32_t point_stride{0};
  std::uint32_t ray_count{0};
  std::uint32_t slot{0};
  std::uint64_t generation{0};
  std::uint64_t timeline_value{0};
};

// Concrete BufferImpl shape for the future plugin. The implementation owns an
// imported Vulkan allocation and its imported timeline semaphore. to_cpu() is
// the explicit compatibility fallback and is the only operation allowed to
// copy payload bytes back to CPU memory.
template<typename T>
class VulkanBufferImpl final : public rosidl::BufferImplBase<T>
{
public:
  explicit VulkanBufferImpl(VulkanAttachment attachment)
  : attachment_(std::move(attachment)) {}

  std::string get_backend_type() const override {return "vulkan-radeon";}

  std::size_t size() const override
  {
    return sizeof(T) == 0 ? 0 : attachment_.bytes / sizeof(T);
  }

  std::unique_ptr<rosidl::BufferImplBase<T>> to_cpu() const override;
  std::unique_ptr<rosidl::BufferImplBase<T>> clone() const override;

  const VulkanAttachment & attachment() const noexcept {return attachment_;}

private:
  VulkanAttachment attachment_;
};

// Prototype plugin interface. The final implementation will return generated
// VulkanBufferDescriptor type support and use an endpoint-aware Unix-domain
// rendezvous registry. Non-local/incompatible peers return nullptr so RMW can
// fall back to CPU serialization exactly as the upstream API specifies.
class VulkanBufferBackend final : public rosidl::BufferBackend
{
public:
  std::string get_backend_type() const override {return "vulkan-radeon";}

  std::string get_backend_metadata() const override
  {
    return "transport=scm-rights;memory=opaque-fd;sync=opaque-fd-timeline;version=1";
  }

  const rosidl_message_type_support_t * get_descriptor_type_support() const override;
  std::shared_ptr<void> create_empty_descriptor() const override;

  std::shared_ptr<void> create_descriptor_with_endpoint(
    const void * impl,
    const rmw_topic_endpoint_info_t & endpoint_info) const override;

  std::unique_ptr<void, void (*)(void *)> from_descriptor_with_endpoint(
    const void * descriptor,
    const rmw_topic_endpoint_info_t & endpoint_info) const override;

  std::pair<bool, std::vector<std::set<std::uint32_t>>> on_discovering_endpoint(
    const rmw_topic_endpoint_info_t & endpoint_info,
    const std::vector<rmw_topic_endpoint_info_t> & existing_endpoints,
    const std::unordered_map<std::string, std::string> & endpoint_supported_backends) override;
};

}  // namespace isaac_radeon::ros2
