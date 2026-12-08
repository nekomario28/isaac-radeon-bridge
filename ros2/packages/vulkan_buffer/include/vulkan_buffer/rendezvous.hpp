#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>

namespace isaac_radeon::vulkan_buffer
{

struct DescriptorData
{
  std::string token;
  std::uint64_t bytes{0};
  std::uint32_t point_stride{0};
  std::uint32_t ray_count{0};
  std::uint32_t slot{0};
  std::uint64_t generation{0};
  std::uint64_t timeline_value{0};
  std::string socket_namespace;
  std::string physical_device_uuid;
};

struct ExportedFds
{
  int point_fd{-1};
  int meta_fd{-1};
  int semaphore_fd{-1};
};

// Metadata negotiation string advertised by vulkan-radeon endpoints.
std::string format_backend_metadata(
  const std::string & physical_device_uuid,
  const std::string & host_id,
  const std::string & memory_kind = "dma-buf");

// Returns true iff a peer's advertised metadata matches local host & GPU UUID.
// Non-local hosts, mismatched GPUs, or unsupported backends return false so
// rosidl::BufferBackend returns nullptr and RMW falls back to CPU DDS.
bool endpoint_metadata_compatible(
  const std::string & local_uuid,
  const std::string & local_host,
  const std::string & peer_metadata);

std::string local_machine_host_id();
std::string generate_random_token_hex();
void close_fds(ExportedFds & fds);

// Publisher-side Unix-domain SCM_RIGHTS FD rendezvous server with same-UID
// SO_PEERCRED enforcement and P21 deferred-retirement lease tracking.
class RendezvousServer
{
public:
  explicit RendezvousServer(std::string socket_path);
  ~RendezvousServer();

  RendezvousServer(const RendezvousServer &) = delete;
  RendezvousServer & operator=(const RendezvousServer &) = delete;

  bool start();
  void stop();

  const std::string & socket_path() const noexcept {return socket_path_;}

  // Duplicates fds internally; caller retains ownership of its originals.
  std::optional<DescriptorData> register_loan(
    const ExportedFds & fds,
    std::uint64_t bytes,
    std::uint32_t point_stride,
    std::uint32_t ray_count,
    std::uint32_t slot,
    std::uint64_t generation,
    std::uint64_t timeline_value,
    const std::string & physical_device_uuid);

  // Retires and closes the duplicated server-side FDs for token (P21 retirement).
  bool retire_loan(const std::string & token);

  std::uint64_t served_count() const noexcept
  {
    return served_count_.load(std::memory_order_relaxed);
  }

  std::uint64_t rejected_uid_count() const noexcept
  {
    return rejected_uid_count_.load(std::memory_order_relaxed);
  }

private:
  struct Entry
  {
    ExportedFds fds;
    DescriptorData desc;
    std::uint32_t transfers{0};
  };

  void serve_loop();
  void handle_client(int client_fd);

  std::string socket_path_;
  int listen_fd_{-1};
  std::atomic<bool> running_{false};
  std::thread worker_;
  std::mutex mu_;
  std::unordered_map<std::string, Entry> entries_;
  std::atomic<std::uint64_t> served_count_{0};
  std::atomic<std::uint64_t> rejected_uid_count_{0};
};

// Subscriber-side Unix-domain SCM_RIGHTS FD resolver.
bool resolve_loan_fds(
  const std::string & socket_path,
  const std::string & token,
  ExportedFds & out_fds,
  std::string * out_error = nullptr);

}  // namespace isaac_radeon::vulkan_buffer
