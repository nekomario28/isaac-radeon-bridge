#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "vulkan_buffer/rendezvous.hpp"

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <poll.h>
#include <sys/random.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

namespace isaac_radeon::vulkan_buffer
{

namespace
{

std::string extract_kv(const std::string & meta, const std::string & key)
{
  const std::string prefix = key + "=";
  std::size_t pos = 0;
  while (pos < meta.size()) {
    std::size_t end = meta.find(';', pos);
    if (end == std::string::npos) {
      end = meta.size();
    }
    if (end - pos >= prefix.size() && meta.compare(pos, prefix.size(), prefix) == 0) {
      return meta.substr(pos + prefix.size(), end - pos - prefix.size());
    }
    pos = end + 1;
  }
  return "";
}

bool make_sockaddr_un(const std::string & path, sockaddr_un & addr, socklen_t & len)
{
  std::memset(&addr, 0, sizeof(addr));
  addr.sun_family = AF_UNIX;
  if (path.empty() || path.size() >= sizeof(addr.sun_path) - 1) {
    return false;
  }
  if (path[0] == '@') {
    // Abstract Linux namespace socket: leading NUL byte + name.
    addr.sun_path[0] = '\0';
    std::memcpy(addr.sun_path + 1, path.data() + 1, path.size() - 1);
    len = static_cast<socklen_t>(offsetof(sockaddr_un, sun_path) + path.size());
  } else {
    std::memcpy(addr.sun_path, path.data(), path.size() + 1);
    len = static_cast<socklen_t>(offsetof(sockaddr_un, sun_path) + path.size() + 1);
  }
  return true;
}

}  // namespace

std::string format_backend_metadata(
  const std::string & physical_device_uuid,
  const std::string & host_id,
  const std::string & memory_kind)
{
  return "transport=scm-rights;memory=" + memory_kind +
         ";sync=opaque-fd-timeline;version=1;uuid=" + physical_device_uuid +
         ";host=" + host_id;
}

bool endpoint_metadata_compatible(
  const std::string & local_uuid,
  const std::string & local_host,
  const std::string & peer_metadata)
{
  if (local_uuid.empty() || local_host.empty() || peer_metadata.empty()) {
    return false;
  }
  if (extract_kv(peer_metadata, "transport") != "scm-rights") {
    return false;
  }
  if (extract_kv(peer_metadata, "version") != "1") {
    return false;
  }
  if (extract_kv(peer_metadata, "uuid") != local_uuid) {
    return false;
  }
  if (extract_kv(peer_metadata, "host") != local_host) {
    return false;
  }
  return true;
}

std::string local_machine_host_id()
{
  char buf[128] = {0};
  int fd = ::open("/etc/machine-id", O_RDONLY | O_CLOEXEC);
  if (fd >= 0) {
    ssize_t n = ::read(fd, buf, sizeof(buf) - 1);
    ::close(fd);
    if (n > 0) {
      std::string id(buf, static_cast<std::size_t>(n));
      while (!id.empty() && (id.back() == '\n' || id.back() == '\r' || id.back() == ' ')) {
        id.pop_back();
      }
      if (!id.empty()) {
        return id;
      }
    }
  }
  if (::gethostname(buf, sizeof(buf) - 1) == 0 && buf[0] != '\0') {
    return std::string(buf);
  }
  return "localhost";
}

std::string generate_random_token_hex()
{
  unsigned char raw[16] = {0};
  ssize_t got = ::getrandom(raw, sizeof(raw), 0);
  if (got != static_cast<ssize_t>(sizeof(raw))) {
    int fd = ::open("/dev/urandom", O_RDONLY | O_CLOEXEC);
    if (fd >= 0) {
      (void)::read(fd, raw, sizeof(raw));
      ::close(fd);
    }
  }
  static const char kHex[] = "0123456789abcdef";
  std::string out(32, '0');
  for (std::size_t i = 0; i < 16; ++i) {
    out[i * 2] = kHex[(raw[i] >> 4) & 0xF];
    out[i * 2 + 1] = kHex[raw[i] & 0xF];
  }
  return out;
}

void close_fds(ExportedFds & fds)
{
  if (fds.point_fd >= 0) {
    ::close(fds.point_fd);
    fds.point_fd = -1;
  }
  if (fds.meta_fd >= 0) {
    ::close(fds.meta_fd);
    fds.meta_fd = -1;
  }
  if (fds.semaphore_fd >= 0) {
    ::close(fds.semaphore_fd);
    fds.semaphore_fd = -1;
  }
}

RendezvousServer::RendezvousServer(std::string socket_path)
: socket_path_(std::move(socket_path))
{
}

RendezvousServer::~RendezvousServer()
{
  stop();
}

bool RendezvousServer::start()
{
  if (running_.load()) {
    return true;
  }
  sockaddr_un addr{};
  socklen_t addr_len = 0;
  if (!make_sockaddr_un(socket_path_, addr, addr_len)) {
    return false;
  }
  if (socket_path_[0] != '@') {
    ::unlink(socket_path_.c_str());
  }
  int fd = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
  if (fd < 0) {
    return false;
  }
  if (::bind(fd, reinterpret_cast<const sockaddr *>(&addr), addr_len) != 0) {
    ::close(fd);
    return false;
  }
  if (::listen(fd, 16) != 0) {
    ::close(fd);
    return false;
  }
  listen_fd_ = fd;
  running_.store(true);
  worker_ = std::thread(&RendezvousServer::serve_loop, this);
  return true;
}

void RendezvousServer::stop()
{
  if (!running_.exchange(false)) {
    return;
  }
  if (listen_fd_ >= 0) {
    ::shutdown(listen_fd_, SHUT_RDWR);
    ::close(listen_fd_);
    listen_fd_ = -1;
  }
  if (worker_.joinable()) {
    worker_.join();
  }
  if (!socket_path_.empty() && socket_path_[0] != '@') {
    ::unlink(socket_path_.c_str());
  }
  std::lock_guard<std::mutex> lk(mu_);
  for (auto & kv : entries_) {
    close_fds(kv.second.fds);
  }
  entries_.clear();
}

std::optional<DescriptorData> RendezvousServer::register_loan(
  const ExportedFds & fds,
  std::uint64_t bytes,
  std::uint32_t point_stride,
  std::uint32_t ray_count,
  std::uint32_t slot,
  std::uint64_t generation,
  std::uint64_t timeline_value,
  const std::string & physical_device_uuid)
{
  if (fds.point_fd < 0 || fds.meta_fd < 0 || fds.semaphore_fd < 0) {
    return std::nullopt;
  }
  ExportedFds owned{};
  owned.point_fd = ::fcntl(fds.point_fd, F_DUPFD_CLOEXEC, 0);
  owned.meta_fd = ::fcntl(fds.meta_fd, F_DUPFD_CLOEXEC, 0);
  owned.semaphore_fd = ::fcntl(fds.semaphore_fd, F_DUPFD_CLOEXEC, 0);
  if (owned.point_fd < 0 || owned.meta_fd < 0 || owned.semaphore_fd < 0) {
    close_fds(owned);
    return std::nullopt;
  }

  DescriptorData desc;
  desc.token = generate_random_token_hex();
  desc.bytes = bytes;
  desc.point_stride = point_stride;
  desc.ray_count = ray_count;
  desc.slot = slot;
  desc.generation = generation;
  desc.timeline_value = timeline_value;
  desc.socket_namespace = socket_path_;
  desc.physical_device_uuid = physical_device_uuid;

  std::lock_guard<std::mutex> lk(mu_);
  entries_.emplace(desc.token, Entry{owned, desc, 0});
  return desc;
}

bool RendezvousServer::retire_loan(const std::string & token)
{
  std::lock_guard<std::mutex> lk(mu_);
  auto it = entries_.find(token);
  if (it == entries_.end()) {
    return false;
  }
  close_fds(it->second.fds);
  entries_.erase(it);
  return true;
}

void RendezvousServer::serve_loop()
{
  while (running_.load()) {
    pollfd pfd{};
    pfd.fd = listen_fd_;
    pfd.events = POLLIN;
    int prc = ::poll(&pfd, 1, 50);
    if (prc <= 0) {
      continue;
    }
    int cfd = ::accept4(listen_fd_, nullptr, nullptr, SOCK_CLOEXEC);
    if (cfd < 0) {
      continue;
    }
    handle_client(cfd);
    ::close(cfd);
  }
}

void RendezvousServer::handle_client(int client_fd)
{
  // Enforce same-UID peer credentials so other local users cannot resolve GPU FDs.
  ucred cred{};
  socklen_t cred_len = sizeof(cred);
  if (::getsockopt(client_fd, SOL_SOCKET, SO_PEERCRED, &cred, &cred_len) != 0 ||
      cred.uid != ::geteuid()) {
    rejected_uid_count_.fetch_add(1, std::memory_order_relaxed);
    return;
  }

  char token_buf[64] = {0};
  ssize_t n = ::recv(client_fd, token_buf, sizeof(token_buf) - 1, 0);
  if (n <= 0) {
    return;
  }
  std::string token(token_buf, static_cast<std::size_t>(n));
  while (!token.empty() && (token.back() == '\n' || token.back() == '\r' || token.back() == '\0')) {
    token.pop_back();
  }

  int send_fds[3] = {-1, -1, -1};
  {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = entries_.find(token);
    if (it == entries_.end()) {
      const char status = 0;
      (void)::send(client_fd, &status, 1, MSG_NOSIGNAL);
      return;
    }
    send_fds[0] = it->second.fds.point_fd;
    send_fds[1] = it->second.fds.meta_fd;
    send_fds[2] = it->second.fds.semaphore_fd;
    it->second.transfers++;
  }

  char status = 1;
  iovec iov{};
  iov.iov_base = &status;
  iov.iov_len = 1;

  alignas(cmsghdr) char cbuf[CMSG_SPACE(sizeof(send_fds))];
  std::memset(cbuf, 0, sizeof(cbuf));
  msghdr msg{};
  msg.msg_iov = &iov;
  msg.msg_iovlen = 1;
  msg.msg_control = cbuf;
  msg.msg_controllen = sizeof(cbuf);

  cmsghdr * cmsg = CMSG_FIRSTHDR(&msg);
  cmsg->cmsg_level = SOL_SOCKET;
  cmsg->cmsg_type = SCM_RIGHTS;
  cmsg->cmsg_len = CMSG_LEN(sizeof(send_fds));
  std::memcpy(CMSG_DATA(cmsg), send_fds, sizeof(send_fds));

  if (::sendmsg(client_fd, &msg, MSG_NOSIGNAL) == 1) {
    served_count_.fetch_add(1, std::memory_order_relaxed);
  }
}

bool resolve_loan_fds(
  const std::string & socket_path,
  const std::string & token,
  ExportedFds & out_fds,
  std::string * out_error)
{
  out_fds = ExportedFds{};
  sockaddr_un addr{};
  socklen_t addr_len = 0;
  if (!make_sockaddr_un(socket_path, addr, addr_len)) {
    if (out_error) *out_error = "invalid Unix socket path";
    return false;
  }
  int fd = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
  if (fd < 0) {
    if (out_error) *out_error = "socket() failed";
    return false;
  }
  if (::connect(fd, reinterpret_cast<const sockaddr *>(&addr), addr_len) != 0) {
    if (out_error) *out_error = std::string("connect() failed: ") + std::strerror(errno);
    ::close(fd);
    return false;
  }
  if (::send(fd, token.data(), token.size(), MSG_NOSIGNAL) != static_cast<ssize_t>(token.size())) {
    if (out_error) *out_error = "send(token) failed";
    ::close(fd);
    return false;
  }

  char status = 0;
  iovec iov{};
  iov.iov_base = &status;
  iov.iov_len = 1;

  int recv_fds[3] = {-1, -1, -1};
  alignas(cmsghdr) char cbuf[CMSG_SPACE(sizeof(recv_fds))];
  std::memset(cbuf, 0, sizeof(cbuf));
  msghdr msg{};
  msg.msg_iov = &iov;
  msg.msg_iovlen = 1;
  msg.msg_control = cbuf;
  msg.msg_controllen = sizeof(cbuf);

  ssize_t n = ::recvmsg(fd, &msg, MSG_CMSG_CLOEXEC);
  ::close(fd);
  if (n != 1 || status != 1) {
    if (out_error) *out_error = "rendezvous token rejected or not found";
    return false;
  }
  bool got_fds = false;
  for (cmsghdr * cmsg = CMSG_FIRSTHDR(&msg); cmsg != nullptr; cmsg = CMSG_NXTHDR(&msg, cmsg)) {
    if (cmsg->cmsg_level == SOL_SOCKET && cmsg->cmsg_type == SCM_RIGHTS &&
        cmsg->cmsg_len >= CMSG_LEN(sizeof(recv_fds))) {
      std::memcpy(recv_fds, CMSG_DATA(cmsg), sizeof(recv_fds));
      got_fds = true;
      break;
    }
  }
  if (!got_fds || recv_fds[0] < 0 || recv_fds[1] < 0 || recv_fds[2] < 0) {
    if (out_error) *out_error = "SCM_RIGHTS did not carry 3 valid FDs";
    return false;
  }
  out_fds.point_fd = recv_fds[0];
  out_fds.meta_fd = recv_fds[1];
  out_fds.semaphore_fd = recv_fds[2];
  return true;
}

}  // namespace isaac_radeon::vulkan_buffer
