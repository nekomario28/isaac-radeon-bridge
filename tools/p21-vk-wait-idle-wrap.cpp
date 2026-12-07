#include <vulkan/vulkan.h>

#include <atomic>
#include <cstdint>

namespace {
std::atomic<uint64_t> gP21DeviceWaitIdleCalls{0};
}

extern "C" VkResult __real_vkDeviceWaitIdle(VkDevice device);

extern "C" VkResult __wrap_vkDeviceWaitIdle(VkDevice device)
{
    gP21DeviceWaitIdleCalls.fetch_add(1, std::memory_order_relaxed);
    return __real_vkDeviceWaitIdle(device);
}

extern "C" uint64_t irv21_device_wait_idle_calls()
{
    return gP21DeviceWaitIdleCalls.load(std::memory_order_relaxed);
}
