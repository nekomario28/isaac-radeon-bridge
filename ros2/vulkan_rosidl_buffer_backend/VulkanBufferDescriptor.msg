# Serializable descriptor for a same-host Vulkan/Radeon rosidl::Buffer backend.
# POSIX file descriptor integers are intentionally NOT serialized here. The
# token is resolved through a Unix-domain SCM_RIGHTS side channel.

string token
uint64 bytes
uint32 point_stride
uint32 ray_count
uint32 slot
uint64 generation
uint64 timeline_value
string socket_namespace
string physical_device_uuid
