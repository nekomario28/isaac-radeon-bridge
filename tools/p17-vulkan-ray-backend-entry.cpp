// P17 production entry translation unit.
//
// A regular ray batch and the compact LiDAR control block intentionally share
// the persistent input VkBuffer. Any regular batch therefore invalidates the
// cached LiDAR control layout. Keep the core backend reusable and make that
// ownership transition explicit at the exported ABI boundary.
#define irv17_cast irv17_cast_without_lidar_invalidation
#include "p17-vulkan-ray-backend.cpp"
#undef irv17_cast

extern "C" int irv17_cast(void* handle, const float* packed_rays, uint32_t ray_count,
                           float* distances, uint32_t* hits, uint32_t* instance_ids) {
    if (handle) {
        static_cast<P17Backend*>(handle)->lidarPatternValid = false;
    }
    return irv17_cast_without_lidar_invalidation(
        handle, packed_rays, ray_count, distances, hits, instance_ids);
}
