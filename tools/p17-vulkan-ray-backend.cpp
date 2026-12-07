#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <vector>

// Reuse the proven Vulkan device/pipeline/buffer implementation and the P16
// BLAS builder. P17 changes the scene model from "one BLAS per hit identity"
// to "one BLAS per geometry key + many identity-bearing TLAS instances".
#include "p16-vulkan-ray-backend.cpp"

namespace {
constexpr uint32_t kP17LidarMode = 0x80000000u;
constexpr uint32_t kP17MaxCustomIndex = 0x00ffffffu;

struct P17Instance {
    uint32_t objectId = 0;
    uint32_t geometryId = 0;
    uint8_t mask = 0xff;
    std::array<float, 12> transform{1,0,0,0, 0,1,0,0, 0,0,1,0};
};

struct P17Counters {
    uint32_t instanceRemovals = 0;
    uint64_t hostUploadBytes = 0;
    uint64_t hostReadbackBytes = 0;
    uint64_t lidarDispatches = 0;
    uint64_t lidarPatternUploads = 0;
};

struct P17Backend : PersistentBackend {
    std::map<uint32_t, P17Instance> p17Instances;
    P17Counters p17;
    bool lidarPatternValid = false;
    uint32_t lastAzimuthSamples = 0;
    float lastYawOffset = 0.0f;
    float lastMaxDistance = 0.0f;
    float lastTmin = 0.0f;
    std::vector<float> lastVerticalAngles;

    explicit P17Backend(const char* spirv) : PersistentBackend(spirv) {}

    void setGeometry17(uint32_t geometryId, const float* verts, uint32_t vertexCount,
                       const uint32_t* inds, uint32_t indexCount) {
        // Geometry ids are runtime-only cache keys. They never escape as hit
        // identity, but keeping them in the 24-bit range lets us reuse P16's
        // validated BLAS lifecycle implementation unchanged.
        setGeometry(geometryId, verts, vertexCount, inds, indexCount);
    }

    void setInstance17(uint32_t objectId, uint32_t geometryId,
                       const float* transform12, uint32_t mask) {
        if (!objectId || objectId > kP17MaxCustomIndex)
            throw std::runtime_error("P17 object id must be 1..0x00ffffff");
        if (!geometryId || meshes.find(geometryId) == meshes.end())
            throw std::runtime_error("P17 instance references unknown geometry id");
        if (!transform12) throw std::runtime_error("null P17 instance transform");
        if (mask > 0xffu) throw std::runtime_error("P17 instance mask must fit uint8");

        std::array<float, 12> next{};
        std::copy(transform12, transform12 + 12, next.begin());
        auto [it, inserted] = p17Instances.try_emplace(objectId);
        P17Instance& inst = it->second;
        const bool geometryChanged = !inserted && inst.geometryId != geometryId;
        const bool transformChanged = inserted || inst.transform != next;
        const bool maskChanged = inserted || inst.mask != uint8_t(mask);
        inst.objectId = objectId;
        inst.geometryId = geometryId;
        inst.transform = next;
        inst.mask = uint8_t(mask);
        if (inserted) {
            p16TlasDirty = true;
            p16TlasNeedsRebuild = true; // instance count changed
        } else if (geometryChanged || transformChanged || maskChanged) {
            p16TlasDirty = true;
            if (transformChanged) ++p16stats.transformUpdates;
        }
    }

    void removeInstance17(uint32_t objectId) {
        auto it = p17Instances.find(objectId);
        if (it == p17Instances.end()) return;
        p17Instances.erase(it);
        ++p17.instanceRemovals;
        p16TlasDirty = true;
        p16TlasNeedsRebuild = true; // instance count changed
        sceneReady = false;
    }

    void removeGeometry17(uint32_t geometryId) {
        for (const auto& [id, inst] : p17Instances) {
            (void)id;
            if (inst.geometryId == geometryId)
                throw std::runtime_error("cannot remove P17 geometry while instances reference it");
        }
        removeMesh(geometryId);
    }

    std::vector<VkAccelerationStructureInstanceKHR> makeInstances17() {
        std::vector<VkAccelerationStructureInstanceKHR> out;
        out.reserve(p17Instances.size());
        for (const auto& [objectId, logical] : p17Instances) {
            auto meshIt = meshes.find(logical.geometryId);
            if (meshIt == meshes.end() || !meshIt->second.blasReady || !meshIt->second.blas.address)
                throw std::runtime_error("P17 instance geometry BLAS not ready");
            VkAccelerationStructureInstanceKHR inst{};
            std::memcpy(inst.transform.matrix, logical.transform.data(), sizeof(float) * 12);
            inst.instanceCustomIndex = objectId;
            inst.mask = logical.mask;
            inst.instanceShaderBindingTableRecordOffset = 0;
            inst.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
            inst.accelerationStructureReference = meshIt->second.blas.address;
            out.push_back(inst);
        }
        return out;
    }

    uint32_t commit17() {
        if (p17Instances.empty()) {
            clearScene();
            p16TlasCount = 0;
            p16TlasDirty = false;
            p16TlasNeedsRebuild = true;
            p16stats.lastCommitMode = 0;
            return 0;
        }
        if (!p16TlasDirty && sceneReady) {
            p16stats.lastCommitMode = 0;
            return 0;
        }

        auto hostInstances = makeInstances17();
        const uint32_t instanceCount = uint32_t(hostInstances.size());
        const bool canUpdate = tlas.handle && !p16TlasNeedsRebuild &&
                               p16TlasCount == instanceCount &&
                               instances.size >= hostInstances.size() * sizeof(VkAccelerationStructureInstanceKHR);
        if (!canUpdate) {
            clearScene();
            const auto usage = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
                               VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
            instances = makeBuffer(hostInstances.size() * sizeof(VkAccelerationStructureInstanceKHR),
                                   usage, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                                   VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                   VK_MEMORY_PROPERTY_HOST_CACHED_BIT, true, true);
        }
        std::memcpy(instances.mapped, hostInstances.data(),
                    hostInstances.size() * sizeof(VkAccelerationStructureInstanceKHR));
        flush(instances);

        VkAccelerationStructureGeometryInstancesDataKHR instanceData{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR};
        instanceData.data.deviceAddress = address(instances.buffer);
        VkAccelerationStructureGeometryKHR geom{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
        geom.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
        geom.geometry.instances = instanceData;
        VkAccelerationStructureBuildGeometryInfoKHR build{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
        build.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
        build.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR |
                      VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
        build.geometryCount = 1;
        build.pGeometries = &geom;
        VkAccelerationStructureBuildSizesInfoKHR sizes{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
        getASSizes(device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                   &build, &instanceCount, &sizes);

        if (canUpdate) {
            build.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR;
            build.srcAccelerationStructure = tlas.handle;
            build.dstAccelerationStructure = tlas.handle;
        } else {
            tlas.storage = makeBuffer(
                sizes.accelerationStructureSize,
                VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
                VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                false, true);
            VkAccelerationStructureCreateInfoKHR create{
                VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
            create.buffer = tlas.storage.buffer;
            create.size = sizes.accelerationStructureSize;
            create.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
            check(createAS(device, &create, nullptr, &tlas.handle), "create P17 TLAS");
            const VkDeviceSize scratchBytes = std::max(sizes.buildScratchSize, sizes.updateScratchSize);
            tlasScratch = makeBuffer(
                std::max<VkDeviceSize>(scratchBytes, 256),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                false, true);
            build.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
            build.dstAccelerationStructure = tlas.handle;
        }
        build.scratchData.deviceAddress = address(tlasScratch.buffer);
        VkAccelerationStructureBuildRangeInfoKHR range{};
        range.primitiveCount = instanceCount;
        const VkAccelerationStructureBuildRangeInfoKHR* ranges[] = {&range};
        begin();
        hostToAsBarrier();
        cmdBuildAS(cmd, 1, &build, ranges);
        submit();
        VkAccelerationStructureDeviceAddressInfoKHR addr{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
        addr.accelerationStructure = tlas.handle;
        tlas.address = getASAddress(device, &addr);
        if (!tlas.address) throw std::runtime_error("zero P17 TLAS address");
        p16TlasCount = instanceCount;
        sceneReady = true;
        p16TlasDirty = false;
        p16TlasNeedsRebuild = false;
        if (canUpdate) {
            ++p16stats.tlasUpdates;
            p16stats.lastCommitMode = 2;
        } else {
            ++p16stats.tlasBuilds;
            p16stats.lastCommitMode = 1;
        }
        updateDescriptors();
        return p16stats.lastCommitMode;
    }

    void cast17(const float* packed, uint32_t count, float* distances,
                uint32_t* hits, uint32_t* ids) {
        castP16(packed, count, distances, hits, ids);
        p17.hostUploadBytes += uint64_t(count) * sizeof(RayInput);
        p17.hostReadbackBytes += uint64_t(count) * sizeof(RayResult);
    }

    static uint32_t floatBits(float value) {
        uint32_t bits = 0;
        std::memcpy(&bits, &value, sizeof(bits));
        return bits;
    }

    void lidar17(const float* origin3, uint32_t azimuthSamples,
                 const float* verticalAnglesRad, uint32_t verticalCount,
                 float yawOffsetRad, float maxDistance, float tmin,
                 float* distances, uint32_t* hits, uint32_t* ids) {
        if (!sceneReady) throw std::runtime_error("P17 scene not initialized");
        if (!origin3 || !verticalAnglesRad || !distances || !hits || !ids)
            throw std::runtime_error("null P17 LiDAR argument");
        if (!azimuthSamples || !verticalCount || !(maxDistance > 0.0f) || !(tmin >= 0.0f))
            throw std::runtime_error("invalid P17 LiDAR configuration");
        const uint64_t rayCount64 = uint64_t(azimuthSamples) * uint64_t(verticalCount);
        if (!rayCount64 || rayCount64 >= uint64_t(kP17LidarMode))
            throw std::runtime_error("P17 LiDAR ray count exceeds encoded dispatch range");
        const uint32_t rayCount = uint32_t(rayCount64);

        const uint32_t oldCapacity = capacity;
        ensureCapacity(rayCount);
        if (capacity != oldCapacity) lidarPatternValid = false;

        const bool samePattern = lidarPatternValid &&
            lastAzimuthSamples == azimuthSamples &&
            lastYawOffset == yawOffsetRad &&
            lastMaxDistance == maxDistance &&
            lastTmin == tmin &&
            lastVerticalAngles.size() == verticalCount &&
            std::equal(lastVerticalAngles.begin(), lastVerticalAngles.end(), verticalAnglesRad);

        if (!samePattern) {
            std::vector<uint32_t> words(8u + verticalCount, 0u);
            words[0] = floatBits(origin3[0]);
            words[1] = floatBits(origin3[1]);
            words[2] = floatBits(origin3[2]);
            words[3] = azimuthSamples;
            words[4] = verticalCount;
            words[5] = floatBits(yawOffsetRad);
            words[6] = floatBits(maxDistance);
            words[7] = floatBits(tmin);
            for (uint32_t i = 0; i < verticalCount; ++i)
                words[8u + i] = floatBits(verticalAnglesRad[i]);
            const size_t bytes = words.size() * sizeof(uint32_t);
            if (bytes > rays.size) throw std::runtime_error("P17 LiDAR config exceeds ray buffer");
            std::memcpy(rays.mapped, words.data(), bytes);
            p17.hostUploadBytes += bytes;
            ++p17.lidarPatternUploads;
            lastAzimuthSamples = azimuthSamples;
            lastYawOffset = yawOffsetRad;
            lastMaxDistance = maxDistance;
            lastTmin = tmin;
            lastVerticalAngles.assign(verticalAnglesRad, verticalAnglesRad + verticalCount);
            lidarPatternValid = true;
        } else {
            // Steady state only changes the sensor origin. The O(ray_count)
            // direction buffer remains resident/generated on GPU.
            std::memcpy(rays.mapped, origin3, 3 * sizeof(float));
            p17.hostUploadBytes += 3 * sizeof(float);
        }
        flush(rays);

        begin();
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_HOST_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                pipelineLayout, 0, 1, &descriptorSet, 0, nullptr);
        const uint32_t encoded = rayCount | kP17LidarMode;
        vkCmdPushConstants(cmd, pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                           0, 4, &encoded);
        vkCmdDispatch(cmd, (rayCount + kLocalSize - 1) / kLocalSize, 1, 1);
        submit();
        invalidate(results);
        const auto* rr = static_cast<const RayResult*>(results.mapped);
        for (uint32_t i = 0; i < rayCount; ++i) {
            hits[i] = rr[i].hit;
            ids[i] = rr[i].hit ? rr[i].instanceId : 0;
            float t = 0.0f;
            std::memcpy(&t, &rr[i].tBits, sizeof(float));
            distances[i] = rr[i].hit ? t : std::numeric_limits<float>::infinity();
        }
        p17.hostReadbackBytes += uint64_t(rayCount) * sizeof(RayResult);
        ++p17.lidarDispatches;
    }

    uint64_t geometryInputBytes() const {
        uint64_t total = 0;
        for (const auto& [id, mesh] : meshes) {
            (void)id;
            total += uint64_t(mesh.vertices.size) + uint64_t(mesh.indices.size);
        }
        return total;
    }

    uint64_t blasStorageBytes() const {
        uint64_t total = 0;
        for (const auto& [id, mesh] : meshes) {
            (void)id;
            total += uint64_t(mesh.blas.storage.size);
        }
        return total;
    }

    uint64_t blasScratchBytes() const {
        uint64_t total = 0;
        for (const auto& [id, mesh] : meshes) {
            (void)id;
            total += uint64_t(mesh.scratch.size);
        }
        return total;
    }
};
} // namespace

extern "C" {
struct Irv17Stats {
    uint32_t unique_geometry_count;
    uint32_t instance_count;
    uint32_t blas_builds;
    uint32_t blas_refits;
    uint32_t tlas_builds;
    uint32_t tlas_updates;
    uint32_t instance_removals;
    uint32_t transform_updates;
    uint32_t last_commit_mode;
    uint64_t geometry_input_bytes;
    uint64_t as_storage_bytes;
    uint64_t scratch_instance_bytes;
    uint64_t ray_io_buffer_bytes;
    uint64_t allocated_bytes;
    uint64_t host_upload_bytes;
    uint64_t host_readback_bytes;
    uint64_t lidar_dispatches;
    uint64_t lidar_pattern_uploads;
};

void* irv17_create(const char* spirv_path) {
    try { gLastError.clear(); return new P17Backend(spirv_path); }
    catch (const std::exception& e) { gLastError = e.what(); return nullptr; }
}

int irv17_set_geometry(void* handle, uint32_t geometry_id, const float* vertices,
                       uint32_t vertex_count, const uint32_t* indices, uint32_t index_count) {
    try {
        gLastError.clear();
        if (!handle) throw std::runtime_error("null P17 backend");
        static_cast<P17Backend*>(handle)->setGeometry17(
            geometry_id, vertices, vertex_count, indices, index_count);
        return 0;
    } catch (const std::exception& e) { gLastError = e.what(); return -1; }
}

int irv17_set_instance(void* handle, uint32_t object_id, uint32_t geometry_id,
                       const float* transform_3x4, uint32_t mask) {
    try {
        gLastError.clear();
        if (!handle) throw std::runtime_error("null P17 backend");
        static_cast<P17Backend*>(handle)->setInstance17(
            object_id, geometry_id, transform_3x4, mask);
        return 0;
    } catch (const std::exception& e) { gLastError = e.what(); return -1; }
}

int irv17_remove_instance(void* handle, uint32_t object_id) {
    try {
        gLastError.clear();
        if (!handle) throw std::runtime_error("null P17 backend");
        static_cast<P17Backend*>(handle)->removeInstance17(object_id);
        return 0;
    } catch (const std::exception& e) { gLastError = e.what(); return -1; }
}

int irv17_remove_geometry(void* handle, uint32_t geometry_id) {
    try {
        gLastError.clear();
        if (!handle) throw std::runtime_error("null P17 backend");
        static_cast<P17Backend*>(handle)->removeGeometry17(geometry_id);
        return 0;
    } catch (const std::exception& e) { gLastError = e.what(); return -1; }
}

int irv17_commit(void* handle, uint32_t* mode) {
    try {
        gLastError.clear();
        if (!handle) throw std::runtime_error("null P17 backend");
        uint32_t value = static_cast<P17Backend*>(handle)->commit17();
        if (mode) *mode = value;
        return 0;
    } catch (const std::exception& e) { gLastError = e.what(); return -1; }
}

int irv17_cast(void* handle, const float* packed_rays, uint32_t ray_count,
               float* distances, uint32_t* hits, uint32_t* instance_ids) {
    try {
        gLastError.clear();
        if (!handle) throw std::runtime_error("null P17 backend");
        static_cast<P17Backend*>(handle)->cast17(
            packed_rays, ray_count, distances, hits, instance_ids);
        return 0;
    } catch (const std::exception& e) { gLastError = e.what(); return -1; }
}

int irv17_lidar(void* handle, const float* origin3, uint32_t azimuth_samples,
                const float* vertical_angles_rad, uint32_t vertical_count,
                float yaw_offset_rad, float max_distance, float tmin,
                float* distances, uint32_t* hits, uint32_t* instance_ids) {
    try {
        gLastError.clear();
        if (!handle) throw std::runtime_error("null P17 backend");
        static_cast<P17Backend*>(handle)->lidar17(
            origin3, azimuth_samples, vertical_angles_rad, vertical_count,
            yaw_offset_rad, max_distance, tmin, distances, hits, instance_ids);
        return 0;
    } catch (const std::exception& e) { gLastError = e.what(); return -1; }
}

int irv17_get_stats(void* handle, Irv17Stats* out) {
    try {
        gLastError.clear();
        if (!handle || !out) throw std::runtime_error("null P17 stats argument");
        auto* b = static_cast<P17Backend*>(handle);
        const uint64_t geometryInputs = b->geometryInputBytes();
        const uint64_t blasStorage = b->blasStorageBytes();
        const uint64_t blasScratch = b->blasScratchBytes();
        const uint64_t tlasStorage = uint64_t(b->tlas.storage.size);
        const uint64_t tlasScratch = uint64_t(b->tlasScratch.size);
        const uint64_t instanceBytes = uint64_t(b->instances.size);
        const uint64_t rayIo = uint64_t(b->rays.size) + uint64_t(b->results.size);
        const uint64_t asStorage = blasStorage + tlasStorage;
        const uint64_t scratchInstance = blasScratch + tlasScratch + instanceBytes;
        const uint64_t allocated = geometryInputs + asStorage + scratchInstance + rayIo;
        *out = {
            uint32_t(b->meshes.size()),
            uint32_t(b->p17Instances.size()),
            b->p16stats.blasBuilds,
            b->p16stats.blasRefits,
            b->p16stats.tlasBuilds,
            b->p16stats.tlasUpdates,
            b->p17.instanceRemovals,
            b->p16stats.transformUpdates,
            b->p16stats.lastCommitMode,
            geometryInputs,
            asStorage,
            scratchInstance,
            rayIo,
            allocated,
            b->p17.hostUploadBytes,
            b->p17.hostReadbackBytes,
            b->p17.lidarDispatches,
            b->p17.lidarPatternUploads,
        };
        return 0;
    } catch (const std::exception& e) { gLastError = e.what(); return -1; }
}

const char* irv17_last_error() { return gLastError.c_str(); }
void irv17_destroy(void* handle) { delete static_cast<P17Backend*>(handle); }
}
