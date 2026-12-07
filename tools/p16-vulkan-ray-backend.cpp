#include <array>
#include <map>
#include <vector>

// Reuse the already-proven P15 Vulkan device, buffer, command, descriptor, and
// ray-query pipeline implementation in the same translation unit.  P16 adds a
// persistent per-prim AS lifecycle on top instead of duplicating that plumbing.
#include "p15-vulkan-ray-backend.cpp"

namespace {
constexpr uint32_t kP16MaxCustomIndex = 0x00ffffffu;

struct P16Mesh {
    uint32_t id = 0;
    Buffer vertices;
    Buffer indices;
    Buffer scratch;
    AS blas;
    uint32_t vertexCount = 0;
    uint32_t indexCount = 0;
    std::vector<uint32_t> topology;
    std::array<float, 12> transform{1,0,0,0, 0,1,0,0, 0,0,1,0};
    bool blasReady = false;
};

struct P16Stats {
    uint32_t meshCount = 0;
    uint32_t blasBuilds = 0;
    uint32_t blasRefits = 0;
    uint32_t tlasBuilds = 0;
    uint32_t tlasUpdates = 0;
    uint32_t removals = 0;
    uint32_t transformUpdates = 0;
    uint32_t lastCommitMode = 0; // 0=no-op, 1=BUILD, 2=UPDATE
};

struct PersistentBackend : Backend {
    std::map<uint32_t, P16Mesh> meshes;
    P16Stats p16stats;
    uint32_t p16TlasCount = 0;
    bool p16TlasDirty = true;
    bool p16TlasNeedsRebuild = true;

    explicit PersistentBackend(const char* spirv) : Backend(spirv) {}

    ~PersistentBackend() {
        if (device) vkDeviceWaitIdle(device);
        for (auto& [id, mesh] : meshes) {
            (void)id;
            destroyP16Mesh(mesh);
        }
        meshes.clear();
        // Base cleanup owns the shared TLAS/ray/pipeline resources.
        clearScene();
    }

    void hostToAsBarrier() {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                           VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_HOST_BIT,
                             VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    VkAccelerationStructureGeometryKHR triangleGeometry(const P16Mesh& mesh) {
        VkAccelerationStructureGeometryTrianglesDataKHR tri{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR};
        tri.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
        tri.vertexData.deviceAddress = address(mesh.vertices.buffer);
        tri.vertexStride = 3 * sizeof(float);
        tri.maxVertex = mesh.vertexCount - 1;
        tri.indexType = VK_INDEX_TYPE_UINT32;
        tri.indexData.deviceAddress = address(mesh.indices.buffer);
        VkAccelerationStructureGeometryKHR geom{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
        geom.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
        geom.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
        geom.geometry.triangles = tri;
        return geom;
    }

    void destroyP16Mesh(P16Mesh& mesh) {
        freeBuffer(mesh.scratch);
        destroyAs(mesh.blas);
        freeBuffer(mesh.indices);
        freeBuffer(mesh.vertices);
        mesh.vertexCount = 0;
        mesh.indexCount = 0;
        mesh.topology.clear();
        mesh.blasReady = false;
    }

    void rebuildBlas(P16Mesh& mesh, const float* verts, uint32_t vertexCount,
                     const uint32_t* inds, uint32_t indexCount) {
        auto keepTransform = mesh.transform;
        destroyP16Mesh(mesh);
        mesh.transform = keepTransform;
        const auto usage = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
                           VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        mesh.vertexCount = vertexCount;
        mesh.indexCount = indexCount;
        mesh.topology.assign(inds, inds + indexCount);
        mesh.vertices = makeBuffer(VkDeviceSize(vertexCount) * 3 * sizeof(float), usage,
                                   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                                   VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                   VK_MEMORY_PROPERTY_HOST_CACHED_BIT, true, true);
        mesh.indices = makeBuffer(VkDeviceSize(indexCount) * sizeof(uint32_t), usage,
                                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                                  VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                  VK_MEMORY_PROPERTY_HOST_CACHED_BIT, true, true);
        std::memcpy(mesh.vertices.mapped, verts, mesh.vertices.size);
        std::memcpy(mesh.indices.mapped, inds, mesh.indices.size);
        flush(mesh.vertices);
        flush(mesh.indices);

        auto geom = triangleGeometry(mesh);
        uint32_t primitiveCount = indexCount / 3;
        VkAccelerationStructureBuildGeometryInfoKHR build{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
        build.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
        build.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR |
                      VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
        build.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
        build.geometryCount = 1;
        build.pGeometries = &geom;
        VkAccelerationStructureBuildSizesInfoKHR sizes{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
        getASSizes(device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                   &build, &primitiveCount, &sizes);
        mesh.blas.storage = makeBuffer(
            sizes.accelerationStructureSize,
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
            VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            false, true);
        VkAccelerationStructureCreateInfoKHR create{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
        create.buffer = mesh.blas.storage.buffer;
        create.size = sizes.accelerationStructureSize;
        create.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
        check(createAS(device, &create, nullptr, &mesh.blas.handle), "create P16 BLAS");
        const VkDeviceSize scratchBytes = std::max(sizes.buildScratchSize, sizes.updateScratchSize);
        mesh.scratch = makeBuffer(
            std::max<VkDeviceSize>(scratchBytes, 256),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            false, true);
        build.dstAccelerationStructure = mesh.blas.handle;
        build.scratchData.deviceAddress = address(mesh.scratch.buffer);
        VkAccelerationStructureBuildRangeInfoKHR range{};
        range.primitiveCount = primitiveCount;
        const VkAccelerationStructureBuildRangeInfoKHR* ranges[] = {&range};
        begin();
        hostToAsBarrier();
        cmdBuildAS(cmd, 1, &build, ranges);
        submit();
        VkAccelerationStructureDeviceAddressInfoKHR addr{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
        addr.accelerationStructure = mesh.blas.handle;
        mesh.blas.address = getASAddress(device, &addr);
        if (!mesh.blas.address) throw std::runtime_error("zero P16 BLAS address");
        mesh.blasReady = true;
        ++p16stats.blasBuilds;
        p16TlasDirty = true;
        // Topology/size changes are the bounded rebuild fallback.  Same topology
        // geometry changes take the refit path below and preserve the BLAS address.
        p16TlasNeedsRebuild = true;
    }

    void refitBlas(P16Mesh& mesh, const float* verts) {
        std::memcpy(mesh.vertices.mapped, verts, mesh.vertices.size);
        flush(mesh.vertices);
        auto geom = triangleGeometry(mesh);
        uint32_t primitiveCount = mesh.indexCount / 3;
        VkAccelerationStructureBuildGeometryInfoKHR build{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
        build.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
        build.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR |
                      VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
        build.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR;
        build.srcAccelerationStructure = mesh.blas.handle;
        build.dstAccelerationStructure = mesh.blas.handle;
        build.geometryCount = 1;
        build.pGeometries = &geom;
        build.scratchData.deviceAddress = address(mesh.scratch.buffer);
        VkAccelerationStructureBuildRangeInfoKHR range{};
        range.primitiveCount = primitiveCount;
        const VkAccelerationStructureBuildRangeInfoKHR* ranges[] = {&range};
        begin();
        hostToAsBarrier();
        cmdBuildAS(cmd, 1, &build, ranges);
        submit();
        ++p16stats.blasRefits;
        p16TlasDirty = true;
    }

    void setGeometry(uint32_t id, const float* verts, uint32_t vertexCount,
                     const uint32_t* inds, uint32_t indexCount) {
        if (!id || id > kP16MaxCustomIndex)
            throw std::runtime_error("P16 object id must be 1..0x00ffffff");
        if (!verts || !inds || vertexCount < 3 || indexCount < 3 || indexCount % 3)
            throw std::runtime_error("invalid P16 per-prim geometry");
        for (uint32_t i = 0; i < indexCount; ++i)
            if (inds[i] >= vertexCount) throw std::runtime_error("P16 triangle index out of range");

        auto [it, inserted] = meshes.try_emplace(id);
        P16Mesh& mesh = it->second;
        mesh.id = id;
        const bool sameTopology = !inserted && mesh.blasReady &&
            mesh.vertexCount == vertexCount && mesh.indexCount == indexCount &&
            std::equal(mesh.topology.begin(), mesh.topology.end(), inds);
        if (sameTopology) refitBlas(mesh, verts);
        else rebuildBlas(mesh, verts, vertexCount, inds, indexCount);
        p16stats.meshCount = uint32_t(meshes.size());
    }

    void setTransform(uint32_t id, const float* transform12) {
        auto it = meshes.find(id);
        if (it == meshes.end()) throw std::runtime_error("P16 transform references unknown object id");
        if (!transform12) throw std::runtime_error("null P16 transform");
        std::array<float, 12> next{};
        std::copy(transform12, transform12 + 12, next.begin());
        if (next != it->second.transform) {
            it->second.transform = next;
            ++p16stats.transformUpdates;
            p16TlasDirty = true;
        }
    }

    void removeMesh(uint32_t id) {
        auto it = meshes.find(id);
        if (it == meshes.end()) return;
        destroyP16Mesh(it->second);
        meshes.erase(it);
        ++p16stats.removals;
        p16stats.meshCount = uint32_t(meshes.size());
        p16TlasDirty = true;
        p16TlasNeedsRebuild = true;
        sceneReady = false;
    }

    std::vector<VkAccelerationStructureInstanceKHR> makeInstances() {
        std::vector<VkAccelerationStructureInstanceKHR> out;
        out.reserve(meshes.size());
        for (const auto& [id, mesh] : meshes) {
            if (!mesh.blasReady || !mesh.blas.address)
                throw std::runtime_error("P16 mesh BLAS not ready");
            VkAccelerationStructureInstanceKHR inst{};
            std::memcpy(inst.transform.matrix, mesh.transform.data(), sizeof(float) * 12);
            inst.instanceCustomIndex = id;
            inst.mask = 0xff;
            inst.instanceShaderBindingTableRecordOffset = 0;
            inst.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
            inst.accelerationStructureReference = mesh.blas.address;
            out.push_back(inst);
        }
        return out;
    }

    uint32_t commitP16() {
        if (meshes.empty()) {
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

        auto hostInstances = makeInstances();
        const uint32_t instanceCount = uint32_t(hostInstances.size());
        const bool canUpdate = tlas.handle && !p16TlasNeedsRebuild &&
                               p16TlasCount == instanceCount &&
                               instances.size >= hostInstances.size() * sizeof(VkAccelerationStructureInstanceKHR);
        if (!canUpdate) {
            // clearScene only touches the shared TLAS/instance buffers and the
            // unused P15 single-BLAS fields; per-prim P16 BLAS records live on.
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
            check(createAS(device, &create, nullptr, &tlas.handle), "create P16 TLAS");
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
        if (!tlas.address) throw std::runtime_error("zero P16 TLAS address");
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

    void castP16(const float* packed, uint32_t count, float* distances,
                 uint32_t* hits, uint32_t* instanceIds) {
        if (!sceneReady) throw std::runtime_error("P16 scene not initialized");
        if (!packed || !distances || !hits || !instanceIds || !count)
            throw std::runtime_error("invalid P16 ray batch");
        ensureCapacity(count);
        std::memcpy(rays.mapped, packed, VkDeviceSize(count) * sizeof(RayInput));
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
        vkCmdPushConstants(cmd, pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &count);
        vkCmdDispatch(cmd, (count + kLocalSize - 1) / kLocalSize, 1, 1);
        submit();
        invalidate(results);
        const auto* rr = static_cast<const RayResult*>(results.mapped);
        for (uint32_t i = 0; i < count; ++i) {
            hits[i] = rr[i].hit;
            instanceIds[i] = rr[i].hit ? rr[i].instanceId : 0;
            float t = 0.0f;
            std::memcpy(&t, &rr[i].tBits, sizeof(float));
            distances[i] = rr[i].hit ? t : std::numeric_limits<float>::infinity();
        }
    }
};
} // namespace

extern "C" {
struct Irv16Stats {
    uint32_t mesh_count;
    uint32_t blas_builds;
    uint32_t blas_refits;
    uint32_t tlas_builds;
    uint32_t tlas_updates;
    uint32_t removals;
    uint32_t transform_updates;
    uint32_t last_commit_mode;
};

void* irv16_create(const char* spirv_path) {
    try { gLastError.clear(); return new PersistentBackend(spirv_path); }
    catch (const std::exception& e) { gLastError = e.what(); return nullptr; }
}

int irv16_set_geometry(void* handle, uint32_t object_id, const float* vertices,
                       uint32_t vertex_count, const uint32_t* indices, uint32_t index_count) {
    try {
        gLastError.clear();
        if (!handle) throw std::runtime_error("null P16 backend");
        static_cast<PersistentBackend*>(handle)->setGeometry(
            object_id, vertices, vertex_count, indices, index_count);
        return 0;
    } catch (const std::exception& e) { gLastError = e.what(); return -1; }
}

int irv16_set_transform(void* handle, uint32_t object_id, const float* transform_3x4) {
    try {
        gLastError.clear();
        if (!handle) throw std::runtime_error("null P16 backend");
        static_cast<PersistentBackend*>(handle)->setTransform(object_id, transform_3x4);
        return 0;
    } catch (const std::exception& e) { gLastError = e.what(); return -1; }
}

int irv16_remove(void* handle, uint32_t object_id) {
    try {
        gLastError.clear();
        if (!handle) throw std::runtime_error("null P16 backend");
        static_cast<PersistentBackend*>(handle)->removeMesh(object_id);
        return 0;
    } catch (const std::exception& e) { gLastError = e.what(); return -1; }
}

int irv16_commit(void* handle, uint32_t* mode) {
    try {
        gLastError.clear();
        if (!handle) throw std::runtime_error("null P16 backend");
        uint32_t value = static_cast<PersistentBackend*>(handle)->commitP16();
        if (mode) *mode = value;
        return 0;
    } catch (const std::exception& e) { gLastError = e.what(); return -1; }
}

int irv16_cast(void* handle, const float* packed_rays, uint32_t ray_count,
               float* distances, uint32_t* hits, uint32_t* instance_ids) {
    try {
        gLastError.clear();
        if (!handle) throw std::runtime_error("null P16 backend");
        static_cast<PersistentBackend*>(handle)->castP16(
            packed_rays, ray_count, distances, hits, instance_ids);
        return 0;
    } catch (const std::exception& e) { gLastError = e.what(); return -1; }
}

int irv16_get_stats(void* handle, Irv16Stats* out) {
    try {
        gLastError.clear();
        if (!handle || !out) throw std::runtime_error("null P16 stats argument");
        const P16Stats& s = static_cast<PersistentBackend*>(handle)->p16stats;
        *out = {s.meshCount, s.blasBuilds, s.blasRefits, s.tlasBuilds,
                s.tlasUpdates, s.removals, s.transformUpdates, s.lastCommitMode};
        return 0;
    } catch (const std::exception& e) { gLastError = e.what(); return -1; }
}

const char* irv16_last_error() { return gLastError.c_str(); }
void irv16_destroy(void* handle) { delete static_cast<PersistentBackend*>(handle); }
}
