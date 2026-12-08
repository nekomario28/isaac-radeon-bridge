// Copyright 2026 isaac-radeon-bridge contributors
// SPDX-License-Identifier: Apache-2.0
//
// Vulkan VK_KHR_ray_query progressive Monte Carlo Path Tracer engine
// for AMD Radeon GPUs (RDNA2 / RDNA3 / RDNA3.5 / RDNA4).

#pragma once

#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace radeon_pt {

struct alignas(16) GpuInstanceData {
    uint32_t indexOffset = 0;
    uint32_t vertexOffset = 0;
    uint32_t materialId = 0;
    uint32_t flags = 0;
    float normalRow0[4] = {1, 0, 0, 0};
    float normalRow1[4] = {0, 1, 0, 0};
    float normalRow2[4] = {0, 0, 1, 0};
};
static_assert(sizeof(GpuInstanceData) == 64);

struct alignas(16) GpuMaterialData {
    float albedoMetallic[4] = {0.72f, 0.72f, 0.72f, 0.0f};
    float roughnessIorTrans[4] = {0.45f, 1.5f, 0.0f, 0.0f};
    float emissiveStrength[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float glassTintPad[4] = {0.95f, 0.99f, 0.98f, 1.0f};
};
static_assert(sizeof(GpuMaterialData) == 64);

struct alignas(16) GpuLightData {
    float posDirType[4] = {0.4f, 0.6f, 0.7f, 0.0f}; // w: 0=Distant,1=Sphere,2=Rect,3=Disk,4=Dome
    float colorIntensity[4] = {1.0f, 0.98f, 0.95f, 2.5f};
    float sizeParams[4] = {0.02f, 1.0f, 0.0f, 1.0f}; // x=radius/sinAngle/w, y=h, w=enabled
    float rightVec[4] = {1.0f, 0.0f, 0.0f, 0.0f};
    float upVec[4] = {0.0f, 1.0f, 0.0f, 0.0f};
};
static_assert(sizeof(GpuLightData) == 80);

struct alignas(16) GpuCameraParams {
    float invView[16]{};
    float invProj[16]{};
    float viewProj[16]{};
    uint32_t dims[4]{};     // w, h, frameIndex, sppPerFrame
    uint32_t counts[4]{};   // numLights, maxBounces, flipY, flags (bit0 = zUp)
    float envParams[4]{};   // domeRgb, exposure
};
static_assert(sizeof(GpuCameraParams) == 240);

struct MeshInput {
    std::vector<float> positions; // xyz packed (3 * numVerts)
    std::vector<float> normals;   // xyz packed (optional; auto-computed if empty)
    std::vector<uint32_t> indices;
    uint32_t materialId = 0;
    float transform[12] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0}; // row-major 3x4
};

struct RenderStats {
    double lastRenderMs = 0.0;
    double mraysPerSec = 0.0;
    uint32_t accumulatedSamples = 0;
    uint32_t meshCount = 0;
    uint32_t triangleCount = 0;
    std::string deviceName;
};

class PathTracerEngine {
public:
    explicit PathTracerEngine(const std::string& spirvPath) { init(spirvPath); }
    ~PathTracerEngine() { cleanup(); }

    PathTracerEngine(const PathTracerEngine&) = delete;
    PathTracerEngine& operator=(const PathTracerEngine&) = delete;

    const std::string& deviceName() const { return deviceName_; }
    const RenderStats& stats() const { return stats_; }

    void uploadScene(
        const std::vector<MeshInput>& meshes,
        const std::vector<GpuMaterialData>& materials,
        const std::vector<GpuLightData>& lights,
        const std::array<float, 3>& domeTint = {0.85f, 0.90f, 1.0f}) {
        vkDeviceWaitIdle(device_);
        clearScene();

        domeTint_ = domeTint;

        std::vector<GpuMaterialData> mats = materials;
        if (mats.empty()) {
            mats.push_back(GpuMaterialData{});
        }
        std::vector<GpuLightData> lts = lights;
        if (lts.empty()) {
            GpuLightData defSun{};
            defSun.posDirType[0] = 0.45f;
            defSun.posDirType[1] = 0.55f;
            defSun.posDirType[2] = 0.70f;
            defSun.posDirType[3] = 0.0f;
            defSun.colorIntensity[0] = 1.0f;
            defSun.colorIntensity[1] = 0.96f;
            defSun.colorIntensity[2] = 0.90f;
            defSun.colorIntensity[3] = 3.0f;
            defSun.sizeParams[0] = 0.03f;
            defSun.sizeParams[3] = 1.0f;
            lts.push_back(defSun);
        }
        if (lts.size() > 64) lts.resize(64);
        lightCount_ = static_cast<uint32_t>(lts.size());

        // Pack all vertices/normals/indices into global SSBOs and build one BLAS per mesh.
        std::vector<float> allVerts4;
        std::vector<float> allNorms4;
        std::vector<uint32_t> allIndices;
        std::vector<GpuInstanceData> instInfos;
        std::vector<VkAccelerationStructureInstanceKHR> vkInstances;

        uint32_t totalTris = 0;
        for (const auto& m : meshes) {
            const uint32_t origVCount = static_cast<uint32_t>(m.positions.size() / 3);
            const uint32_t origICount = static_cast<uint32_t>(m.indices.size());
            if (origVCount < 3 || origICount < 3 || (origICount % 3) != 0) continue;

            // Compute crease-aware normals (41 deg threshold) when authored vertex normals are absent:
            // curved surfaces (spheres/cylinder sides) stay silky smooth while sharp 90-deg edges
            // (USD Cubes, walls, cylinder caps, CAD brackets) stay razor-flat with zero reflection warping.
            std::vector<float> finalPos;
            std::vector<float> finalNorms;
            std::vector<uint32_t> finalIdx;

            if (m.normals.size() == m.positions.size()) {
                finalPos = m.positions;
                finalNorms = m.normals;
                finalIdx = m.indices;
            } else {
                std::vector<float> avgN(origVCount * 3, 0.0f);
                const uint32_t triCount = origICount / 3;
                std::vector<std::array<float, 3>> faceN(triCount, {0.0f, 0.0f, 1.0f});
                for (uint32_t ti = 0; ti < triCount; ++ti) {
                    const uint32_t a = m.indices[ti * 3 + 0];
                    const uint32_t b = m.indices[ti * 3 + 1];
                    const uint32_t c = m.indices[ti * 3 + 2];
                    if (a >= origVCount || b >= origVCount || c >= origVCount) continue;
                    const float ax = m.positions[a * 3 + 0], ay = m.positions[a * 3 + 1], az = m.positions[a * 3 + 2];
                    const float bx = m.positions[b * 3 + 0], by = m.positions[b * 3 + 1], bz = m.positions[b * 3 + 2];
                    const float cx = m.positions[c * 3 + 0], cy = m.positions[c * 3 + 1], cz = m.positions[c * 3 + 2];
                    const float e1x = bx - ax, e1y = by - ay, e1z = bz - az;
                    const float e2x = cx - ax, e2y = cy - ay, e2z = cz - az;
                    const float nx = e1y * e2z - e1z * e2y;
                    const float ny = e1z * e2x - e1x * e2z;
                    const float nz = e1x * e2y - e1y * e2x;
                    const float len = std::sqrt(nx * nx + ny * ny + nz * nz);
                    if (len > 1e-9f) {
                        faceN[ti] = {nx / len, ny / len, nz / len};
                    }
                    for (uint32_t vi : {a, b, c}) {
                        avgN[vi * 3 + 0] += nx;
                        avgN[vi * 3 + 1] += ny;
                        avgN[vi * 3 + 2] += nz;
                    }
                }
                for (uint32_t v = 0; v < origVCount; ++v) {
                    float& nx = avgN[v * 3 + 0];
                    float& ny = avgN[v * 3 + 1];
                    float& nz = avgN[v * 3 + 2];
                    const float len = std::sqrt(nx * nx + ny * ny + nz * nz);
                    if (len > 1e-8f) { nx /= len; ny /= len; nz /= len; }
                    else { nx = 0.0f; ny = 0.0f; nz = 1.0f; }
                }

                bool hasSharpCrease = false;
                for (uint32_t ti = 0; ti < triCount && !hasSharpCrease; ++ti) {
                    const auto& fn = faceN[ti];
                    for (uint32_t k = 0; k < 3; ++k) {
                        const uint32_t vi = m.indices[ti * 3 + k];
                        if (vi >= origVCount) continue;
                        const float d = fn[0] * avgN[vi * 3 + 0] + fn[1] * avgN[vi * 3 + 1] + fn[2] * avgN[vi * 3 + 2];
                        if (d < 0.75f) {
                            hasSharpCrease = true;
                            break;
                        }
                    }
                }

                if (!hasSharpCrease) {
                    finalPos = m.positions;
                    finalNorms = std::move(avgN);
                    finalIdx = m.indices;
                } else {
                    finalPos.reserve(triCount * 9);
                    finalNorms.reserve(triCount * 9);
                    finalIdx.reserve(triCount * 3);
                    for (uint32_t ti = 0; ti < triCount; ++ti) {
                        const auto& fn = faceN[ti];
                        for (uint32_t k = 0; k < 3; ++k) {
                            const uint32_t vi = m.indices[ti * 3 + k];
                            if (vi >= origVCount) continue;
                            finalPos.push_back(m.positions[vi * 3 + 0]);
                            finalPos.push_back(m.positions[vi * 3 + 1]);
                            finalPos.push_back(m.positions[vi * 3 + 2]);
                            const float ax = avgN[vi * 3 + 0], ay = avgN[vi * 3 + 1], az = avgN[vi * 3 + 2];
                            const float d = fn[0] * ax + fn[1] * ay + fn[2] * az;
                            if (d >= 0.75f) {
                                finalNorms.push_back(ax);
                                finalNorms.push_back(ay);
                                finalNorms.push_back(az);
                            } else {
                                finalNorms.push_back(fn[0]);
                                finalNorms.push_back(fn[1]);
                                finalNorms.push_back(fn[2]);
                            }
                            finalIdx.push_back(static_cast<uint32_t>(finalIdx.size()));
                        }
                    }
                }
            }

            const uint32_t vCount = static_cast<uint32_t>(finalPos.size() / 3);
            const uint32_t iCount = static_cast<uint32_t>(finalIdx.size());
            if (vCount < 3 || iCount < 3 || (iCount % 3) != 0) continue;

            const uint32_t vertexOffset = static_cast<uint32_t>(allVerts4.size() / 4);
            const uint32_t indexOffset = static_cast<uint32_t>(allIndices.size());

            allVerts4.reserve(allVerts4.size() + vCount * 4);
            allNorms4.reserve(allNorms4.size() + vCount * 4);
            for (uint32_t v = 0; v < vCount; ++v) {
                allVerts4.push_back(finalPos[v * 3 + 0]);
                allVerts4.push_back(finalPos[v * 3 + 1]);
                allVerts4.push_back(finalPos[v * 3 + 2]);
                allVerts4.push_back(1.0f);

                allNorms4.push_back(finalNorms[v * 3 + 0]);
                allNorms4.push_back(finalNorms[v * 3 + 1]);
                allNorms4.push_back(finalNorms[v * 3 + 2]);
                allNorms4.push_back(0.0f);
            }
            allIndices.insert(allIndices.end(), finalIdx.begin(), finalIdx.end());

            // Build BLAS for this mesh
            BlasEntry blasEntry = buildBlas(finalPos.data(), vCount, finalIdx.data(), iCount);
            const uint32_t instId = static_cast<uint32_t>(instInfos.size());

            GpuInstanceData info{};
            info.indexOffset = indexOffset;
            info.vertexOffset = vertexOffset;
            info.materialId = std::min<uint32_t>(m.materialId, static_cast<uint32_t>(mats.size() - 1));
            info.flags = 0;
            computeNormalMatrix3x3(m.transform, info.normalRow0, info.normalRow1, info.normalRow2);
            instInfos.push_back(info);

            VkAccelerationStructureInstanceKHR vkInst{};
            std::memcpy(vkInst.transform.matrix, m.transform, sizeof(float) * 12);
            vkInst.instanceCustomIndex = instId & 0x00FFFFFFu;
            vkInst.mask = 0xFF;
            vkInst.instanceShaderBindingTableRecordOffset = 0;
            vkInst.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
            vkInst.accelerationStructureReference = blasEntry.as.address;
            vkInstances.push_back(vkInst);

            blases_.push_back(std::move(blasEntry));
            totalTris += iCount / 3;
        }

        // If scene is empty, add a tiny hidden degenerate triangle so TLAS is valid
        if (vkInstances.empty()) {
            const float dummyV[9] = {0, 0, -1e6f, 0.001f, 0, -1e6f, 0, 0.001f, -1e6f};
            const uint32_t dummyI[3] = {0, 1, 2};
            for (int v = 0; v < 3; ++v) {
                allVerts4.insert(allVerts4.end(), {dummyV[v * 3], dummyV[v * 3 + 1], dummyV[v * 3 + 2], 1.0f});
                allNorms4.insert(allNorms4.end(), {0.0f, 0.0f, 1.0f, 0.0f});
            }
            allIndices.insert(allIndices.end(), {0, 1, 2});
            BlasEntry b = buildBlas(dummyV, 3, dummyI, 3);
            GpuInstanceData info{};
            instInfos.push_back(info);
            VkAccelerationStructureInstanceKHR vkInst{};
            vkInst.transform.matrix[0][0] = 1.0f;
            vkInst.transform.matrix[1][1] = 1.0f;
            vkInst.transform.matrix[2][2] = 1.0f;
            vkInst.instanceCustomIndex = 0;
            vkInst.mask = 0x01;
            vkInst.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
            vkInst.accelerationStructureReference = b.as.address;
            vkInstances.push_back(vkInst);
            blases_.push_back(std::move(b));
        }

        buildTlas(vkInstances);

        // Upload SSBOs
        verticesBuf_ = makeUploadSsbo(allVerts4.data(), allVerts4.size() * sizeof(float));
        normalsBuf_ = makeUploadSsbo(allNorms4.data(), allNorms4.size() * sizeof(float));
        indicesBuf_ = makeUploadSsbo(allIndices.data(), allIndices.size() * sizeof(uint32_t));
        instancesBuf_ = makeUploadSsbo(instInfos.data(), instInfos.size() * sizeof(GpuInstanceData));
        materialsBuf_ = makeUploadSsbo(mats.data(), mats.size() * sizeof(GpuMaterialData));
        lightsBuf_ = makeUploadSsbo(lts.data(), lts.size() * sizeof(GpuLightData));

        sceneReady_ = true;
        frameIndex_ = 0;
        stats_.meshCount = static_cast<uint32_t>(meshes.size());
        stats_.triangleCount = totalTris;
        stats_.accumulatedSamples = 0;

        if (width_ > 0 && height_ > 0) {
            updateDescriptors();
        }
    }

    void resetAccumulation() {
        frameIndex_ = 0;
        stats_.accumulatedSamples = 0;
    }

    // Render one progressive pass (sppPerFrame samples per pixel) and read back RGBA8 + optional Depth
    void renderPass(
        uint32_t width,
        uint32_t height,
        const float invView16[16],
        const float invProj16[16],
        const float viewProj16[16],
        uint32_t sppPerFrame,
        uint32_t maxBounces,
        bool flipY,
        bool zUp,
        float exposure,
        uint8_t* outRgba8,
        float* outDepth = nullptr) {
        if (!sceneReady_ || width == 0 || height == 0) return;

        ensureRenderTargets(width, height);

        GpuCameraParams cam{};
        std::memcpy(cam.invView, invView16, sizeof(cam.invView));
        std::memcpy(cam.invProj, invProj16, sizeof(cam.invProj));
        std::memcpy(cam.viewProj, viewProj16, sizeof(cam.viewProj));
        cam.dims[0] = width;
        cam.dims[1] = height;
        cam.dims[2] = frameIndex_;
        cam.dims[3] = std::max<uint32_t>(sppPerFrame, 1u);
        cam.counts[0] = lightCount_;
        cam.counts[1] = std::clamp<uint32_t>(maxBounces, 1u, 10u);
        cam.counts[2] = flipY ? 1u : 0u;
        cam.counts[3] = zUp ? 1u : 0u;
        cam.envParams[0] = domeTint_[0];
        cam.envParams[1] = domeTint_[1];
        cam.envParams[2] = domeTint_[2];
        cam.envParams[3] = exposure;

        std::memcpy(camUbo_.mapped, &cam, sizeof(cam));
        flush(camUbo_);

        const auto t0 = std::chrono::steady_clock::now();

        beginCmd();
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(
            cmd_,
            VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0, 1, &mb, 0, nullptr, 0, nullptr);

        vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_);
        vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineLayout_, 0, 1, &descriptorSet_, 0, nullptr);
        vkCmdDispatch(cmd_, (width + 7u) / 8u, (height + 7u) / 8u, 1u);

        VkMemoryBarrier mbOut{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mbOut.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mbOut.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(
            cmd_,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_HOST_BIT,
            0, 1, &mbOut, 0, nullptr, 0, nullptr);
        submitCmd();

        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        if (outRgba8) {
            invalidate(outColorBuf_);
            std::memcpy(outRgba8, outColorBuf_.mapped, size_t(width) * size_t(height) * 4u);
        }
        if (outDepth) {
            invalidate(outDepthBuf_);
            std::memcpy(outDepth, outDepthBuf_.mapped, size_t(width) * size_t(height) * sizeof(float));
        }

        frameIndex_ += 1u;
        stats_.accumulatedSamples += std::max<uint32_t>(sppPerFrame, 1u);
        stats_.lastRenderMs = ms;
        // Conservative estimate: primary + ~2.5 bounce + shadow rays per sample
        const double estRays = double(width) * double(height) * double(std::max<uint32_t>(sppPerFrame, 1u)) * 3.5;
        stats_.mraysPerSec = (ms > 1e-4) ? (estRays / (ms * 1000.0)) : 0.0;
    }

private:
    struct Buffer {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        VkDeviceSize size = 0;
        void* mapped = nullptr;
        VkMemoryPropertyFlags properties = 0;
    };

    struct AS {
        VkAccelerationStructureKHR handle = VK_NULL_HANDLE;
        Buffer storage;
        VkDeviceAddress address = 0;
    };

    struct BlasEntry {
        Buffer verts;
        Buffer inds;
        AS as;
    };

    VkInstance instance_ = VK_NULL_HANDLE;
    VkPhysicalDevice physical_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    uint32_t queueFamily_ = UINT32_MAX;
    VkPhysicalDeviceMemoryProperties memProps_{};
    std::string deviceName_;

    PFN_vkCreateAccelerationStructureKHR createAS_ = nullptr;
    PFN_vkDestroyAccelerationStructureKHR destroyAS_ = nullptr;
    PFN_vkGetAccelerationStructureBuildSizesKHR getASSizes_ = nullptr;
    PFN_vkCmdBuildAccelerationStructuresKHR cmdBuildAS_ = nullptr;
    PFN_vkGetAccelerationStructureDeviceAddressKHR getASAddress_ = nullptr;

    VkCommandPool commandPool_ = VK_NULL_HANDLE;
    VkCommandBuffer cmd_ = VK_NULL_HANDLE;
    VkFence fence_ = VK_NULL_HANDLE;

    VkDescriptorSetLayout descriptorLayout_ = VK_NULL_HANDLE;
    VkDescriptorPool descriptorPool_ = VK_NULL_HANDLE;
    VkDescriptorSet descriptorSet_ = VK_NULL_HANDLE;
    VkPipelineLayout pipelineLayout_ = VK_NULL_HANDLE;
    VkShaderModule shader_ = VK_NULL_HANDLE;
    VkPipeline pipeline_ = VK_NULL_HANDLE;

    std::vector<BlasEntry> blases_;
    Buffer tlasInstancesBuf_;
    Buffer tlasScratchBuf_;
    AS tlas_;

    Buffer verticesBuf_;
    Buffer normalsBuf_;
    Buffer indicesBuf_;
    Buffer instancesBuf_;
    Buffer materialsBuf_;
    Buffer lightsBuf_;
    Buffer camUbo_;

    Buffer accumBuf_;
    Buffer outColorBuf_;
    Buffer outDepthBuf_;

    uint32_t width_ = 0;
    uint32_t height_ = 0;
    uint32_t frameIndex_ = 0;
    uint32_t lightCount_ = 0;
    bool sceneReady_ = false;
    std::array<float, 3> domeTint_ = {0.85f, 0.90f, 1.0f};
    RenderStats stats_;

    static void check(VkResult r, const char* what) {
        if (r != VK_SUCCESS) {
            std::ostringstream o;
            o << what << " failed with VkResult " << int(r);
            throw std::runtime_error(o.str());
        }
    }

    static void computeNormalMatrix3x3(
        const float t[12], float r0[4], float r1[4], float r2[4]) {
        const double a = t[0], b = t[1], c = t[2];
        const double d = t[4], e = t[5], f = t[6];
        const double g = t[8], h = t[9], i = t[10];
        const double det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
        if (std::abs(det) < 1e-12) {
            r0[0] = 1; r0[1] = 0; r0[2] = 0; r0[3] = 0;
            r1[0] = 0; r1[1] = 1; r1[2] = 0; r1[3] = 0;
            r2[0] = 0; r2[1] = 0; r2[2] = 1; r2[3] = 0;
            return;
        }
        const double invDet = 1.0 / det;
        // Inverse-transpose of upper-left 3x3 (rows of (M^-1)^T = cofactors / det)
        r0[0] = float((e * i - f * h) * invDet);
        r0[1] = float(-(d * i - f * g) * invDet);
        r0[2] = float((d * h - e * g) * invDet);
        r0[3] = 0.0f;

        r1[0] = float(-(b * i - c * h) * invDet);
        r1[1] = float((a * i - c * g) * invDet);
        r1[2] = float(-(a * h - b * g) * invDet);
        r1[3] = 0.0f;

        r2[0] = float((b * f - c * e) * invDet);
        r2[1] = float(-(a * f - c * d) * invDet);
        r2[2] = float((a * e - b * d) * invDet);
        r2[3] = 0.0f;
    }

    uint32_t memoryType(
        uint32_t bits, VkMemoryPropertyFlags required, VkMemoryPropertyFlags preferred) const {
        int score = -1;
        uint32_t best = UINT32_MAX;
        for (uint32_t i = 0; i < memProps_.memoryTypeCount; ++i) {
            if (!(bits & (1u << i))) continue;
            auto f = memProps_.memoryTypes[i].propertyFlags;
            if ((f & required) != required) continue;
            int s = __builtin_popcount(f & preferred);
            if (s > score) {
                score = s;
                best = i;
            }
        }
        if (best == UINT32_MAX) throw std::runtime_error("no suitable Vulkan memory type");
        return best;
    }

    Buffer makeBuffer(
        VkDeviceSize size,
        VkBufferUsageFlags usage,
        VkMemoryPropertyFlags required,
        VkMemoryPropertyFlags preferred,
        bool map,
        bool devAddr) {
        Buffer b{};
        b.size = std::max<VkDeviceSize>(size, 16);
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.size = b.size;
        bi.usage = usage;
        bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        check(vkCreateBuffer(device_, &bi, nullptr, &b.buffer), "vkCreateBuffer");
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device_, b.buffer, &req);
        uint32_t mt = memoryType(req.memoryTypeBits, required, preferred);
        b.properties = memProps_.memoryTypes[mt].propertyFlags;
        VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
        flags.flags = devAddr ? VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT : 0;
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.pNext = devAddr ? &flags : nullptr;
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = mt;
        check(vkAllocateMemory(device_, &ai, nullptr, &b.memory), "vkAllocateMemory");
        check(vkBindBufferMemory(device_, b.buffer, b.memory, 0), "vkBindBufferMemory");
        if (map) {
            check(vkMapMemory(device_, b.memory, 0, VK_WHOLE_SIZE, 0, &b.mapped), "vkMapMemory");
        }
        return b;
    }

    Buffer makeUploadSsbo(const void* data, VkDeviceSize bytes) {
        Buffer b = makeBuffer(
            bytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
            true,
            false);
        if (data && bytes > 0) {
            std::memcpy(b.mapped, data, bytes);
            flush(b);
        }
        return b;
    }

    void freeBuffer(Buffer& b) {
        if (!device_) return;
        if (b.mapped) vkUnmapMemory(device_, b.memory);
        if (b.buffer) vkDestroyBuffer(device_, b.buffer, nullptr);
        if (b.memory) vkFreeMemory(device_, b.memory, nullptr);
        b = {};
    }

    void flush(const Buffer& b) const {
        if (b.properties & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) return;
        VkMappedMemoryRange r{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
        r.memory = b.memory;
        r.size = VK_WHOLE_SIZE;
        check(vkFlushMappedMemoryRanges(device_, 1, &r), "vkFlushMappedMemoryRanges");
    }

    void invalidate(const Buffer& b) const {
        if (b.properties & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) return;
        VkMappedMemoryRange r{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
        r.memory = b.memory;
        r.size = VK_WHOLE_SIZE;
        check(vkInvalidateMappedMemoryRanges(device_, 1, &r), "vkInvalidateMappedMemoryRanges");
    }

    VkDeviceAddress addressOf(VkBuffer b) const {
        VkBufferDeviceAddressInfo i{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
        i.buffer = b;
        return vkGetBufferDeviceAddress(device_, &i);
    }

    template <class T>
    T loadProc(const char* name) const {
        auto p = reinterpret_cast<T>(vkGetDeviceProcAddr(device_, name));
        if (!p) throw std::runtime_error(std::string("missing Vulkan proc: ") + name);
        return p;
    }

    void beginCmd() {
        check(vkResetCommandBuffer(cmd_, 0), "vkResetCommandBuffer");
        VkCommandBufferBeginInfo b{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        check(vkBeginCommandBuffer(cmd_, &b), "vkBeginCommandBuffer");
    }

    void submitCmd() {
        check(vkEndCommandBuffer(cmd_), "vkEndCommandBuffer");
        check(vkResetFences(device_, 1, &fence_), "vkResetFences");
        VkSubmitInfo s{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        s.commandBufferCount = 1;
        s.pCommandBuffers = &cmd_;
        check(vkQueueSubmit(queue_, 1, &s, fence_), "vkQueueSubmit");
        check(vkWaitForFences(device_, 1, &fence_, VK_TRUE, UINT64_MAX), "vkWaitForFences");
    }

    void destroyAS(AS& a) {
        if (a.handle && destroyAS_) destroyAS_(device_, a.handle, nullptr);
        a.handle = VK_NULL_HANDLE;
        freeBuffer(a.storage);
        a.address = 0;
    }

    static std::vector<uint32_t> readSpv(const std::string& path) {
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        if (!in) throw std::runtime_error("cannot open SPIR-V: " + path);
        auto n = in.tellg();
        if (n <= 0 || n % 4 != 0) throw std::runtime_error("invalid SPIR-V size: " + path);
        in.seekg(0);
        std::vector<uint32_t> words(size_t(n) / 4);
        if (!in.read(reinterpret_cast<char*>(words.data()), n) || words[0] != 0x07230203u) {
            throw std::runtime_error("invalid SPIR-V header: " + path);
        }
        return words;
    }

    BlasEntry buildBlas(const float* verts3, uint32_t vCount, const uint32_t* inds, uint32_t iCount) {
        BlasEntry entry{};
        const auto usage =
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
            VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        entry.verts = makeBuffer(
            VkDeviceSize(vCount) * 3 * sizeof(float), usage,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
            true, true);
        entry.inds = makeBuffer(
            VkDeviceSize(iCount) * sizeof(uint32_t), usage,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
            true, true);
        std::memcpy(entry.verts.mapped, verts3, VkDeviceSize(vCount) * 3 * sizeof(float));
        std::memcpy(entry.inds.mapped, inds, VkDeviceSize(iCount) * sizeof(uint32_t));
        flush(entry.verts);
        flush(entry.inds);

        VkAccelerationStructureGeometryTrianglesDataKHR tri{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR};
        tri.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
        tri.vertexData.deviceAddress = addressOf(entry.verts.buffer);
        tri.vertexStride = 12;
        tri.maxVertex = vCount - 1;
        tri.indexType = VK_INDEX_TYPE_UINT32;
        tri.indexData.deviceAddress = addressOf(entry.inds.buffer);

        VkAccelerationStructureGeometryKHR geom{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
        geom.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
        geom.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
        geom.geometry.triangles = tri;

        uint32_t primCount = iCount / 3;
        VkAccelerationStructureBuildGeometryInfoKHR build{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
        build.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
        build.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
        build.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
        build.geometryCount = 1;
        build.pGeometries = &geom;

        VkAccelerationStructureBuildSizesInfoKHR sz{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
        getASSizes_(device_, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &build, &primCount, &sz);

        entry.as.storage = makeBuffer(
            sz.accelerationStructureSize,
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
                VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            false, true);

        VkAccelerationStructureCreateInfoKHR ac{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
        ac.buffer = entry.as.storage.buffer;
        ac.size = sz.accelerationStructureSize;
        ac.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
        check(createAS_(device_, &ac, nullptr, &entry.as.handle), "create BLAS");

        Buffer scratch = makeBuffer(
            sz.buildScratchSize,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            false, true);

        build.dstAccelerationStructure = entry.as.handle;
        build.scratchData.deviceAddress = addressOf(scratch.buffer);
        VkAccelerationStructureBuildRangeInfoKHR range{};
        range.primitiveCount = primCount;
        const VkAccelerationStructureBuildRangeInfoKHR* ranges[] = {&range};

        beginCmd();
        cmdBuildAS_(cmd_, 1, &build, ranges);
        submitCmd();
        freeBuffer(scratch);

        VkAccelerationStructureDeviceAddressInfoKHR bai{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
        bai.accelerationStructure = entry.as.handle;
        entry.as.address = getASAddress_(device_, &bai);
        if (!entry.as.address) throw std::runtime_error("zero BLAS device address");
        return entry;
    }

    void buildTlas(const std::vector<VkAccelerationStructureInstanceKHR>& vkInstances) {
        const uint32_t count = static_cast<uint32_t>(vkInstances.size());
        tlasInstancesBuf_ = makeBuffer(
            VkDeviceSize(count) * sizeof(VkAccelerationStructureInstanceKHR),
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
                VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            true, true);
        std::memcpy(tlasInstancesBuf_.mapped, vkInstances.data(), tlasInstancesBuf_.size);
        flush(tlasInstancesBuf_);

        VkAccelerationStructureGeometryInstancesDataKHR id{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR};
        id.data.deviceAddress = addressOf(tlasInstancesBuf_.buffer);

        VkAccelerationStructureGeometryKHR tg{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
        tg.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
        tg.geometry.instances = id;

        VkAccelerationStructureBuildGeometryInfoKHR tb{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
        tb.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
        tb.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
        tb.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
        tb.geometryCount = 1;
        tb.pGeometries = &tg;

        VkAccelerationStructureBuildSizesInfoKHR ts{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
        getASSizes_(device_, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &tb, &count, &ts);

        tlas_.storage = makeBuffer(
            ts.accelerationStructureSize,
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
                VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            false, true);

        VkAccelerationStructureCreateInfoKHR tc{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
        tc.buffer = tlas_.storage.buffer;
        tc.size = ts.accelerationStructureSize;
        tc.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
        check(createAS_(device_, &tc, nullptr, &tlas_.handle), "create TLAS");

        tlasScratchBuf_ = makeBuffer(
            ts.buildScratchSize,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            false, true);

        tb.dstAccelerationStructure = tlas_.handle;
        tb.scratchData.deviceAddress = addressOf(tlasScratchBuf_.buffer);
        VkAccelerationStructureBuildRangeInfoKHR tr{};
        tr.primitiveCount = count;
        const VkAccelerationStructureBuildRangeInfoKHR* trs[] = {&tr};

        beginCmd();
        cmdBuildAS_(cmd_, 1, &tb, trs);
        submitCmd();
    }

    void ensureRenderTargets(uint32_t w, uint32_t h) {
        if (w == width_ && h == height_ && accumBuf_.buffer) return;
        vkDeviceWaitIdle(device_);
        freeBuffer(accumBuf_);
        freeBuffer(outColorBuf_);
        freeBuffer(outDepthBuf_);

        const VkDeviceSize pixels = VkDeviceSize(w) * VkDeviceSize(h);
        accumBuf_ = makeBuffer(
            pixels * 4 * sizeof(float),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            false, false);
        outColorBuf_ = makeBuffer(
            pixels * sizeof(uint32_t),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
            true, false);
        outDepthBuf_ = makeBuffer(
            pixels * sizeof(float),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
            true, false);

        width_ = w;
        height_ = h;
        frameIndex_ = 0;
        stats_.accumulatedSamples = 0;
        if (sceneReady_) updateDescriptors();
    }

    void updateDescriptors() {
        if (!sceneReady_ || !accumBuf_.buffer) return;

        VkWriteDescriptorSetAccelerationStructureKHR aw{
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR};
        aw.accelerationStructureCount = 1;
        aw.pAccelerationStructures = &tlas_.handle;

        std::array<VkDescriptorBufferInfo, 10> bis{{
            {verticesBuf_.buffer, 0, verticesBuf_.size},
            {normalsBuf_.buffer, 0, normalsBuf_.size},
            {indicesBuf_.buffer, 0, indicesBuf_.size},
            {instancesBuf_.buffer, 0, instancesBuf_.size},
            {materialsBuf_.buffer, 0, materialsBuf_.size},
            {lightsBuf_.buffer, 0, lightsBuf_.size},
            {accumBuf_.buffer, 0, accumBuf_.size},
            {outColorBuf_.buffer, 0, outColorBuf_.size},
            {outDepthBuf_.buffer, 0, outDepthBuf_.size},
            {camUbo_.buffer, 0, camUbo_.size},
        }};

        std::array<VkWriteDescriptorSet, 11> w{};
        w[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[0].pNext = &aw;
        w[0].dstSet = descriptorSet_;
        w[0].dstBinding = 0;
        w[0].descriptorCount = 1;
        w[0].descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;

        for (uint32_t i = 0; i < 9; ++i) {
            w[i + 1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w[i + 1].dstSet = descriptorSet_;
            w[i + 1].dstBinding = i + 1;
            w[i + 1].descriptorCount = 1;
            w[i + 1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            w[i + 1].pBufferInfo = &bis[i];
        }
        w[10].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[10].dstSet = descriptorSet_;
        w[10].dstBinding = 10;
        w[10].descriptorCount = 1;
        w[10].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        w[10].pBufferInfo = &bis[9];

        vkUpdateDescriptorSets(device_, static_cast<uint32_t>(w.size()), w.data(), 0, nullptr);
    }

    void clearScene() {
        sceneReady_ = false;
        freeBuffer(tlasScratchBuf_);
        freeBuffer(tlasInstancesBuf_);
        destroyAS(tlas_);
        for (auto& b : blases_) {
            destroyAS(b.as);
            freeBuffer(b.inds);
            freeBuffer(b.verts);
        }
        blases_.clear();
        freeBuffer(verticesBuf_);
        freeBuffer(normalsBuf_);
        freeBuffer(indicesBuf_);
        freeBuffer(instancesBuf_);
        freeBuffer(materialsBuf_);
        freeBuffer(lightsBuf_);
    }

    void init(const std::string& spirvPath) {
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "isaac-radeon-pathtracer";
        app.apiVersion = VK_API_VERSION_1_2;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo = &app;
        check(vkCreateInstance(&ici, nullptr, &instance_), "vkCreateInstance");

        uint32_t n = 0;
        check(vkEnumeratePhysicalDevices(instance_, &n, nullptr), "vkEnumeratePhysicalDevices");
        std::vector<VkPhysicalDevice> ps(n);
        check(vkEnumeratePhysicalDevices(instance_, &n, ps.data()), "vkEnumeratePhysicalDevices(list)");

        // Prefer discrete AMD Radeon GPU with ray-query; fall back to any ray-query GPU
        int bestScore = -1;
        for (auto p : ps) {
            VkPhysicalDeviceProperties pr{};
            vkGetPhysicalDeviceProperties(p, &pr);
            uint32_t ec = 0;
            vkEnumerateDeviceExtensionProperties(p, nullptr, &ec, nullptr);
            std::vector<VkExtensionProperties> eps(ec);
            vkEnumerateDeviceExtensionProperties(p, nullptr, &ec, eps.data());
            bool hasAS = false, hasRQ = false, hasDHO = false;
            for (const auto& e : eps) {
                if (std::strcmp(e.extensionName, VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME) == 0) hasAS = true;
                if (std::strcmp(e.extensionName, VK_KHR_RAY_QUERY_EXTENSION_NAME) == 0) hasRQ = true;
                if (std::strcmp(e.extensionName, VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME) == 0) hasDHO = true;
            }
            if (!hasAS || !hasRQ || !hasDHO) continue;

            VkPhysicalDeviceBufferDeviceAddressFeatures bq{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES};
            VkPhysicalDeviceAccelerationStructureFeaturesKHR aq{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
            VkPhysicalDeviceRayQueryFeaturesKHR rq{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
            bq.pNext = &aq;
            aq.pNext = &rq;
            VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
            f2.pNext = &bq;
            vkGetPhysicalDeviceFeatures2(p, &f2);
            if (!bq.bufferDeviceAddress || !aq.accelerationStructure || !rq.rayQuery) continue;

            int score = 1;
            if (pr.vendorID == 0x1002) score += 100; // AMD Radeon
            if (pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) score += 50;
            if (score > bestScore) {
                bestScore = score;
                physical_ = p;
                deviceName_ = pr.deviceName;
            }
        }
        if (!physical_) {
            throw std::runtime_error("no Vulkan physical device with VK_KHR_ray_query found");
        }
        stats_.deviceName = deviceName_;
        vkGetPhysicalDeviceMemoryProperties(physical_, &memProps_);

        uint32_t qc = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(physical_, &qc, nullptr);
        std::vector<VkQueueFamilyProperties> qs(qc);
        vkGetPhysicalDeviceQueueFamilyProperties(physical_, &qc, qs.data());
        for (uint32_t i = 0; i < qc; ++i) {
            if (qs[i].queueCount && (qs[i].queueFlags & VK_QUEUE_COMPUTE_BIT)) {
                queueFamily_ = i;
                if (qs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) break;
            }
        }
        if (queueFamily_ == UINT32_MAX) throw std::runtime_error("no Vulkan compute queue");

        const char* requiredExts[] = {
            VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
            VK_KHR_RAY_QUERY_EXTENSION_NAME,
            VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME,
        };
        VkPhysicalDeviceBufferDeviceAddressFeatures be{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES};
        VkPhysicalDeviceAccelerationStructureFeaturesKHR ae{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
        VkPhysicalDeviceRayQueryFeaturesKHR re{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
        be.bufferDeviceAddress = VK_TRUE;
        ae.accelerationStructure = VK_TRUE;
        re.rayQuery = VK_TRUE;
        be.pNext = &ae;
        ae.pNext = &re;

        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qci.queueFamilyIndex = queueFamily_;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;

        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        dci.pNext = &be;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = 3;
        dci.ppEnabledExtensionNames = requiredExts;
        check(vkCreateDevice(physical_, &dci, nullptr, &device_), "vkCreateDevice");
        vkGetDeviceQueue(device_, queueFamily_, 0, &queue_);

        createAS_ = loadProc<PFN_vkCreateAccelerationStructureKHR>("vkCreateAccelerationStructureKHR");
        destroyAS_ = loadProc<PFN_vkDestroyAccelerationStructureKHR>("vkDestroyAccelerationStructureKHR");
        getASSizes_ = loadProc<PFN_vkGetAccelerationStructureBuildSizesKHR>("vkGetAccelerationStructureBuildSizesKHR");
        cmdBuildAS_ = loadProc<PFN_vkCmdBuildAccelerationStructuresKHR>("vkCmdBuildAccelerationStructuresKHR");
        getASAddress_ = loadProc<PFN_vkGetAccelerationStructureDeviceAddressKHR>("vkGetAccelerationStructureDeviceAddressKHR");

        VkCommandPoolCreateInfo cp{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cp.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cp.queueFamilyIndex = queueFamily_;
        check(vkCreateCommandPool(device_, &cp, nullptr, &commandPool_), "vkCreateCommandPool");

        VkCommandBufferAllocateInfo ca{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ca.commandPool = commandPool_;
        ca.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ca.commandBufferCount = 1;
        check(vkAllocateCommandBuffers(device_, &ca, &cmd_), "vkAllocateCommandBuffers");

        VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        check(vkCreateFence(device_, &fi, nullptr, &fence_), "vkCreateFence");

        // Descriptor layout: 0=TLAS, 1..9=SSBO, 10=UBO
        std::array<VkDescriptorSetLayoutBinding, 11> bindings{};
        bindings[0] = {0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        for (uint32_t i = 1; i <= 9; ++i) {
            bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        }
        bindings[10] = {10, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};

        VkDescriptorSetLayoutCreateInfo dl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dl.bindingCount = static_cast<uint32_t>(bindings.size());
        dl.pBindings = bindings.data();
        check(vkCreateDescriptorSetLayout(device_, &dl, nullptr, &descriptorLayout_), "vkCreateDescriptorSetLayout");

        std::array<VkDescriptorPoolSize, 3> psizes{{
            {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1},
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 9},
            {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1},
        }};
        VkDescriptorPoolCreateInfo dp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dp.maxSets = 1;
        dp.poolSizeCount = static_cast<uint32_t>(psizes.size());
        dp.pPoolSizes = psizes.data();
        check(vkCreateDescriptorPool(device_, &dp, nullptr, &descriptorPool_), "vkCreateDescriptorPool");

        VkDescriptorSetAllocateInfo da{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        da.descriptorPool = descriptorPool_;
        da.descriptorSetCount = 1;
        da.pSetLayouts = &descriptorLayout_;
        check(vkAllocateDescriptorSets(device_, &da, &descriptorSet_), "vkAllocateDescriptorSets");

        VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pl.setLayoutCount = 1;
        pl.pSetLayouts = &descriptorLayout_;
        check(vkCreatePipelineLayout(device_, &pl, nullptr, &pipelineLayout_), "vkCreatePipelineLayout");

        auto words = readSpv(spirvPath);
        VkShaderModuleCreateInfo sm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        sm.codeSize = words.size() * 4;
        sm.pCode = words.data();
        check(vkCreateShaderModule(device_, &sm, nullptr, &shader_), "vkCreateShaderModule");

        VkPipelineShaderStageCreateInfo st{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        st.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        st.module = shader_;
        st.pName = "main";

        VkComputePipelineCreateInfo pi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        pi.stage = st;
        pi.layout = pipelineLayout_;
        check(vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &pi, nullptr, &pipeline_), "vkCreateComputePipelines");

        camUbo_ = makeBuffer(
            sizeof(GpuCameraParams),
            VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            true, false);
    }

    void cleanup() {
        if (!device_) {
            if (instance_) vkDestroyInstance(instance_, nullptr);
            instance_ = VK_NULL_HANDLE;
            return;
        }
        vkDeviceWaitIdle(device_);
        clearScene();
        freeBuffer(camUbo_);
        freeBuffer(outDepthBuf_);
        freeBuffer(outColorBuf_);
        freeBuffer(accumBuf_);
        if (pipeline_) vkDestroyPipeline(device_, pipeline_, nullptr);
        if (shader_) vkDestroyShaderModule(device_, shader_, nullptr);
        if (pipelineLayout_) vkDestroyPipelineLayout(device_, pipelineLayout_, nullptr);
        if (descriptorPool_) vkDestroyDescriptorPool(device_, descriptorPool_, nullptr);
        if (descriptorLayout_) vkDestroyDescriptorSetLayout(device_, descriptorLayout_, nullptr);
        if (fence_) vkDestroyFence(device_, fence_, nullptr);
        if (commandPool_) vkDestroyCommandPool(device_, commandPool_, nullptr);
        vkDestroyDevice(device_, nullptr);
        device_ = VK_NULL_HANDLE;
        if (instance_) vkDestroyInstance(instance_, nullptr);
        instance_ = VK_NULL_HANDLE;
    }
};

} // namespace radeon_pt
