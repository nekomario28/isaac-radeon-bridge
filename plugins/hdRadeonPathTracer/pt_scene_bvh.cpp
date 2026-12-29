// Copyright 2026 isaac-radeon-bridge contributors
// SPDX-License-Identifier: Apache-2.0

#include "radeon_pathtracer_vk.hpp"

namespace radeon_pt {

bool PathTracerEngine::updateMaterials(const std::vector<GpuMaterialData>& materials) {
    if (!sceneReady_ || materials.empty()) return false;
    const VkDeviceSize matBytes = materials.size() * sizeof(GpuMaterialData);
    if (matBytes <= materialsBuf_.size && materialsBuf_.mapped) {
        std::memcpy(materialsBuf_.mapped, materials.data(), matBytes);
        flush(materialsBuf_);
    } else {
        vkDeviceWaitIdle(device_);
        freeBuffer(materialsBuf_);
        materialsBuf_ = makeUploadSsbo(materials.data(), matBytes);
        updateDescriptors();
    }
    lastMaterials_ = materials;
    resetAccumulation(/*invalidateHistory=*/true);
    return true;
}

bool PathTracerEngine::updateLights(
    const std::vector<GpuLightData>& lights,
    const std::array<float, 3>& domeTint,
    float hdriYawRad) {
    if (!sceneReady_) return false;
    std::vector<GpuLightData> lts = lights;
    if (lts.empty()) {
        GpuLightData defLight{};
        defLight.posDirType[0] = 0.45f;
        defLight.posDirType[1] = 0.78f;
        defLight.posDirType[2] = 0.43f;
        defLight.posDirType[3] = 0.0f;
        defLight.colorIntensity[0] = 1.0f;
        defLight.colorIntensity[1] = 0.96f;
        defLight.colorIntensity[2] = 0.88f;
        defLight.colorIntensity[3] = 3.2f;
        defLight.sizeParams[0] = 0.025f;
        defLight.sizeParams[3] = 1.0f;
        lts.push_back(defLight);
    }
    lightCount_ = static_cast<uint32_t>(lts.size());
    const VkDeviceSize lightBytes = lts.size() * sizeof(GpuLightData);
    bool needDesc = false;
    if (lightBytes <= lightsBuf_.size && lightsBuf_.mapped) {
        std::memcpy(lightsBuf_.mapped, lts.data(), lightBytes);
        flush(lightsBuf_);
    } else {
        vkDeviceWaitIdle(device_);
        freeBuffer(lightsBuf_);
        lightsBuf_ = makeUploadSsbo(lts.data(), lightBytes);
        needDesc = true;
    }
    domeTint_ = domeTint;
    const float c = std::cos(hdriYawRad);
    const float s = std::sin(hdriYawRad);
    domeEnvToWorld_ = {
         c, -s, 0.0f, 0.0f,
         s,  c, 0.0f, 0.0f,
         0.0f, 0.0f, 1.0f, 0.0f,
    };
    std::vector<float> lightCdf = buildLightCdfTable(lts, lightCdfReady_);
    const VkDeviceSize cdfBytes = lightCdf.size() * sizeof(float);
    if (cdfBytes <= lightCdfBuf_.size && lightCdfBuf_.mapped) {
        std::memcpy(lightCdfBuf_.mapped, lightCdf.data(), cdfBytes);
        flush(lightCdfBuf_);
    } else {
        vkDeviceWaitIdle(device_);
        freeBuffer(lightCdfBuf_);
        lightCdfBuf_ = makeUploadSsbo(lightCdf.data(), cdfBytes);
        needDesc = true;
    }
    if (needDesc) updateDescriptors();
    lastLights_ = lts;
    lastDomeTint_ = domeTint_;
    lastDomeEnvToWorld_ = domeEnvToWorld_;
    resetAccumulation(/*invalidateHistory=*/true);
    return true;
}

bool PathTracerEngine::updateMeshVertices(
    uint32_t instanceIdx,
    const float* positions3,
    const float* normals3,
    uint32_t vertCount) {
    if (!sceneReady_ || !positions3 || vertCount == 0u || instanceIdx >= cachedInstLayout_.size()) return false;
    const auto& lay = cachedInstLayout_[instanceIdx];
    if (vertCount != lay.vertCount || lay.blasIndex >= blases_.size()) return false;
    auto& entry = blases_[lay.blasIndex];
    if (!entry.verts.mapped || entry.vertCount != vertCount || entry.indexCount < 3u) return false;

    // 1. Update BLAS vertex input buffer in-place
    std::memcpy(entry.verts.mapped, positions3, VkDeviceSize(vertCount) * 3u * sizeof(float));
    flush(entry.verts);

    // 2. Update shading verticesBuf_ (xyz + preserved u) & normalsBuf_ (nxnynz + preserved v) in-place
    if (verticesBuf_.mapped && normalsBuf_.mapped) {
        auto* vDst = static_cast<float*>(verticesBuf_.mapped) + size_t(lay.vertexOffset) * 4u;
        auto* nDst = static_cast<float*>(normalsBuf_.mapped) + size_t(lay.vertexOffset) * 4u;
        if (normals3) {
            for (uint32_t v = 0; v < vertCount; ++v) {
                vDst[v * 4 + 0] = positions3[v * 3 + 0];
                vDst[v * 4 + 1] = positions3[v * 3 + 1];
                vDst[v * 4 + 2] = positions3[v * 3 + 2];
                nDst[v * 4 + 0] = normals3[v * 3 + 0];
                nDst[v * 4 + 1] = normals3[v * 3 + 1];
                nDst[v * 4 + 2] = normals3[v * 3 + 2];
            }
        } else {
            // Recompute smooth vertex normals from updated positions + BLAS index buffer
            std::vector<float> accumN(size_t(vertCount) * 3u, 0.0f);
            const auto* idxPtr = static_cast<const uint32_t*>(entry.inds.mapped);
            const uint32_t triCount = idxPtr ? (entry.indexCount / 3u) : 0u;
            for (uint32_t t = 0; t < triCount; ++t) {
                const uint32_t i0 = idxPtr[t * 3 + 0];
                const uint32_t i1 = idxPtr[t * 3 + 1];
                const uint32_t i2 = idxPtr[t * 3 + 2];
                if (i0 >= vertCount || i1 >= vertCount || i2 >= vertCount) continue;
                const float ax = positions3[i1 * 3 + 0] - positions3[i0 * 3 + 0];
                const float ay = positions3[i1 * 3 + 1] - positions3[i0 * 3 + 1];
                const float az = positions3[i1 * 3 + 2] - positions3[i0 * 3 + 2];
                const float bx = positions3[i2 * 3 + 0] - positions3[i0 * 3 + 0];
                const float by = positions3[i2 * 3 + 1] - positions3[i0 * 3 + 1];
                const float bz = positions3[i2 * 3 + 2] - positions3[i0 * 3 + 2];
                const float nx = ay * bz - az * by;
                const float ny = az * bx - ax * bz;
                const float nz = ax * by - ay * bx;
                for (uint32_t vi : {i0, i1, i2}) {
                    accumN[vi * 3 + 0] += nx;
                    accumN[vi * 3 + 1] += ny;
                    accumN[vi * 3 + 2] += nz;
                }
            }
            for (uint32_t v = 0; v < vertCount; ++v) {
                vDst[v * 4 + 0] = positions3[v * 3 + 0];
                vDst[v * 4 + 1] = positions3[v * 3 + 1];
                vDst[v * 4 + 2] = positions3[v * 3 + 2];
                float nx = accumN[v * 3 + 0], ny = accumN[v * 3 + 1], nz = accumN[v * 3 + 2];
                const float len = std::sqrt(nx * nx + ny * ny + nz * nz);
                if (len > 1e-8f) {
                    nx /= len; ny /= len; nz /= len;
                } else {
                    nx = 0.0f; ny = 0.0f; nz = 1.0f;
                }
                nDst[v * 4 + 0] = nx;
                nDst[v * 4 + 1] = ny;
                nDst[v * 4 + 2] = nz;
            }
        }
        flush(verticesBuf_);
        flush(normalsBuf_);
    }

    // 3. Hardware BLAS refit (MODE_UPDATE_KHR when allowUpdate, else fast in-place rebuild)
    refitOrRebuildBlas(entry);

    // 4. Refresh TLAS in-place so bounding boxes reflect deformed geometry
    std::vector<VkAccelerationStructureInstanceKHR> vkInstances;
    vkInstances.reserve(cachedInstLayout_.size());
    for (uint32_t i = 0; i < cachedInstLayout_.size(); ++i) {
        auto& li = cachedInstLayout_[i];
        if (li.blasIndex == lay.blasIndex) {
            li.blasAddress = entry.as.address;
        }
        VkAccelerationStructureInstanceKHR vkInst{};
        std::memcpy(vkInst.transform.matrix, li.prevTransform.data(), sizeof(float) * 12);
        vkInst.instanceCustomIndex = i & 0x00FFFFFFu;
        vkInst.mask = 0xFF;
        vkInst.instanceShaderBindingTableRecordOffset = 0;
        vkInst.flags = li.vkFlags;
        vkInst.accelerationStructureReference = li.blasAddress;
        vkInstances.push_back(vkInst);
    }
    rebuildTlasInPlace(vkInstances);
    stats_.blasRefits += 1;
    resetAccumulation(/*invalidateHistory=*/false);
    return true;
}

void PathTracerEngine::uploadTextures(const std::vector<TextureInput>& textures, int32_t hdriEnvTexId) {
    vkDeviceWaitIdle(device_);
    freeBuffer(texMetaBuf_);
    clearTextures();

    std::vector<uint32_t> meta;
    const size_t clampedCount = std::min<size_t>(textures.size(), kMaxTextures);

    if (clampedCount == 0) {
        meta = {0u, 1u, 1u, (1u << 8u)};
        textureCount_ = 0;
        envTexId_ = -1;
    } else {
        meta.reserve(clampedCount * 4);
        textures_.reserve(clampedCount);
        for (size_t ti = 0; ti < clampedCount; ++ti) {
            const auto& t = textures[ti];
            const uint32_t w = std::max(t.width, 1u);
            const uint32_t h = std::max(t.height, 1u);
            const bool isHdri = (static_cast<int32_t>(ti) == hdriEnvTexId);
            uint32_t mipCount = 1u;
            textures_.push_back(createGpuTexture(t, isHdri, mipCount));
            meta.push_back(isHdri ? 1u : 0u);
            meta.push_back(w);
            meta.push_back(h);
            meta.push_back((mipCount & 0xFFu) << 8u);
        }
        textureCount_ = static_cast<int32_t>(clampedCount);
        envTexId_ = (hdriEnvTexId >= 0 && hdriEnvTexId < textureCount_) ? hdriEnvTexId : -1;
    }

    texMetaBuf_ = makeUploadSsbo(meta.data(), meta.size() * sizeof(uint32_t));

    // Build 2D sin(theta)-weighted luminance CDF for HDRI importance sampling (binding 15)
    freeBuffer(envCdfBuf_);
    envHasCdf_ = false;
    std::vector<float> cdfData = {0.0f, 1.0f, 1.0f, 0.0f, 1.0f, 1.0f};
    if (envTexId_ >= 0 && static_cast<size_t>(envTexId_) < textures.size()) {
        const auto& envT = textures[static_cast<size_t>(envTexId_)];
        const uint32_t ew = std::max(envT.width, 1u);
        const uint32_t eh = std::max(envT.height, 1u);
        if (ew >= 2u && eh >= 2u && envT.rgba32f.size() == size_t(ew) * size_t(eh) * 4u) {
            std::vector<float> marginal(eh, 0.0f);
            std::vector<float> cond(size_t(ew) * size_t(eh), 0.0f);
            double totalW = 0.0;
            constexpr double kPi = 3.14159265358979323846;
            for (uint32_t y = 0; y < eh; ++y) {
                const double sinT = std::sin(kPi * (double(y) + 0.5) / double(eh));
                double rowSum = 0.0;
                for (uint32_t x = 0; x < ew; ++x) {
                    const size_t pi = (size_t(y) * ew + x) * 4u;
                    float r = envT.rgba32f[pi + 0];
                    float g = envT.rgba32f[pi + 1];
                    float b = envT.rgba32f[pi + 2];
                    r = std::isfinite(r) ? std::clamp(r, 0.0f, 65504.0f) : 0.0f;
                    g = std::isfinite(g) ? std::clamp(g, 0.0f, 65504.0f) : 0.0f;
                    b = std::isfinite(b) ? std::clamp(b, 0.0f, 65504.0f) : 0.0f;
                    if (envT.isSrgb) {
                        auto s2l = [](float c) {
                            c = std::clamp(c, 0.0f, 1.0f);
                            return (c <= 0.04045f) ? (c / 12.92f) : std::pow((c + 0.055f) / 1.055f, 2.4f);
                        };
                        r = s2l(r); g = s2l(g); b = s2l(b);
                    }
                    const double lum = std::max(0.2126 * double(r) + 0.7152 * double(g) + 0.0722 * double(b), 1e-5);
                    rowSum += lum * sinT;
                    cond[size_t(y) * ew + x] = static_cast<float>(rowSum);
                }
                if (rowSum > 1e-12) {
                    for (uint32_t x = 0; x < ew; ++x) {
                        cond[size_t(y) * ew + x] = static_cast<float>(double(cond[size_t(y) * ew + x]) / rowSum);
                    }
                    cond[size_t(y) * ew + (ew - 1)] = 1.0f;
                } else {
                    for (uint32_t x = 0; x < ew; ++x) {
                        cond[size_t(y) * ew + x] = float(x + 1u) / float(ew);
                    }
                }
                totalW += rowSum;
                marginal[y] = static_cast<float>(totalW);
            }
            if (totalW > 1e-8) {
                for (uint32_t y = 0; y < eh; ++y) {
                    marginal[y] = static_cast<float>(double(marginal[y]) / totalW);
                }
                marginal[eh - 1] = 1.0f;
                cdfData.clear();
                cdfData.reserve(4u + eh + size_t(ew) * size_t(eh));
                cdfData.push_back(static_cast<float>(totalW));
                cdfData.push_back(static_cast<float>(ew));
                cdfData.push_back(static_cast<float>(eh));
                cdfData.push_back(0.0f);
                cdfData.insert(cdfData.end(), marginal.begin(), marginal.end());
                cdfData.insert(cdfData.end(), cond.begin(), cond.end());
                envHasCdf_ = true;
            }
        }
    }
    envCdfBuf_ = makeUploadSsbo(cdfData.data(), cdfData.size() * sizeof(float));

    stats_.textureCount = static_cast<uint32_t>(textureCount_);
    stats_.hasHdriEnv = (envTexId_ >= 0);

    if (sceneReady_ && width_ > 0 && height_ > 0) {
        updateDescriptors();
    }
    resetAccumulation(/*invalidateHistory=*/true);
}

void PathTracerEngine::uploadUdimTable(const std::vector<int32_t>& udimTiles) {
    vkDeviceWaitIdle(device_);
    freeBuffer(udimTableBuf_);
    if (udimTiles.empty()) {
        const int32_t dummy = -1;
        udimTableBuf_ = makeUploadSsbo(&dummy, sizeof(dummy));
    } else {
        udimTableBuf_ = makeUploadSsbo(udimTiles.data(), udimTiles.size() * sizeof(int32_t));
    }
    if (sceneReady_ && width_ > 0 && height_ > 0) {
        updateDescriptors();
    }
}

bool PathTracerEngine::updateInstanceTransforms(const float* transforms12, uint32_t count) {
    if (!sceneReady_ || !transforms12 || count != cachedInstLayout_.size() || count != curInstInfos_.size()) {
        return false;
    }
    std::vector<VkAccelerationStructureInstanceKHR> vkInstances;
    vkInstances.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        const float* xf = transforms12 + size_t(i) * 12u;
        auto& lay = cachedInstLayout_[i];
        auto& info = curInstInfos_[i];
        const float savedPrimId = info.normalRow0[3];
        const float savedInstId = info.normalRow1[3];
        const float savedNormalPad = info.normalRow2[3];
        computeNormalMatrix3x3(xf, info.normalRow0, info.normalRow1, info.normalRow2);
        info.normalRow0[3] = savedPrimId;
        info.normalRow1[3] = savedInstId;
        info.normalRow2[3] = savedNormalPad;
        std::memcpy(info.prevModelRow0, lay.prevTransform.data() + 0, sizeof(float) * 4);
        std::memcpy(info.prevModelRow1, lay.prevTransform.data() + 4, sizeof(float) * 4);
        std::memcpy(info.prevModelRow2, lay.prevTransform.data() + 8, sizeof(float) * 4);
        std::memcpy(info.modelRow0, xf + 0, sizeof(float) * 4);
        std::memcpy(info.modelRow1, xf + 4, sizeof(float) * 4);
        std::memcpy(info.modelRow2, xf + 8, sizeof(float) * 4);
        std::memcpy(lay.prevTransform.data(), xf, sizeof(float) * 12);

        VkAccelerationStructureInstanceKHR vkInst{};
        std::memcpy(vkInst.transform.matrix, xf, sizeof(float) * 12);
        vkInst.instanceCustomIndex = i & 0x00FFFFFFu;
        vkInst.mask = 0xFF;
        vkInst.instanceShaderBindingTableRecordOffset = 0;
        vkInst.flags = lay.vkFlags;
        vkInst.accelerationStructureReference = lay.blasAddress;
        vkInstances.push_back(vkInst);
    }
    const VkDeviceSize instBytes = curInstInfos_.size() * sizeof(GpuInstanceData);
    if (instancesBuf_.mapped && instBytes <= instancesBuf_.size) {
        std::memcpy(instancesBuf_.mapped, curInstInfos_.data(), instBytes);
        flush(instancesBuf_);
    }
    rebuildTlasInPlace(vkInstances);
    hasMotionPrevTransforms_ = true;
    stats_.tlasOnlyUpdates += 1;
    resetAccumulation(/*invalidateHistory=*/false);
    return true;
}

void PathTracerEngine::uploadScene(
    const std::vector<MeshInput>& meshes,
    const std::vector<GpuMaterialData>& materials,
    const std::vector<GpuLightData>& lights,
    const std::array<float, 3>& domeTint,
    const std::array<float, 12>& domeEnvToWorld,
    bool domeHasExplicitOffset) {
    domeTint_ = domeTint;
    domeEnvToWorld_ = domeEnvToWorld;
    domeHasExplicitOffset_ = domeHasExplicitOffset;

    std::vector<GpuMaterialData> mats = materials;
    if (mats.empty()) mats.push_back(GpuMaterialData{});
    std::vector<GpuLightData> lts = lights;
    bool hasEmissiveMesh = false;
    for (const auto& mat : mats) {
        if (mat.emissiveStrength[3] > 1e-4f &&
            (mat.emissiveStrength[0] + mat.emissiveStrength[1] + mat.emissiveStrength[2]) > 1e-4f) {
            hasEmissiveMesh = true;
            break;
        }
    }
    if (lts.empty() && !hasEmissiveMesh) {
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
    if (lts.size() > 512) lts.resize(512);
    lightCount_ = static_cast<uint32_t>(lts.size());

    sceneHasCutout_ = false;
    for (const auto& mat : mats) {
        if ((mat.opacityFlags & 1u) != 0u) {
            sceneHasCutout_ = true;
            break;
        }
    }

    // Check whether we can take the ZERO-BLAS-REBUILD fast path (same geometry layout, only transforms/materials/lights changed!)
    if (sceneReady_ && !meshes.empty() && meshes.size() == cachedInstLayout_.size()) {
        bool geomMatches = true;
        for (size_t i = 0; i < meshes.size(); ++i) {
            if (meshes[i].geometryKey == 0 || meshes[i].geometryKey != cachedInstLayout_[i].geometryKey) {
                geomMatches = false;
                break;
            }
        }
        if (geomMatches) {
            updateTransformsMaterialsLightsFast(meshes, mats, lts);
            return;
        }
    }

    // Full geometry + BLAS build path
    vkDeviceWaitIdle(device_);
    clearScene();
    stats_.blasUncompactedBytes = 0;
    stats_.blasCompactedBytes = 0;

    std::vector<float> allVerts4;
    std::vector<float> allNorms4;
    std::vector<float> allUvs1;
    std::vector<uint32_t> allIndices;
    std::vector<uint32_t> allTriMats;
    std::vector<float> allDisplayColors4;
    std::vector<GpuInstanceData> instInfos;
    std::vector<VkAccelerationStructureInstanceKHR> vkInstances;
    cachedInstLayout_.clear();

    // Deduplicate BLASes within the scene when multiple instances share the same non-zero geometryKey!
    struct BuiltGeom {
        uint32_t vertexOffset = 0;
        uint32_t indexOffset = 0;
        uint32_t vertCount = 0;
        uint32_t triCount = 0;
        uint32_t blasIndex = 0;
        VkDeviceAddress blasAddress = 0;
        std::shared_ptr<const std::vector<uint32_t>> displayColorSrc;
    };
    std::unordered_map<uint64_t, BuiltGeom> dedupGeom;

    uint32_t totalTris = 0;
    for (const auto& m : meshes) {
        BuiltGeom bg{};
        auto dit = (m.geometryKey != 0) ? dedupGeom.find(m.geometryKey) : dedupGeom.end();
        if (dit != dedupGeom.end()) {
            bg = dit->second;
        } else {
            const uint32_t origVCount = static_cast<uint32_t>(m.positions.size() / 3);
            const uint32_t origICount = static_cast<uint32_t>(m.indices.size());
            if (origVCount < 3 || origICount < 3 || (origICount % 3) != 0) continue;
            std::vector<float> finalPos;
            std::vector<float> finalNorms;
            std::vector<float> finalUvs;
            std::vector<float> finalUvs1;
            std::vector<uint32_t> finalIdx;
            std::vector<uint32_t> finalDcSrc;

            const bool hasUvs = (m.uvs.size() == size_t(origVCount) * 2);
            const bool hasUvs1 = (m.uvs1.size() == size_t(origVCount) * 2);
            const bool hasNorms = (m.normals.size() == m.positions.size());
            const bool hasDc = (m.displayColors && m.displayColors->size() == size_t(origVCount) * 3);

            // Scale-safe bbox normalization when a mesh genuinely lacks UV primvars
            // (prevents 50x-1000x over-tiling on cm/mm-authored local-space assets).
            float autoUvScale = 0.5f;
            float autoUvCx = 0.0f, autoUvCy = 0.0f, autoUvCz = 0.0f;
            if (!hasUvs && origVCount > 0) {
                float minX = m.positions[0], maxX = m.positions[0];
                float minY = m.positions[1], maxY = m.positions[1];
                float minZ = m.positions[2], maxZ = m.positions[2];
                for (uint32_t v = 1; v < origVCount; ++v) {
                    const float x = m.positions[v * 3 + 0];
                    const float y = m.positions[v * 3 + 1];
                    const float z = m.positions[v * 3 + 2];
                    if (x < minX) minX = x;
                    if (x > maxX) maxX = x;
                    if (y < minY) minY = y;
                    if (y > maxY) maxY = y;
                    if (z < minZ) minZ = z;
                    if (z > maxZ) maxZ = z;
                }
                const float maxExt = std::max(maxX - minX, std::max(maxY - minY, maxZ - minZ));
                if (maxExt > 1e-4f) {
                    autoUvScale = 1.0f / maxExt;
                    autoUvCx = 0.5f * (minX + maxX);
                    autoUvCy = 0.5f * (minY + maxY);
                    autoUvCz = 0.5f * (minZ + maxZ);
                }
            }

            if (hasNorms) {
                finalPos = m.positions;
                finalNorms = m.normals;
                finalIdx = m.indices;
                if (hasDc) {
                    finalDcSrc.resize(origVCount);
                    for (uint32_t v = 0; v < origVCount; ++v) finalDcSrc[v] = v;
                }
                if (hasUvs) {
                    finalUvs = m.uvs;
                } else {
                    finalUvs.resize(size_t(origVCount) * 2, 0.0f);
                    for (uint32_t v = 0; v < origVCount; ++v) {
                        computeAutoUv(
                            finalPos[v * 3 + 0], finalPos[v * 3 + 1], finalPos[v * 3 + 2],
                            finalNorms[v * 3 + 0], finalNorms[v * 3 + 1], finalNorms[v * 3 + 2],
                            finalUvs[v * 2 + 0], finalUvs[v * 2 + 1],
                            autoUvScale, autoUvCx, autoUvCy, autoUvCz);
                    }
                }
                finalUvs1 = hasUvs1 ? m.uvs1 : finalUvs;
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
                    if (len > 1e-9f) faceN[ti] = {nx / len, ny / len, nz / len};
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
                        if (d < 0.75f) { hasSharpCrease = true; break; }
                    }
                }

                if (!hasSharpCrease) {
                    finalPos = m.positions;
                    finalNorms = std::move(avgN);
                    finalIdx = m.indices;
                    if (hasDc) {
                        finalDcSrc.resize(origVCount);
                        for (uint32_t v = 0; v < origVCount; ++v) finalDcSrc[v] = v;
                    }
                    if (hasUvs) {
                        finalUvs = m.uvs;
                    } else {
                        finalUvs.resize(size_t(origVCount) * 2, 0.0f);
                        for (uint32_t v = 0; v < origVCount; ++v) {
                            computeAutoUv(
                                finalPos[v * 3 + 0], finalPos[v * 3 + 1], finalPos[v * 3 + 2],
                                finalNorms[v * 3 + 0], finalNorms[v * 3 + 1], finalNorms[v * 3 + 2],
                                finalUvs[v * 2 + 0], finalUvs[v * 2 + 1]);
                        }
                    }
                    finalUvs1 = hasUvs1 ? m.uvs1 : finalUvs;
                } else {
                    finalPos.reserve(triCount * 9);
                    finalNorms.reserve(triCount * 9);
                    finalUvs.reserve(triCount * 6);
                    finalUvs1.reserve(triCount * 6);
                    finalIdx.reserve(triCount * 3);
                    if (hasDc) finalDcSrc.reserve(triCount * 3);
                    for (uint32_t ti = 0; ti < triCount; ++ti) {
                        const auto& fn = faceN[ti];
                        for (uint32_t k = 0; k < 3; ++k) {
                            const uint32_t vi = m.indices[ti * 3 + k];
                            if (vi >= origVCount) continue;
                            const float px = m.positions[vi * 3 + 0];
                            const float py = m.positions[vi * 3 + 1];
                            const float pz = m.positions[vi * 3 + 2];
                            finalPos.push_back(px);
                            finalPos.push_back(py);
                            finalPos.push_back(pz);

                            const float ax = avgN[vi * 3 + 0], ay = avgN[vi * 3 + 1], az = avgN[vi * 3 + 2];
                            const float d = fn[0] * ax + fn[1] * ay + fn[2] * az;
                            const float nx = (d >= 0.75f) ? ax : fn[0];
                            const float ny = (d >= 0.75f) ? ay : fn[1];
                            const float nz = (d >= 0.75f) ? az : fn[2];
                            finalNorms.push_back(nx);
                            finalNorms.push_back(ny);
                            finalNorms.push_back(nz);

                            float u0Val = 0.0f, v0Val = 0.0f;
                            if (hasUvs) {
                                u0Val = m.uvs[vi * 2 + 0];
                                v0Val = m.uvs[vi * 2 + 1];
                            } else {
                                computeAutoUv(
                                    px, py, pz, nx, ny, nz, u0Val, v0Val,
                                    autoUvScale, autoUvCx, autoUvCy, autoUvCz);
                            }
                            finalUvs.push_back(u0Val);
                            finalUvs.push_back(v0Val);
                            if (hasUvs1) {
                                finalUvs1.push_back(m.uvs1[vi * 2 + 0]);
                                finalUvs1.push_back(m.uvs1[vi * 2 + 1]);
                            } else {
                                finalUvs1.push_back(u0Val);
                                finalUvs1.push_back(v0Val);
                            }
                            if (hasDc) finalDcSrc.push_back(vi);
                            finalIdx.push_back(static_cast<uint32_t>(finalIdx.size()));
                        }
                    }
                }
            }

            const uint32_t vCount = static_cast<uint32_t>(finalPos.size() / 3);
            const uint32_t iCount = static_cast<uint32_t>(finalIdx.size());
            if (vCount < 3 || iCount < 3 || (iCount % 3) != 0) continue;

            bg.vertexOffset = static_cast<uint32_t>(allVerts4.size() / 4);
            bg.indexOffset = static_cast<uint32_t>(allIndices.size());
            bg.vertCount = vCount;
            bg.triCount = iCount / 3;

            allVerts4.reserve(allVerts4.size() + vCount * 4);
            allNorms4.reserve(allNorms4.size() + vCount * 4);
            allUvs1.reserve(allUvs1.size() + vCount * 2);
            allDisplayColors4.reserve(allDisplayColors4.size() + vCount * 4);
            for (uint32_t v = 0; v < vCount; ++v) {
                allVerts4.push_back(finalPos[v * 3 + 0]);
                allVerts4.push_back(finalPos[v * 3 + 1]);
                allVerts4.push_back(finalPos[v * 3 + 2]);
                allVerts4.push_back(finalUvs[v * 2 + 0]);

                allNorms4.push_back(finalNorms[v * 3 + 0]);
                allNorms4.push_back(finalNorms[v * 3 + 1]);
                allNorms4.push_back(finalNorms[v * 3 + 2]);
                allNorms4.push_back(finalUvs[v * 2 + 1]);

                allUvs1.push_back(finalUvs1[v * 2 + 0]);
                allUvs1.push_back(finalUvs1[v * 2 + 1]);

                if (hasDc && v < finalDcSrc.size()) {
                    const uint32_t sv = finalDcSrc[v];
                    const auto& dcs = *m.displayColors;
                    allDisplayColors4.push_back(dcs[sv * 3 + 0]);
                    allDisplayColors4.push_back(dcs[sv * 3 + 1]);
                    allDisplayColors4.push_back(dcs[sv * 3 + 2]);
                    allDisplayColors4.push_back(1.0f);
                } else {
                    allDisplayColors4.push_back(1.0f);
                    allDisplayColors4.push_back(1.0f);
                    allDisplayColors4.push_back(1.0f);
                    allDisplayColors4.push_back(1.0f);
                }
            }
            if (hasDc && finalDcSrc.size() == vCount) {
                bg.displayColorSrc = std::make_shared<std::vector<uint32_t>>(std::move(finalDcSrc));
            }
            allIndices.insert(allIndices.end(), finalIdx.begin(), finalIdx.end());

            const uint32_t clampedMatId = std::min<uint32_t>(m.materialId, static_cast<uint32_t>(mats.size() - 1));
            if (m.triMaterialIds && m.triMaterialIds->size() == bg.triCount) {
                allTriMats.reserve(allTriMats.size() + bg.triCount);
                for (uint32_t tm : *m.triMaterialIds) {
                    allTriMats.push_back(std::min<uint32_t>(tm, static_cast<uint32_t>(mats.size() - 1)));
                }
            } else {
                allTriMats.insert(allTriMats.end(), bg.triCount, clampedMatId);
            }

            BlasEntry blasEntry = buildBlas(finalPos.data(), vCount, finalIdx.data(), iCount, m.deformable);
            bg.blasIndex = static_cast<uint32_t>(blases_.size());
            bg.blasAddress = blasEntry.as.address;
            blases_.push_back(std::move(blasEntry));
            stats_.blasBuilds += 1;

            if (m.geometryKey != 0) {
                dedupGeom[m.geometryKey] = bg;
            }
        }

        const uint32_t instId = static_cast<uint32_t>(instInfos.size());
        const uint32_t instFlags = instanceInfoFlags(m);
        GpuInstanceData info = makeInstanceInfo(
            bg.indexOffset, bg.vertexOffset, m.materialId, mats.size(), instFlags, m.transform, m.transform, m.primId, m.instanceId);
        instInfos.push_back(info);

        VkAccelerationStructureInstanceKHR vkInst{};
        std::memcpy(vkInst.transform.matrix, m.transform, sizeof(float) * 12);
        vkInst.instanceCustomIndex = instId & 0x00FFFFFFu;
        vkInst.mask = 0xFF;
        vkInst.instanceShaderBindingTableRecordOffset = 0;
        vkInst.flags = instanceFlagsForMesh(m, mats);
        vkInst.accelerationStructureReference = bg.blasAddress;
        vkInstances.push_back(vkInst);

        CachedInstLayout layout{};
        layout.geometryKey = m.geometryKey;
        layout.vertexOffset = bg.vertexOffset;
        layout.indexOffset = bg.indexOffset;
        layout.vertCount = bg.vertCount;
        layout.triCount = bg.triCount;
        layout.blasIndex = bg.blasIndex;
        layout.blasAddress = bg.blasAddress;
        layout.vkFlags = vkInst.flags;
        layout.lastMaterialId = m.materialId;
        layout.hasTriMaterials = (m.triMaterialIds && !m.triMaterialIds->empty());
        layout.lastTriMatPtr = m.triMaterialIds;
        layout.lastDisplayColorsPtr = m.displayColors;
        layout.displayColorSrc = bg.displayColorSrc;
        std::memcpy(layout.prevTransform.data(), m.transform, sizeof(float) * 12);
        cachedInstLayout_.push_back(std::move(layout));
        totalTris += bg.triCount;
    }

    if (vkInstances.empty()) {
        const float dummyV[9] = {0, 0, -1e6f, 0.001f, 0, -1e6f, 0, 0.001f, -1e6f};
        const uint32_t dummyI[3] = {0, 1, 2};
        for (int v = 0; v < 3; ++v) {
            allVerts4.insert(allVerts4.end(), {dummyV[v * 3], dummyV[v * 3 + 1], dummyV[v * 3 + 2], 0.0f});
            allNorms4.insert(allNorms4.end(), {0.0f, 0.0f, 1.0f, 0.0f});
            allUvs1.insert(allUvs1.end(), {0.0f, 0.0f});
            allDisplayColors4.insert(allDisplayColors4.end(), {1.0f, 1.0f, 1.0f, 1.0f});
        }
        allIndices.insert(allIndices.end(), {0, 1, 2});
        allTriMats.push_back(0u);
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

    const uint32_t emissiveMeshLightCount = appendEmissiveMeshLights(meshes, mats, lts);
    sceneHasMeshLights_ = (emissiveMeshLightCount > 0u);
    lightCount_ = static_cast<uint32_t>(lts.size());
    if (lts.empty()) {
        GpuLightData dummy{};
        dummy.sizeParams[3] = 0.0f;
        lts.push_back(dummy);
    }

    std::vector<float> lightCdf = buildLightCdfTable(lts, lightCdfReady_);
    verticesBuf_ = makeUploadSsbo(allVerts4.data(), allVerts4.size() * sizeof(float));
    normalsBuf_ = makeUploadSsbo(allNorms4.data(), allNorms4.size() * sizeof(float));
    uv1Buf_ = makeUploadSsbo(allUvs1.data(), allUvs1.size() * sizeof(float));
    indicesBuf_ = makeUploadSsbo(allIndices.data(), allIndices.size() * sizeof(uint32_t));
    triMaterialsBuf_ = makeUploadSsbo(allTriMats.data(), allTriMats.size() * sizeof(uint32_t));
    displayColorsBuf_ = makeUploadSsbo(allDisplayColors4.data(), allDisplayColors4.size() * sizeof(float));
    instancesBuf_ = makeUploadSsbo(instInfos.data(), instInfos.size() * sizeof(GpuInstanceData));
    curInstInfos_ = std::move(instInfos);
    hasMotionPrevTransforms_ = false;
    materialsBuf_ = makeUploadSsbo(mats.data(), mats.size() * sizeof(GpuMaterialData));
    lightsBuf_ = makeUploadSsbo(lts.data(), lts.size() * sizeof(GpuLightData));
    lightCdfBuf_ = makeUploadSsbo(lightCdf.data(), lightCdf.size() * sizeof(float));
    lastMaterials_ = mats;
    lastLights_ = lts;
    lastDomeTint_ = domeTint_;
    lastDomeEnvToWorld_ = domeEnvToWorld_;
    lastDomeHasExplicitOffset_ = domeHasExplicitOffset_;
    hasPrevFrame_ = false;
    hasPrevReservoirs_ = false;
    hasPrevGiReservoirs_ = false;
    prevFrameWasTemporal_ = false;
    rcNeedsReset_ = true;
    taauHasPrev_ = false;
    exposureNeedsReset_ = true;

    sceneReady_ = true;
    frameIndex_ = 0;
    stats_.meshCount = static_cast<uint32_t>(meshes.size());
    stats_.triangleCount = totalTris;
    stats_.accumulatedSamples = 0;

    if (width_ > 0 && height_ > 0) {
        updateDescriptors();
    }
}

void PathTracerEngine::computeAutoUv(
    float px, float py, float pz, float nx, float ny, float nz, float& u, float& v,
    float scale, float cx, float cy, float cz) {
    // Scale-safe tri-planar box projection fallback when USD mesh lacks explicit UV primvars
    const float lx = px - cx;
    const float ly = py - cy;
    const float lz = pz - cz;
    const float ax = std::abs(nx), ay = std::abs(ny), az = std::abs(nz);
    if (az >= ax && az >= ay) {
        u = lx * scale + 0.5f;
        v = ly * scale + 0.5f;
    } else if (ax >= ay) {
        u = ly * scale + 0.5f;
        v = lz * scale + 0.5f;
    } else {
        u = lx * scale + 0.5f;
        v = lz * scale + 0.5f;
    }
}

uint32_t PathTracerEngine::instanceInfoFlags(const MeshInput& m) {
    uint32_t flags = 0u;
    if (m.displayColors && !m.displayColors->empty()) {
        flags |= 1u | (m.materialBound ? 0u : 2u);
    }
    const size_t nVerts = m.positions.size() / 3u;
    if (nVerts > 0 && m.uvs1.size() == nVerts * 2u) {
        flags |= 4u;
    }
    if (m.triMaterialIds && !m.triMaterialIds->empty()) {
        flags |= 8u;
    }
    return flags;
}

VkGeometryInstanceFlagsKHR PathTracerEngine::instanceFlagsForMesh(
    const MeshInput& m,
    const std::vector<GpuMaterialData>& mats) {
    VkGeometryInstanceFlagsKHR flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
    if (mats.empty()) return flags;
    const uint32_t maxMid = static_cast<uint32_t>(mats.size() - 1u);
    const uint32_t primaryMid = std::min<uint32_t>(m.materialId, maxMid);
    bool hasCutout = ((mats[primaryMid].opacityFlags & 1u) != 0u);
    if (!hasCutout && m.triMaterialIds) {
        for (uint32_t tm : *m.triMaterialIds) {
            const uint32_t mid = std::min<uint32_t>(tm, maxMid);
            if ((mats[mid].opacityFlags & 1u) != 0u) {
                hasCutout = true;
                break;
            }
        }
    }
    if (hasCutout) {
        flags |= VK_GEOMETRY_INSTANCE_FORCE_NO_OPAQUE_BIT_KHR;
    }
    return flags;
}

GpuInstanceData PathTracerEngine::makeInstanceInfo(
    uint32_t indexOffset,
    uint32_t vertexOffset,
    uint32_t materialId,
    size_t matCount,
    uint32_t flags,
    const float transform[12],
    const float prevTransform[12],
    int32_t primId,
    int32_t instanceId) {
    GpuInstanceData info{};
    info.indexOffset = indexOffset;
    info.vertexOffset = vertexOffset;
    info.materialId = std::min<uint32_t>(materialId, static_cast<uint32_t>(matCount - 1));
    info.flags = flags;
    computeNormalMatrix3x3(transform, info.normalRow0, info.normalRow1, info.normalRow2);
    info.normalRow0[3] = static_cast<float>(primId);
    info.normalRow1[3] = static_cast<float>(instanceId);
    std::memcpy(info.modelRow0, transform + 0, sizeof(float) * 4);
    std::memcpy(info.modelRow1, transform + 4, sizeof(float) * 4);
    std::memcpy(info.modelRow2, transform + 8, sizeof(float) * 4);
    const float* prevXf = prevTransform ? prevTransform : transform;
    std::memcpy(info.prevModelRow0, prevXf + 0, sizeof(float) * 4);
    std::memcpy(info.prevModelRow1, prevXf + 4, sizeof(float) * 4);
    std::memcpy(info.prevModelRow2, prevXf + 8, sizeof(float) * 4);
    return info;
}

void PathTracerEngine::computeNormalMatrix3x3(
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

uint32_t PathTracerEngine::appendEmissiveMeshLights(
    const std::vector<MeshInput>& meshes,
    const std::vector<GpuMaterialData>& mats,
    std::vector<GpuLightData>& lts) {
    if (mats.empty() || lts.size() >= 512u) return 0u;
    const size_t maxAdd = std::min<size_t>(256u, 512u - lts.size());
    struct EmTri {
        GpuLightData light;
        double power = 0.0;
    };
    std::vector<EmTri> cands;
    const uint32_t maxMid = static_cast<uint32_t>(mats.size() - 1u);
    for (const auto& m : meshes) {
        if (m.positions.size() < 9 || m.indices.size() < 3) continue;
        const uint32_t triCount = static_cast<uint32_t>(m.indices.size() / 3u);
        const uint32_t vCount = static_cast<uint32_t>(m.positions.size() / 3u);
        const uint32_t primaryMid = std::min<uint32_t>(m.materialId, maxMid);
        bool hasSub = (m.triMaterialIds && m.triMaterialIds->size() == triCount);
        if (!hasSub && mats[primaryMid].emissiveStrength[3] <= 0.0f) continue;

        const float* x = m.transform;
        auto xformPt = [x](const float* p, float out[3]) {
            out[0] = x[0] * p[0] + x[1] * p[1] + x[2] * p[2] + x[3];
            out[1] = x[4] * p[0] + x[5] * p[1] + x[6] * p[2] + x[7];
            out[2] = x[8] * p[0] + x[9] * p[1] + x[10] * p[2] + x[11];
        };

        for (uint32_t t = 0; t < triCount; ++t) {
            const uint32_t mid = hasSub
                ? std::min<uint32_t>((*m.triMaterialIds)[t], maxMid)
                : primaryMid;
            const auto& mat = mats[mid];
            const float str = mat.emissiveStrength[3];
            if (str <= 1e-4f) continue;
            const float er = mat.emissiveStrength[0];
            const float eg = mat.emissiveStrength[1];
            const float eb = mat.emissiveStrength[2];
            const double lum = 0.2126 * double(er) + 0.7152 * double(eg) + 0.0722 * double(eb);
            if (lum <= 1e-4) continue;

            const uint32_t i0 = m.indices[t * 3 + 0];
            const uint32_t i1 = m.indices[t * 3 + 1];
            const uint32_t i2 = m.indices[t * 3 + 2];
            if (i0 >= vCount || i1 >= vCount || i2 >= vCount) continue;

            float p0[3], p1[3], p2[3];
            xformPt(&m.positions[i0 * 3], p0);
            xformPt(&m.positions[i1 * 3], p1);
            xformPt(&m.positions[i2 * 3], p2);

            const float e1[3] = {p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
            const float e2[3] = {p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]};
            const float cx = e1[1] * e2[2] - e1[2] * e2[1];
            const float cy = e1[2] * e2[0] - e1[0] * e2[2];
            const float cz = e1[0] * e2[1] - e1[1] * e2[0];
            const float area = 0.5f * std::sqrt(cx * cx + cy * cy + cz * cz);
            if (area <= 1e-6f) continue;

            GpuLightData gl{};
            gl.posDirType[0] = p0[0]; gl.posDirType[1] = p0[1]; gl.posDirType[2] = p0[2];
            gl.posDirType[3] = 7.0f;
            gl.colorIntensity[0] = er; gl.colorIntensity[1] = eg; gl.colorIntensity[2] = eb;
            gl.colorIntensity[3] = str;
            gl.sizeParams[0] = area;
            gl.sizeParams[1] = 0.0f;
            gl.sizeParams[2] = 0.0f;
            gl.sizeParams[3] = 1.0f;
            gl.rightVec[0] = e1[0]; gl.rightVec[1] = e1[1]; gl.rightVec[2] = e1[2]; gl.rightVec[3] = 0.0f;
            gl.upVec[0] = e2[0]; gl.upVec[1] = e2[1]; gl.upVec[2] = e2[2]; gl.upVec[3] = 0.0f;
            cands.push_back(EmTri{gl, double(area) * lum * double(str)});
            if (cands.size() >= 4096u) break;
        }
        if (cands.size() >= 4096u) break;
    }
    if (cands.empty()) return 0u;
    if (cands.size() > maxAdd) {
        std::partial_sort(
            cands.begin(), cands.begin() + static_cast<ptrdiff_t>(maxAdd), cands.end(),
            [](const EmTri& a, const EmTri& b) { return a.power > b.power; });
        cands.resize(maxAdd);
    }
    for (const auto& c : cands) {
        lts.push_back(c.light);
    }
    return static_cast<uint32_t>(cands.size());
}

std::vector<float> PathTracerEngine::buildLightCdfTable(
    const std::vector<GpuLightData>& lts,
    bool& readyOut) {
    const size_t n = lts.size();
    readyOut = false;
    if (n == 0) return {1.0f, 1.0f};
    std::vector<double> weights(n, 0.0);
    double totalW = 0.0;
    constexpr double kPi = 3.14159265358979323846;
    for (size_t i = 0; i < n; ++i) {
        const auto& L = lts[i];
        if (L.sizeParams[3] < 0.5f) continue;
        const int ltype = static_cast<int>(L.posDirType[3] + 0.5f);
        if (ltype == 4) continue;
        const double lum = std::max(
            0.2126 * double(L.colorIntensity[0]) +
            0.7152 * double(L.colorIntensity[1]) +
            0.0722 * double(L.colorIntensity[2]),
            1e-4);
        const double inten = std::max(double(L.colorIntensity[3]), 0.0);
        double areaFactor = 1.0;
        if (ltype == 0) {
            areaFactor = 4.0;
        } else if (ltype == 1 || ltype == 3) {
            const double r = std::max(double(L.sizeParams[0]), 0.05);
            areaFactor = std::max(kPi * r * r, 0.05);
        } else if (ltype == 2 || ltype == 6) {
            const double w = std::max(double(L.sizeParams[0]), 0.05);
            const double h = std::max(double(L.sizeParams[1]), 0.05);
            areaFactor = std::max(w * h, 0.05);
        } else if (ltype == 5) {
            const double r = std::max(double(L.sizeParams[0]), 0.02);
            const double len = std::max(double(L.sizeParams[1]), 0.05);
            areaFactor = std::max(kPi * r * len, 0.05);
        } else if (ltype == 7) {
            areaFactor = std::max(double(L.sizeParams[0]), 1e-3);
        }
        const double w = lum * inten * areaFactor;
        weights[i] = w;
        totalW += w;
    }
    std::vector<float> table(n * 2u, 0.0f);
    if (totalW <= 1e-12) {
        const float pmf = 1.0f / float(n);
        for (size_t i = 0; i < n; ++i) {
            table[i * 2 + 0] = float(i + 1) / float(n);
            table[i * 2 + 1] = pmf;
        }
        table[(n - 1) * 2 + 0] = 1.0f;
        readyOut = true;
        return table;
    }
    double accum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double pmf = weights[i] / totalW;
        accum += pmf;
        table[i * 2 + 0] = static_cast<float>(accum);
        table[i * 2 + 1] = static_cast<float>(pmf);
    }
    table[(n - 1) * 2 + 0] = 1.0f;
    readyOut = true;
    return table;
}

void PathTracerEngine::updateTransformsMaterialsLightsFast(
    const std::vector<MeshInput>& meshes,
    const std::vector<GpuMaterialData>& mats,
    const std::vector<GpuLightData>& ltsIn) {
    std::vector<GpuLightData> lts = ltsIn;
    const uint32_t emissiveMeshLightCount = appendEmissiveMeshLights(meshes, mats, lts);
    sceneHasMeshLights_ = (emissiveMeshLightCount > 0u);
    lightCount_ = static_cast<uint32_t>(lts.size());
    if (lts.empty()) {
        GpuLightData dummy{};
        dummy.sizeParams[3] = 0.0f;
        lts.push_back(dummy);
    }
    const uint32_t count = static_cast<uint32_t>(meshes.size());
    std::vector<GpuInstanceData> instInfos;
    std::vector<VkAccelerationStructureInstanceKHR> vkInstances;
    instInfos.reserve(count);
    vkInstances.reserve(count);

    const uint32_t maxMid = static_cast<uint32_t>(mats.size() - 1u);
    auto* triMatDst = static_cast<uint32_t*>(triMaterialsBuf_.mapped);
    const size_t totalTriSlots = triMaterialsBuf_.size / sizeof(uint32_t);
    auto* dcDst = static_cast<float*>(displayColorsBuf_.mapped);
    const size_t totalVertSlots = displayColorsBuf_.size / (4u * sizeof(float));

    size_t lastWrittenTriBase = SIZE_MAX;
    uint32_t lastWrittenVertOffset = UINT32_MAX;
    bool triMatDirty = false;
    bool dcDirty = false;
    bool anyTransformChanged = false;
    bool anyInstMetaChanged = false;
    const bool haveCurInstInfos = (curInstInfos_.size() == size_t(count));
    for (uint32_t i = 0; i < count; ++i) {
        const auto& m = meshes[i];
        auto& lay = cachedInstLayout_[i];
        const uint32_t instFlags = instanceInfoFlags(m);
        const VkGeometryInstanceFlagsKHR newVkFlags = instanceFlagsForMesh(m, mats);
        if (!anyTransformChanged) {
            for (int k = 0; k < 12; ++k) {
                if (std::abs(m.transform[k] - lay.prevTransform[k]) > 1e-6f) {
                    anyTransformChanged = true;
                    break;
                }
            }
        }
        if (!anyInstMetaChanged) {
            if (m.materialId != lay.lastMaterialId || newVkFlags != lay.vkFlags) {
                anyInstMetaChanged = true;
            } else if (haveCurInstInfos) {
                const auto& ci = curInstInfos_[i];
                if (ci.flags != instFlags ||
                    ci.normalRow0[3] != float(m.primId) ||
                    ci.normalRow1[3] != float(m.instanceId)) {
                    anyInstMetaChanged = true;
                }
            } else {
                anyInstMetaChanged = true;
            }
        }
        instInfos.push_back(makeInstanceInfo(
            lay.indexOffset, lay.vertexOffset, m.materialId, mats.size(), instFlags,
            m.transform, lay.prevTransform.data(), m.primId, m.instanceId));

        // Keep per-triangle material SSBO synchronized ONLY for instances with per-triangle GeomSubsets
        // (instances without GeomSubsets read inst.materialId directly, allowing shared BLASes with distinct materials)
        const bool curHasTriMats = (m.triMaterialIds && m.triMaterialIds->size() == lay.triCount);
        const bool triMatPtrChanged = (m.triMaterialIds != lay.lastTriMatPtr);
        const bool subsetChanged = curHasTriMats && (triMatPtrChanged || !lay.hasTriMaterials);
        const size_t triBase = lay.indexOffset / 3u;
        if (subsetChanged && triMatDst && triBase != lastWrittenTriBase && triBase + lay.triCount <= totalTriSlots) {
            lastWrittenTriBase = triBase;
            triMatDirty = true;
            for (uint32_t t = 0; t < lay.triCount; ++t) {
                triMatDst[triBase + t] = std::min<uint32_t>((*m.triMaterialIds)[t], maxMid);
            }
        }
        lay.lastMaterialId = m.materialId;
        lay.hasTriMaterials = curHasTriMats;
        lay.lastTriMatPtr = m.triMaterialIds;

        // Keep per-vertex displayColor SSBO synchronized ONLY when displayColors actually changes
        const bool dcPtrChanged = (m.displayColors != lay.lastDisplayColorsPtr);
        if (dcPtrChanged && dcDst && lay.vertexOffset != lastWrittenVertOffset &&
            size_t(lay.vertexOffset) + lay.vertCount <= totalVertSlots) {
            lastWrittenVertOffset = lay.vertexOffset;
            const bool hasDc = (m.displayColors && !m.displayColors->empty() &&
                                lay.displayColorSrc && lay.displayColorSrc->size() == lay.vertCount);
            if (hasDc) {
                dcDirty = true;
                const auto& dcs = *m.displayColors;
                const size_t inVerts = dcs.size() / 3u;
                for (uint32_t v = 0; v < lay.vertCount; ++v) {
                    const uint32_t sv = (*lay.displayColorSrc)[v];
                    const size_t outIdx = (size_t(lay.vertexOffset) + v) * 4u;
                    if (sv < inVerts) {
                        dcDst[outIdx + 0] = dcs[sv * 3 + 0];
                        dcDst[outIdx + 1] = dcs[sv * 3 + 1];
                        dcDst[outIdx + 2] = dcs[sv * 3 + 2];
                        dcDst[outIdx + 3] = 1.0f;
                    } else {
                        dcDst[outIdx + 0] = 1.0f;
                        dcDst[outIdx + 1] = 1.0f;
                        dcDst[outIdx + 2] = 1.0f;
                        dcDst[outIdx + 3] = 1.0f;
                    }
                }
            }
        }
        lay.lastDisplayColorsPtr = m.displayColors;
        lay.vkFlags = newVkFlags;

        VkAccelerationStructureInstanceKHR vkInst{};
        std::memcpy(vkInst.transform.matrix, m.transform, sizeof(float) * 12);
        vkInst.instanceCustomIndex = i & 0x00FFFFFFu;
        vkInst.mask = 0xFF;
        vkInst.instanceShaderBindingTableRecordOffset = 0;
        vkInst.flags = newVkFlags;
        vkInst.accelerationStructureReference = lay.blasAddress;
        vkInstances.push_back(vkInst);
    }

    const bool matsChanged = (mats.size() != lastMaterials_.size()) ||
        (!mats.empty() && std::memcmp(mats.data(), lastMaterials_.data(), mats.size() * sizeof(GpuMaterialData)) != 0);
    const bool lightsChanged = (lts.size() != lastLights_.size()) ||
        (!lts.empty() && std::memcmp(lts.data(), lastLights_.data(), lts.size() * sizeof(GpuLightData)) != 0) ||
        (domeTint_ != lastDomeTint_) ||
        (domeEnvToWorld_ != lastDomeEnvToWorld_) ||
        (domeHasExplicitOffset_ != lastDomeHasExplicitOffset_);

    // No-op Hydra/Fabric resync guard: if transforms, instance metadata, subset/vertex colors,
    // materials, and lights are all identical, preserve progressive accumulation & skip TLAS rebuild!
    if (!anyTransformChanged && !anyInstMetaChanged && !triMatDirty && !dcDirty && !matsChanged && !lightsChanged) {
        return;
    }

    for (uint32_t i = 0; i < count; ++i) {
        std::memcpy(cachedInstLayout_[i].prevTransform.data(), meshes[i].transform, sizeof(float) * 12);
    }

    // Update instance SSBO + changed material/color SSBOs + TLAS in place (no reallocation!)
    if (triMatDirty) flush(triMaterialsBuf_);
    if (dcDirty) flush(displayColorsBuf_);
    std::memcpy(instancesBuf_.mapped, instInfos.data(), size_t(count) * sizeof(GpuInstanceData));
    flush(instancesBuf_);
    curInstInfos_ = std::move(instInfos);
    hasMotionPrevTransforms_ = true;

    bool descriptorsNeedUpdate = false;
    const VkDeviceSize matBytes = mats.size() * sizeof(GpuMaterialData);
    if (matBytes <= materialsBuf_.size) {
        std::memcpy(materialsBuf_.mapped, mats.data(), matBytes);
        flush(materialsBuf_);
    } else {
        vkDeviceWaitIdle(device_);
        freeBuffer(materialsBuf_);
        materialsBuf_ = makeUploadSsbo(mats.data(), matBytes);
        descriptorsNeedUpdate = true;
    }

    if (matsChanged || lightsChanged) {
        hasPrevFrame_ = false;
        hasPrevReservoirs_ = false;
        hasPrevGiReservoirs_ = false;
        prevFrameWasTemporal_ = false;
        lastMaterials_ = mats;
        lastLights_ = lts;
        lastDomeTint_ = domeTint_;
        lastDomeEnvToWorld_ = domeEnvToWorld_;
        lastDomeHasExplicitOffset_ = domeHasExplicitOffset_;
    }

    const VkDeviceSize ltBytes = lts.size() * sizeof(GpuLightData);
    if (ltBytes <= lightsBuf_.size) {
        std::memcpy(lightsBuf_.mapped, lts.data(), ltBytes);
        flush(lightsBuf_);
    } else {
        vkDeviceWaitIdle(device_);
        freeBuffer(lightsBuf_);
        lightsBuf_ = makeUploadSsbo(lts.data(), ltBytes);
        descriptorsNeedUpdate = true;
    }

    std::vector<float> lightCdf = buildLightCdfTable(lts, lightCdfReady_);
    const VkDeviceSize cdfBytes = lightCdf.size() * sizeof(float);
    if (cdfBytes <= lightCdfBuf_.size && lightCdfBuf_.mapped) {
        std::memcpy(lightCdfBuf_.mapped, lightCdf.data(), cdfBytes);
        flush(lightCdfBuf_);
    } else {
        vkDeviceWaitIdle(device_);
        freeBuffer(lightCdfBuf_);
        lightCdfBuf_ = makeUploadSsbo(lightCdf.data(), cdfBytes);
        descriptorsNeedUpdate = true;
    }

    // Rebuild TLAS in-place only when transforms/flags actually changed (zero allocations!)
    if (anyTransformChanged || anyInstMetaChanged) {
        rebuildTlasInPlace(vkInstances);
        stats_.tlasOnlyUpdates += 1;
    }

    if (descriptorsNeedUpdate && width_ > 0 && height_ > 0) {
        updateDescriptors();
    }
    frameIndex_ = 0;
    stats_.accumulatedSamples = 0;
}

void PathTracerEngine::rebuildTlasInPlace(const std::vector<VkAccelerationStructureInstanceKHR>& vkInstances) {
    const uint32_t count = static_cast<uint32_t>(vkInstances.size());
    const VkDeviceSize neededBytes = VkDeviceSize(count) * sizeof(VkAccelerationStructureInstanceKHR);
    if (tlas_.handle == VK_NULL_HANDLE || !tlasInstancesBuf_.mapped || neededBytes > tlasInstancesBuf_.size ||
        tlasScratchBuf_.buffer == VK_NULL_HANDLE) {
        buildTlas(vkInstances);
        if (width_ > 0 && height_ > 0) {
            updateDescriptors();
        }
        return;
    }
    std::memcpy(tlasInstancesBuf_.mapped, vkInstances.data(), static_cast<size_t>(neededBytes));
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
    tb.dstAccelerationStructure = tlas_.handle;
    tb.geometryCount = 1;
    tb.pGeometries = &tg;
    tb.scratchData.deviceAddress = addressOf(tlasScratchBuf_.buffer);

    VkAccelerationStructureBuildRangeInfoKHR tr{};
    tr.primitiveCount = count;
    const VkAccelerationStructureBuildRangeInfoKHR* trs[] = {&tr};

    beginCmd();
    cmdBuildAS_(cmd_, 1, &tb, trs);
    submitCmd();
}

void PathTracerEngine::destroyAS(AS& a) {
    if (a.handle && destroyAS_) destroyAS_(device_, a.handle, nullptr);
    a.handle = VK_NULL_HANDLE;
    freeBuffer(a.storage);
    a.address = 0;
}

PathTracerEngine::BlasEntry PathTracerEngine::buildBlas(
    const float* verts3,
    uint32_t vCount,
    const uint32_t* inds,
    uint32_t iCount,
    bool allowUpdate) {
    BlasEntry entry{};
    entry.vertCount = vCount;
    entry.indexCount = iCount;
    entry.allowUpdate = allowUpdate;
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
    const bool tryCompact = !allowUpdate && blasCompactionEnabled_ &&
        cmdWriteASProps_ != nullptr && cmdCopyAS_ != nullptr && primCount >= 64u;
    VkAccelerationStructureBuildGeometryInfoKHR build{
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
    build.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    build.flags = allowUpdate
        ? (VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR |
           VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR)
        : (VkBuildAccelerationStructureFlagsKHR(VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR) |
           (tryCompact
                ? VkBuildAccelerationStructureFlagsKHR(VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR)
                : VkBuildAccelerationStructureFlagsKHR(0)));
    build.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    build.geometryCount = 1;
    build.pGeometries = &geom;

    VkAccelerationStructureBuildSizesInfoKHR sz{
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    getASSizes_(device_, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &build, &primCount, &sz);
    entry.updateScratchSize = sz.updateScratchSize;
    stats_.blasUncompactedBytes += sz.accelerationStructureSize;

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

    VkQueryPool qpool = VK_NULL_HANDLE;
    if (tryCompact) {
        VkQueryPoolCreateInfo qp{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qp.queryType = VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR;
        qp.queryCount = 1;
        if (vkCreateQueryPool(device_, &qp, nullptr, &qpool) != VK_SUCCESS) {
            qpool = VK_NULL_HANDLE;
        }
    }

    beginCmd();
    if (qpool != VK_NULL_HANDLE) {
        vkCmdResetQueryPool(cmd_, qpool, 0, 1);
    }
    cmdBuildAS_(cmd_, 1, &build, ranges);
    if (qpool != VK_NULL_HANDLE) {
        VkMemoryBarrier qmb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        qmb.srcAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
        qmb.dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR;
        vkCmdPipelineBarrier(
            cmd_,
            VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
            VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
            0, 1, &qmb, 0, nullptr, 0, nullptr);
        cmdWriteASProps_(
            cmd_, 1, &entry.as.handle,
            VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR, qpool, 0);
    }
    submitCmd();
    freeBuffer(scratch);

    VkDeviceSize finalBytes = sz.accelerationStructureSize;
    if (qpool != VK_NULL_HANDLE) {
        VkDeviceSize compactedSize = 0;
        if (vkGetQueryPoolResults(
                device_, qpool, 0, 1, sizeof(compactedSize), &compactedSize,
                sizeof(compactedSize), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS &&
            compactedSize > 0 && compactedSize < sz.accelerationStructureSize) {
            AS compacted{};
            compacted.storage = makeBuffer(
                compactedSize,
                VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
                    VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                false, true);
            VkAccelerationStructureCreateInfoKHR cac{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
            cac.buffer = compacted.storage.buffer;
            cac.size = compactedSize;
            cac.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
            if (createAS_(device_, &cac, nullptr, &compacted.handle) == VK_SUCCESS) {
                VkCopyAccelerationStructureInfoKHR cp{VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_INFO_KHR};
                cp.src = entry.as.handle;
                cp.dst = compacted.handle;
                cp.mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR;
                beginCmd();
                cmdCopyAS_(cmd_, &cp);
                submitCmd();
                destroyAS(entry.as);
                entry.as = std::move(compacted);
                finalBytes = compactedSize;
            } else {
                destroyAS(compacted);
            }
        }
        vkDestroyQueryPool(device_, qpool, nullptr);
    }
    stats_.blasCompactedBytes += finalBytes;

    VkAccelerationStructureDeviceAddressInfoKHR bai{
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
    bai.accelerationStructure = entry.as.handle;
    entry.as.address = getASAddress_(device_, &bai);
    if (!entry.as.address) throw std::runtime_error("zero BLAS device address");
    return entry;
}

void PathTracerEngine::refitOrRebuildBlas(BlasEntry& entry) {
    VkAccelerationStructureGeometryTrianglesDataKHR tri{
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR};
    tri.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
    tri.vertexData.deviceAddress = addressOf(entry.verts.buffer);
    tri.vertexStride = 12;
    tri.maxVertex = entry.vertCount - 1;
    tri.indexType = VK_INDEX_TYPE_UINT32;
    tri.indexData.deviceAddress = addressOf(entry.inds.buffer);

    VkAccelerationStructureGeometryKHR geom{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
    geom.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
    geom.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
    geom.geometry.triangles = tri;

    uint32_t primCount = entry.indexCount / 3u;
    VkAccelerationStructureBuildGeometryInfoKHR build{
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
    build.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    build.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR |
        VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
    build.geometryCount = 1;
    build.pGeometries = &geom;

    VkAccelerationStructureBuildSizesInfoKHR sz{
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    getASSizes_(device_, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &build, &primCount, &sz);

    if (entry.allowUpdate && entry.as.handle != VK_NULL_HANDLE) {
        build.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR;
        build.srcAccelerationStructure = entry.as.handle;
        build.dstAccelerationStructure = entry.as.handle;
        const VkDeviceSize scratchBytes = std::max<VkDeviceSize>(sz.updateScratchSize, 256u);
        Buffer scratch = makeBuffer(
            scratchBytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            false, true);
        build.scratchData.deviceAddress = addressOf(scratch.buffer);
        VkAccelerationStructureBuildRangeInfoKHR range{};
        range.primitiveCount = primCount;
        const VkAccelerationStructureBuildRangeInfoKHR* ranges[] = {&range};
        beginCmd();
        cmdBuildAS_(cmd_, 1, &build, ranges);
        submitCmd();
        freeBuffer(scratch);
    } else {
        // Promote static BLAS to updatable BLAS on first deformation, then future calls take MODE_UPDATE_KHR!
        vkDeviceWaitIdle(device_);
        destroyAS(entry.as);
        entry.allowUpdate = true;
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
        check(createAS_(device_, &ac, nullptr, &entry.as.handle), "create updatable BLAS");
        Buffer scratch = makeBuffer(
            std::max<VkDeviceSize>(sz.buildScratchSize, 256u),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            false, true);
        build.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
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
    }
}

void PathTracerEngine::buildTlas(const std::vector<VkAccelerationStructureInstanceKHR>& vkInstances) {
    if (tlas_.handle != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(device_);
        destroyAS_(device_, tlas_.handle, nullptr);
        tlas_.handle = VK_NULL_HANDLE;
        freeBuffer(tlas_.storage);
        freeBuffer(tlasInstancesBuf_);
        freeBuffer(tlasScratchBuf_);
    }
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

void PathTracerEngine::destroyGpuTexture(GpuTexture& t) {
    if (t.view) vkDestroyImageView(device_, t.view, nullptr);
    if (t.image) vkDestroyImage(device_, t.image, nullptr);
    if (t.memory) vkFreeMemory(device_, t.memory, nullptr);
    t = GpuTexture{};
}

void PathTracerEngine::clearTextures() {
    for (auto& t : textures_) destroyGpuTexture(t);
    textures_.clear();
}

PathTracerEngine::GpuTexture PathTracerEngine::createGpuTexture(const TextureInput& t, bool isHdri, uint32_t& mipCountOut) {
    const uint32_t w = std::max(t.width, 1u);
    const uint32_t h = std::max(t.height, 1u);
    const size_t expected = size_t(w) * size_t(h) * 4u;

    auto srgbToLin = [](float c) -> float {
        c = std::clamp(c, 0.0f, 1.0f);
        return (c <= 0.04045f) ? (c / 12.92f) : std::pow((c + 0.055f) / 1.055f, 2.4f);
    };
    auto linToSrgbByte = [](float c) -> uint8_t {
        c = std::clamp(c, 0.0f, 1.0f);
        const float s = (c <= 0.0031308f) ? (c * 12.92f) : (1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f);
        return static_cast<uint8_t>(std::clamp(s * 255.0f + 0.5f, 0.0f, 255.0f));
    };
    auto linToUnormByte = [](float c) -> uint8_t {
        return static_cast<uint8_t>(std::clamp(c * 255.0f + 0.5f, 0.0f, 255.0f));
    };

    auto sanitizeTexel = [](float v, float lo, float hi) -> float {
        return std::isfinite(v) ? std::clamp(v, lo, hi) : 0.0f;
    };

    std::vector<float> baseLin(expected, 1.0f);
    bool needsFp16 = isHdri;
    if (t.rgba32f.size() == expected) {
        if (t.isSrgb) {
            for (size_t p = 0; p < size_t(w) * size_t(h); ++p) {
                baseLin[p * 4 + 0] = srgbToLin(sanitizeTexel(t.rgba32f[p * 4 + 0], 0.0f, 1.0f));
                baseLin[p * 4 + 1] = srgbToLin(sanitizeTexel(t.rgba32f[p * 4 + 1], 0.0f, 1.0f));
                baseLin[p * 4 + 2] = srgbToLin(sanitizeTexel(t.rgba32f[p * 4 + 2], 0.0f, 1.0f));
                baseLin[p * 4 + 3] = sanitizeTexel(t.rgba32f[p * 4 + 3], 0.0f, 1.0f);
            }
        } else {
            for (size_t i = 0; i < expected; ++i) {
                baseLin[i] = sanitizeTexel(t.rgba32f[i], -65504.0f, 65504.0f);
            }
            if (!needsFp16) {
                for (size_t i = 0; i < expected; i += 4) {
                    if (baseLin[i] > 1.05f || baseLin[i + 1] > 1.05f || baseLin[i + 2] > 1.05f ||
                        baseLin[i] < -0.01f || baseLin[i + 1] < -0.01f || baseLin[i + 2] < -0.01f) {
                        needsFp16 = true;
                        break;
                    }
                }
            }
        }
    }

    // Build linear-space box-filtered mip chain for 2D textures (1 mip for equirectangular HDRI)
    struct MipLevel {
        uint32_t w = 1;
        uint32_t h = 1;
        std::vector<float> lin;
    };
    std::vector<MipLevel> levels;
    levels.push_back({w, h, std::move(baseLin)});
    if (!isHdri && (w >= 2u || h >= 2u)) {
        while ((levels.back().w > 1u || levels.back().h > 1u) && levels.size() < 16u) {
            const auto& prev = levels.back();
            const uint32_t nw = std::max(prev.w >> 1u, 1u);
            const uint32_t nh = std::max(prev.h >> 1u, 1u);
            std::vector<float> next(size_t(nw) * size_t(nh) * 4u, 0.0f);
            for (uint32_t y = 0; y < nh; ++y) {
                const uint32_t sy0 = std::min(y * 2u, prev.h - 1u);
                const uint32_t sy1 = std::min(y * 2u + 1u, prev.h - 1u);
                for (uint32_t x = 0; x < nw; ++x) {
                    const uint32_t sx0 = std::min(x * 2u, prev.w - 1u);
                    const uint32_t sx1 = std::min(x * 2u + 1u, prev.w - 1u);
                    const size_t i00 = (size_t(sy0) * prev.w + sx0) * 4u;
                    const size_t i10 = (size_t(sy0) * prev.w + sx1) * 4u;
                    const size_t i01 = (size_t(sy1) * prev.w + sx0) * 4u;
                    const size_t i11 = (size_t(sy1) * prev.w + sx1) * 4u;
                    const size_t di = (size_t(y) * nw + x) * 4u;
                    for (int c = 0; c < 4; ++c) {
                        next[di + c] = 0.25f * (prev.lin[i00 + c] + prev.lin[i10 + c] +
                                                prev.lin[i01 + c] + prev.lin[i11 + c]);
                    }
                }
            }
            levels.push_back({nw, nh, std::move(next)});
        }
    }
    mipCountOut = static_cast<uint32_t>(levels.size());

    const VkFormat fmt = needsFp16
        ? VK_FORMAT_R16G16B16A16_SFLOAT
        : (t.isSrgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM);
    const size_t bytesPerPx = needsFp16 ? 8u : 4u;

    size_t totalBytes = 0;
    std::vector<VkBufferImageCopy> copies;
    copies.reserve(levels.size());
    for (uint32_t m = 0; m < mipCountOut; ++m) {
        totalBytes = (totalBytes + 15u) & ~size_t(15u);
        VkBufferImageCopy c{};
        c.bufferOffset = totalBytes;
        c.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        c.imageSubresource.mipLevel = m;
        c.imageSubresource.baseArrayLayer = 0;
        c.imageSubresource.layerCount = 1;
        c.imageExtent = {levels[m].w, levels[m].h, 1u};
        copies.push_back(c);
        totalBytes += size_t(levels[m].w) * size_t(levels[m].h) * bytesPerPx;
    }

    Buffer staging = makeBuffer(
        std::max<VkDeviceSize>(totalBytes, 16u),
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        true, false);

    auto* dstBase = static_cast<uint8_t*>(staging.mapped);
    for (uint32_t m = 0; m < mipCountOut; ++m) {
        const size_t nPix = size_t(levels[m].w) * size_t(levels[m].h);
        const float* src = levels[m].lin.data();
        if (needsFp16) {
            auto* dst16 = reinterpret_cast<uint16_t*>(dstBase + copies[m].bufferOffset);
            for (size_t i = 0; i < nPix * 4u; ++i) {
                dst16[i] = encodeHalfBits(std::clamp(src[i], -65504.0f, 65504.0f));
            }
        } else if (t.isSrgb) {
            uint8_t* dst8 = dstBase + copies[m].bufferOffset;
            for (size_t p = 0; p < nPix; ++p) {
                dst8[p * 4 + 0] = linToSrgbByte(src[p * 4 + 0]);
                dst8[p * 4 + 1] = linToSrgbByte(src[p * 4 + 1]);
                dst8[p * 4 + 2] = linToSrgbByte(src[p * 4 + 2]);
                dst8[p * 4 + 3] = linToUnormByte(src[p * 4 + 3]);
            }
        } else {
            uint8_t* dst8 = dstBase + copies[m].bufferOffset;
            for (size_t i = 0; i < nPix * 4u; ++i) {
                dst8[i] = linToUnormByte(src[i]);
            }
        }
    }
    flush(staging);

    GpuTexture out{};
    out.isHdri = isHdri;

    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = fmt;
    ici.extent = {w, h, 1u};
    ici.mipLevels = mipCountOut;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    check(vkCreateImage(device_, &ici, nullptr, &out.image), "vkCreateImage");

    VkMemoryRequirements mr{};
    vkGetImageMemoryRequirements(device_, out.image, &mr);
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = memoryType(
        mr.memoryTypeBits,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    check(vkAllocateMemory(device_, &mai, nullptr, &out.memory), "vkAllocateMemory(image)");
    check(vkBindImageMemory(device_, out.image, out.memory, 0), "vkBindImageMemory");

    beginCmd();
    VkImageMemoryBarrier toDst{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    toDst.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    toDst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    toDst.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toDst.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toDst.image = out.image;
    toDst.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, mipCountOut, 0, 1};
    toDst.srcAccessMask = 0;
    toDst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(
        cmd_,
        VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        0, 0, nullptr, 0, nullptr, 1, &toDst);

    vkCmdCopyBufferToImage(
        cmd_, staging.buffer, out.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        static_cast<uint32_t>(copies.size()), copies.data());

    VkImageMemoryBarrier toRead{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    toRead.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    toRead.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    toRead.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toRead.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toRead.image = out.image;
    toRead.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, mipCountOut, 0, 1};
    toRead.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    toRead.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(
        cmd_,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0, 0, nullptr, 0, nullptr, 1, &toRead);
    submitCmd();
    freeBuffer(staging);

    VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    ivci.image = out.image;
    ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    ivci.format = fmt;
    ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, mipCountOut, 0, 1};
    check(vkCreateImageView(device_, &ivci, nullptr, &out.view), "vkCreateImageView");
    return out;
}

void PathTracerEngine::clearScene() {
    sceneReady_ = false;
    cachedInstLayout_.clear();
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
    freeBuffer(uv1Buf_);
    freeBuffer(indicesBuf_);
    freeBuffer(triMaterialsBuf_);
    freeBuffer(displayColorsBuf_);
    freeBuffer(instancesBuf_);
    freeBuffer(materialsBuf_);
    freeBuffer(lightsBuf_);
    freeBuffer(lightCdfBuf_);
    hasPrevFrame_ = false;
    hasPrevReservoirs_ = false;
    hasPrevGiReservoirs_ = false;
    prevFrameWasTemporal_ = false;
    rcNeedsReset_ = true;
    taauHasPrev_ = false;
    exposureNeedsReset_ = true;
}

} // namespace radeon_pt
