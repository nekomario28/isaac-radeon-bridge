// Copyright 2026 isaac-radeon-bridge contributors
// SPDX-License-Identifier: Apache-2.0
//
// Zero-USD / Zero-Kit standalone C ABI for AMD Radeon Vulkan Ray-Query
// Hardware Path Tracer (`PathTracerEngine` v7.3), enabling direct kitless
// integration with NVIDIA Isaac Lab v3.0.0 (`RadeonPathTracerRenderer`) and
// zero-copy Vulkan -> ROCm HIP -> PyTorch/Warp GPU tensor export.

#include "radeon_pathtracer_capi.h"
#include "radeon_pathtracer_vk.hpp"

#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

radeon_pt::GpuMaterialData convertMaterialDesc(const RptMaterialDesc& md) {
    radeon_pt::GpuMaterialData gm{};
    gm.albedoMetallic[0] = md.albedo[0];
    gm.albedoMetallic[1] = md.albedo[1];
    gm.albedoMetallic[2] = md.albedo[2];
    gm.albedoMetallic[3] = md.metallic;
    gm.roughnessIorTrans[0] = md.roughness;
    gm.roughnessIorTrans[1] = md.ior > 0.5f ? md.ior : 1.5f;
    gm.roughnessIorTrans[2] = md.transmission;
    gm.roughnessIorTrans[3] = md.clearcoat;
    gm.emissiveStrength[0] = md.emissive[0];
    gm.emissiveStrength[1] = md.emissive[1];
    gm.emissiveStrength[2] = md.emissive[2];
    gm.emissiveStrength[3] = md.emissive_strength;
    gm.glassTintPad[3] = md.bump_factor > 0.0f ? md.bump_factor : 1.0f;
    for (int t = 0; t < 4; ++t) gm.texIds[t] = md.tex_ids[t];
    gm.opacityTexId = md.opacity_tex_id;
    gm.opacityConst = md.opacity_const > 0.0f ? md.opacity_const : 1.0f;
    gm.opacityThreshold = md.opacity_threshold > 0.0f ? md.opacity_threshold : 0.5f;
    gm.opacityFlags = md.opacity_flags;
    gm.extraTexIds[0] = md.emissive_tex_id;
    gm.extraTexIds[1] = md.ao_tex_id;
    gm.extraParams[0] = md.ao_strength;
    return gm;
}

radeon_pt::GpuLightData convertLightDesc(const RptLightDesc& ld) {
    radeon_pt::GpuLightData gl{};
    gl.posDirType[0] = ld.pos_dir[0];
    gl.posDirType[1] = ld.pos_dir[1];
    gl.posDirType[2] = ld.pos_dir[2];
    gl.posDirType[3] = ld.type;
    gl.colorIntensity[0] = ld.color[0];
    gl.colorIntensity[1] = ld.color[1];
    gl.colorIntensity[2] = ld.color[2];
    gl.colorIntensity[3] = ld.intensity;
    std::memcpy(gl.sizeParams, ld.size_params, sizeof(gl.sizeParams));
    std::memcpy(gl.rightVec, ld.right_vec, sizeof(gl.rightVec));
    std::memcpy(gl.upVec, ld.up_vec, sizeof(gl.upVec));
    return gl;
}

} // namespace

extern "C" {

uint32_t rpt_abi_version(void) {
    return RPT_ABI_VERSION;
}

int rpt_struct_sizes(uint64_t* out_mesh_bytes, uint64_t* out_material_bytes, uint64_t* out_light_bytes) {
    if (out_mesh_bytes) *out_mesh_bytes = static_cast<uint64_t>(sizeof(RptMeshDesc));
    if (out_material_bytes) *out_material_bytes = static_cast<uint64_t>(sizeof(RptMaterialDesc));
    if (out_light_bytes) *out_light_bytes = static_cast<uint64_t>(sizeof(RptLightDesc));
    return 1;
}

uint64_t rpt_aov_generation(void* handle) {
    auto* eng = static_cast<radeon_pt::PathTracerEngine*>(handle);
    return eng ? eng->renderTargetGeneration() : 0u;
}

void* rpt_create(
    const char* spv_path,
    const char* denoise_spv_path,
    const char* aa_spv_path,
    const char* restir_gi_spv_path) {
    try {
        return new radeon_pt::PathTracerEngine(
            spv_path ? std::string(spv_path) : std::string(),
            denoise_spv_path ? std::string(denoise_spv_path) : std::string(),
            aa_spv_path ? std::string(aa_spv_path) : std::string(),
            restir_gi_spv_path ? std::string(restir_gi_spv_path) : std::string());
    } catch (const std::exception& e) {
        std::cerr << "[radeon_pathtracer_engine] rpt_create failed: " << e.what() << "\n";
        return nullptr;
    }
}

void rpt_destroy(void* handle) {
    delete static_cast<radeon_pt::PathTracerEngine*>(handle);
}

const char* rpt_device_name(void* handle) {
    auto* eng = static_cast<radeon_pt::PathTracerEngine*>(handle);
    return eng ? eng->deviceName().c_str() : "";
}

const char* rpt_device_pci_bus_id(void* handle) {
    auto* eng = static_cast<radeon_pt::PathTracerEngine*>(handle);
    return eng ? eng->devicePciBusId().c_str() : "";
}

int rpt_upload_textures(
    void* handle,
    uint32_t count,
    const uint32_t* widths,
    const uint32_t* heights,
    const uint32_t* is_srgb,
    const float* const* rgba_ptrs,
    int32_t env_tex_id) {
    auto* eng = static_cast<radeon_pt::PathTracerEngine*>(handle);
    if (!eng) return 0;
    if (count > 0u && (!widths || !heights || !is_srgb || !rgba_ptrs)) return 0;
    try {
        std::vector<radeon_pt::TextureInput> texs;
        texs.reserve(count);
        for (uint32_t i = 0; i < count; ++i) {
            if (!rgba_ptrs[i] || widths[i] == 0u || heights[i] == 0u ||
                widths[i] > 16384u || heights[i] > 16384u) {
                return 0;
            }
            radeon_pt::TextureInput t{};
            t.width = widths[i];
            t.height = heights[i];
            t.isSrgb = (is_srgb[i] != 0u);
            const size_t n = size_t(t.width) * size_t(t.height) * 4u;
            t.rgba32f.assign(rgba_ptrs[i], rgba_ptrs[i] + n);
            texs.push_back(std::move(t));
        }
        eng->uploadTextures(texs, env_tex_id);
        return 1;
    } catch (const std::exception& e) {
        std::cerr << "[radeon_pathtracer_engine] rpt_upload_textures failed: " << e.what() << "\n";
        return 0;
    }
}

int rpt_upload_udim_table(void* handle, const int32_t* entries, uint32_t count) {
    auto* eng = static_cast<radeon_pt::PathTracerEngine*>(handle);
    if (!eng || (count > 0u && !entries)) return 0;
    try {
        std::vector<int32_t> tbl;
        if (entries && count > 0) {
            tbl.assign(entries, entries + count);
        }
        eng->uploadUdimTable(tbl);
        return 1;
    } catch (const std::exception& e) {
        std::cerr << "[radeon_pathtracer_engine] rpt_upload_udim_table failed: " << e.what() << "\n";
        return 0;
    }
}

int rpt_upload_scene(
    void* handle,
    uint32_t mesh_count,
    const RptMeshDesc* meshes_in,
    uint32_t mat_count,
    const RptMaterialDesc* mats_in,
    uint32_t light_count,
    const RptLightDesc* lights_in,
    const float* dome_tint3) {
    auto* eng = static_cast<radeon_pt::PathTracerEngine*>(handle);
    if (!eng || (mesh_count > 0u && !meshes_in) || (mat_count > 0u && !mats_in) ||
        (light_count > 0u && !lights_in)) {
        return 0;
    }
    try {
        std::vector<radeon_pt::MeshInput> meshes;
        meshes.reserve(mesh_count);
        std::unordered_set<uint64_t> seenGeomKeys;
        seenGeomKeys.reserve(mesh_count);
        for (uint32_t i = 0; i < mesh_count; ++i) {
            const RptMeshDesc& d = meshes_in[i];
            radeon_pt::MeshInput m{};
            m.geometryKey = d.geometry_key;
            const bool needGeom = (d.geometry_key == 0u) || seenGeomKeys.insert(d.geometry_key).second;
            if (needGeom) {
                if (d.positions && d.num_verts > 0) {
                    m.positions.assign(d.positions, d.positions + size_t(d.num_verts) * 3u);
                }
                if (d.normals && d.num_verts > 0) {
                    m.normals.assign(d.normals, d.normals + size_t(d.num_verts) * 3u);
                }
                if (d.uvs && d.num_verts > 0) {
                    m.uvs.assign(d.uvs, d.uvs + size_t(d.num_verts) * 2u);
                }
                if (d.uvs1 && d.num_verts > 0) {
                    m.uvs1.assign(d.uvs1, d.uvs1 + size_t(d.num_verts) * 2u);
                }
                if (d.display_colors && d.num_verts > 0) {
                    m.displayColors = std::make_shared<std::vector<float>>(
                        d.display_colors, d.display_colors + size_t(d.num_verts) * 3u);
                }
                if (d.indices && d.num_indices > 0) {
                    m.indices.assign(d.indices, d.indices + d.num_indices);
                }
            }
            m.materialId = d.material_id;
            m.materialBound = ((d.material_bound & 1) != 0);
            m.deformable = ((d.material_bound & 2) != 0);
            m.primId = d.prim_id;
            m.instanceId = d.instance_id;
            std::memcpy(m.transform, d.transform, sizeof(m.transform));
            meshes.push_back(std::move(m));
        }

        std::vector<radeon_pt::GpuMaterialData> mats;
        mats.reserve(mat_count);
        for (uint32_t i = 0; i < mat_count; ++i) {
            mats.push_back(convertMaterialDesc(mats_in[i]));
        }

        std::vector<radeon_pt::GpuLightData> lights;
        lights.reserve(light_count);
        for (uint32_t i = 0; i < light_count; ++i) {
            lights.push_back(convertLightDesc(lights_in[i]));
        }

        std::array<float, 3> dome = {0.85f, 0.90f, 1.0f};
        if (dome_tint3) {
            dome = {dome_tint3[0], dome_tint3[1], dome_tint3[2]};
        }
        eng->uploadScene(meshes, mats, lights, dome);
        return 1;
    } catch (const std::exception& e) {
        std::cerr << "[radeon_pathtracer_engine] rpt_upload_scene failed: " << e.what() << "\n";
        return 0;
    }
}

int rpt_update_transforms(void* handle, const float* transforms12, uint32_t count) {
    auto* eng = static_cast<radeon_pt::PathTracerEngine*>(handle);
    if (!eng || (count > 0u && !transforms12)) return 0;
    try {
        return eng->updateInstanceTransforms(transforms12, count) ? 1 : 0;
    } catch (const std::exception& e) {
        std::cerr << "[radeon_pathtracer_engine] rpt_update_transforms failed: " << e.what() << "\n";
        return 0;
    }
}

int rpt_update_materials(
    void* handle,
    uint32_t mat_count,
    const RptMaterialDesc* mats_in) {
    auto* eng = static_cast<radeon_pt::PathTracerEngine*>(handle);
    if (!eng || !mats_in || mat_count == 0u) return 0;
    try {
        std::vector<radeon_pt::GpuMaterialData> mats;
        mats.reserve(mat_count);
        for (uint32_t i = 0; i < mat_count; ++i) {
            mats.push_back(convertMaterialDesc(mats_in[i]));
        }
        return eng->updateMaterials(mats) ? 1 : 0;
    } catch (const std::exception& e) {
        std::cerr << "[radeon_pathtracer_engine] rpt_update_materials failed: " << e.what() << "\n";
        return 0;
    }
}

int rpt_update_lights(
    void* handle,
    uint32_t light_count,
    const RptLightDesc* lights_in,
    const float* dome_tint3,
    float hdri_yaw_rad) {
    auto* eng = static_cast<radeon_pt::PathTracerEngine*>(handle);
    if (!eng || (light_count > 0u && !lights_in)) return 0;
    try {
        std::vector<radeon_pt::GpuLightData> lights;
        lights.reserve(light_count);
        for (uint32_t i = 0; i < light_count; ++i) {
            lights.push_back(convertLightDesc(lights_in[i]));
        }
        std::array<float, 3> dome = {0.85f, 0.90f, 1.0f};
        if (dome_tint3) {
            dome = {dome_tint3[0], dome_tint3[1], dome_tint3[2]};
        }
        return eng->updateLights(lights, dome, hdri_yaw_rad) ? 1 : 0;
    } catch (const std::exception& e) {
        std::cerr << "[radeon_pathtracer_engine] rpt_update_lights failed: " << e.what() << "\n";
        return 0;
    }
}

int rpt_update_mesh_vertices(
    void* handle,
    uint32_t instance_idx,
    const float* positions3,
    const float* normals3,
    uint32_t vert_count) {
    auto* eng = static_cast<radeon_pt::PathTracerEngine*>(handle);
    if (!eng || !positions3 || vert_count == 0u) return 0;
    try {
        return eng->updateMeshVertices(instance_idx, positions3, normals3, vert_count) ? 1 : 0;
    } catch (const std::exception& e) {
        std::cerr << "[radeon_pathtracer_engine] rpt_update_mesh_vertices failed: " << e.what() << "\n";
        return 0;
    }
}

int rpt_set_render_scale(void* handle, float scale) {
    auto* eng = static_cast<radeon_pt::PathTracerEngine*>(handle);
    if (!eng) return 0;
    eng->setRenderScale(scale);
    return 1;
}

int rpt_set_camera_distortion(
    void* handle,
    int32_t model,
    float fx,
    float fy,
    float cx,
    float cy,
    float k1,
    float k2,
    float k3,
    float k4,
    float k5,
    float k6,
    float p1,
    float p2,
    float src_width,
    float src_height,
    float max_fov_rad) {
    auto* eng = static_cast<radeon_pt::PathTracerEngine*>(handle);
    if (!eng) return 0;
    radeon_pt::CameraDistortion d{};
    d.model = (model == 1 || model == 2) ? model : 0;
    d.fx = fx;
    d.fy = fy;
    d.cx = cx;
    d.cy = cy;
    d.k1 = k1;
    d.k2 = k2;
    d.k3 = k3;
    d.k4 = k4;
    d.k5 = k5;
    d.k6 = k6;
    d.p1 = p1;
    d.p2 = p2;
    d.srcWidth = src_width;
    d.srcHeight = src_height;
    d.maxFovRad = (max_fov_rad > 0.1f) ? max_fov_rad : 1.56f;
    eng->setCameraDistortion(d);
    return 1;
}

int rpt_set_camera_clip_range(void* handle, float near_clip, float far_clip) {
    auto* eng = static_cast<radeon_pt::PathTracerEngine*>(handle);
    if (!eng) return 0;
    eng->setCameraClipRange(near_clip, far_clip);
    return 1;
}

void rpt_reset_accumulation(void* handle, int invalidate_history) {
    auto* eng = static_cast<radeon_pt::PathTracerEngine*>(handle);
    if (eng) eng->resetAccumulation(invalidate_history != 0);
}

int rpt_render_frame(
    void* handle,
    uint32_t width,
    uint32_t height,
    const float* inv_view16,
    const float* inv_proj16,
    const float* view_proj16,
    uint32_t spp,
    uint32_t max_bounces,
    float exposure,
    int enable_denoise,
    int z_up,
    int flip_y) {
    auto* eng = static_cast<radeon_pt::PathTracerEngine*>(handle);
    if (!eng || !eng->sceneReady() || width == 0u || height == 0u || width > 16384u || height > 16384u ||
        !inv_view16 || !inv_proj16 || !view_proj16) {
        return 0;
    }
    try {
        eng->renderPass(
            width,
            height,
            inv_view16,
            inv_proj16,
            view_proj16,
            spp,
            max_bounces,
            /*flipY=*/flip_y != 0,
            /*zUp=*/z_up != 0,
            exposure,
            /*outRgba8=*/nullptr,
            /*outDepth=*/nullptr,
            /*enableDenoise=*/enable_denoise != 0,
            /*outLinearRgba4=*/nullptr,
            /*targetMaxSamples=*/0u,
            /*outHalfRgba4=*/nullptr,
            /*outNormal4=*/nullptr,
            /*outAlbedo4=*/nullptr,
            /*outPrimId=*/nullptr,
            /*outInstanceId=*/nullptr,
            /*outLinearDepth=*/nullptr,
            /*isOrtho=*/false,
            /*apertureRadius=*/0.0f,
            /*focusDistance=*/1.0f,
            /*orthoPixelWidth=*/0.0f,
            /*skipCpuColorReadback=*/true,
            /*skipCpuDepthReadback=*/true,
            /*outOidnRan=*/nullptr);
        return 1;
    } catch (const std::exception& e) {
        std::cerr << "[radeon_pathtracer_engine] rpt_render_frame failed: " << e.what() << "\n";
        return 0;
    }
}

int rpt_render_frame_aovs(
    void* handle,
    uint32_t width,
    uint32_t height,
    const float* inv_view16,
    const float* inv_proj16,
    const float* view_proj16,
    uint32_t spp,
    uint32_t max_bounces,
    float exposure,
    int enable_denoise,
    int z_up,
    int flip_y,
    uint8_t* out_rgba8,
    float* out_linear_depth,
    float* out_normal4,
    int32_t* out_prim_id,
    int32_t* out_instance_id) {
    auto* eng = static_cast<radeon_pt::PathTracerEngine*>(handle);
    if (!eng || !eng->sceneReady() || width == 0u || height == 0u || width > 16384u || height > 16384u ||
        !inv_view16 || !inv_proj16 || !view_proj16) {
        return 0;
    }
    try {
        eng->renderPass(
            width,
            height,
            inv_view16,
            inv_proj16,
            view_proj16,
            spp,
            max_bounces,
            /*flipY=*/flip_y != 0,
            /*zUp=*/z_up != 0,
            exposure,
            /*outRgba8=*/out_rgba8,
            /*outDepth=*/nullptr,
            /*enableDenoise=*/enable_denoise != 0,
            /*outLinearRgba4=*/nullptr,
            /*targetMaxSamples=*/0u,
            /*outHalfRgba4=*/nullptr,
            /*outNormal4=*/out_normal4,
            /*outAlbedo4=*/nullptr,
            /*outPrimId=*/out_prim_id,
            /*outInstanceId=*/out_instance_id,
            /*outLinearDepth=*/out_linear_depth,
            /*isOrtho=*/false,
            /*apertureRadius=*/0.0f,
            /*focusDistance=*/1.0f,
            /*orthoPixelWidth=*/0.0f,
            /*skipCpuColorReadback=*/(out_rgba8 == nullptr),
            /*skipCpuDepthReadback=*/true,
            /*outOidnRan=*/nullptr);
        return 1;
    } catch (const std::exception& e) {
        std::cerr << "[radeon_pathtracer_engine] rpt_render_frame_aovs failed: " << e.what() << "\n";
        return 0;
    }
}

int rpt_render_batch(
    void* handle,
    uint32_t tile_w,
    uint32_t tile_h,
    uint32_t num_views,
    const float* inv_views16,
    const float* inv_projs16,
    const float* view_projs16,
    uint32_t spp,
    uint32_t max_bounces,
    float exposure,
    int enable_denoise,
    int z_up,
    int flip_y,
    uint32_t* out_cols,
    uint32_t* out_rows) {
    auto* eng = static_cast<radeon_pt::PathTracerEngine*>(handle);
    if (!eng || !eng->sceneReady() || !inv_views16 || !inv_projs16 || !view_projs16 || num_views == 0u) return 0;
    try {
        return eng->renderMultiViewPass(
            tile_w,
            tile_h,
            num_views,
            inv_views16,
            inv_projs16,
            view_projs16,
            spp,
            max_bounces,
            /*flipY=*/flip_y != 0,
            /*zUp=*/z_up != 0,
            exposure,
            /*enableDenoise=*/enable_denoise != 0,
            out_cols,
            out_rows) ? 1 : 0;
    } catch (const std::exception& e) {
        std::cerr << "[radeon_pathtracer_engine] rpt_render_batch failed: " << e.what() << "\n";
        return 0;
    }
}

int rpt_export_aov_fd(
    void* handle,
    const char* aov_name,
    int* out_fd,
    uint64_t* out_alloc_size,
    uint64_t* out_data_size,
    uint32_t* out_width,
    uint32_t* out_height) {
    auto* eng = static_cast<radeon_pt::PathTracerEngine*>(handle);
    if (!eng || !aov_name || !out_fd || !out_alloc_size || !out_data_size) return 0;
    int fd = -1;
    uint64_t allocSz = 0, dataSz = 0;
    const std::string name(aov_name);
    if (!eng->exportAovBufferFd(name, fd, allocSz, dataSz)) {
        return 0;
    }
    *out_fd = fd;
    *out_alloc_size = allocSz;
    *out_data_size = dataSz;
    if (out_width) *out_width = eng->aovWidth(name);
    if (out_height) *out_height = eng->aovHeight(name);
    return 1;
}

int rpt_get_stats(
    void* handle,
    double* out_last_ms,
    uint64_t* out_blas_builds,
    uint64_t* out_tlas_updates,
    uint32_t* out_tri_count) {
    auto* eng = static_cast<radeon_pt::PathTracerEngine*>(handle);
    if (!eng) return 0;
    const auto& s = eng->stats();
    if (out_last_ms) *out_last_ms = s.lastRenderMs;
    if (out_blas_builds) *out_blas_builds = s.blasBuilds;
    if (out_tlas_updates) *out_tlas_updates = s.tlasOnlyUpdates;
    if (out_tri_count) *out_tri_count = s.triangleCount;
    return 1;
}

int rpt_get_stats_v2(
    void* handle,
    double* out_last_ms,
    uint64_t* out_blas_builds,
    uint64_t* out_tlas_updates,
    uint64_t* out_blas_refits,
    uint64_t* out_blas_uncompacted_bytes,
    uint64_t* out_blas_compacted_bytes,
    uint32_t* out_tri_count,
    float* out_render_scale,
    int32_t* out_is_integrated_gpu) {
    auto* eng = static_cast<radeon_pt::PathTracerEngine*>(handle);
    if (!eng) return 0;
    const auto& s = eng->stats();
    if (out_last_ms) *out_last_ms = s.lastRenderMs;
    if (out_blas_builds) *out_blas_builds = s.blasBuilds;
    if (out_tlas_updates) *out_tlas_updates = s.tlasOnlyUpdates;
    if (out_blas_refits) *out_blas_refits = s.blasRefits;
    if (out_blas_uncompacted_bytes) *out_blas_uncompacted_bytes = s.blasUncompactedBytes;
    if (out_blas_compacted_bytes) *out_blas_compacted_bytes = s.blasCompactedBytes;
    if (out_tri_count) *out_tri_count = s.triangleCount;
    if (out_render_scale) *out_render_scale = s.renderScale;
    if (out_is_integrated_gpu) *out_is_integrated_gpu = s.isIntegratedGpu ? 1 : 0;
    return 1;
}

int rpt_set_profile_enabled(void* handle, int enabled) {
    auto* eng = static_cast<radeon_pt::PathTracerEngine*>(handle);
    if (!eng) return 0;
    eng->setGpuProfileEnabled(enabled != 0);
    return 1;
}

int rpt_get_pass_timings_json(void* handle, char* out_buf, uint32_t out_cap) {
    auto* eng = static_cast<radeon_pt::PathTracerEngine*>(handle);
    if (!eng || !out_buf || out_cap == 0u) return 0;
    const std::string j = eng->formatPassTimingsJson();
    const size_t n = std::min<size_t>(j.size(), static_cast<size_t>(out_cap - 1u));
    std::memcpy(out_buf, j.data(), n);
    out_buf[n] = '\0';
    return static_cast<int>(n);
}

static_assert(sizeof(RptGaussianDesc) == 64, "RptGaussianDesc must stay 64 bytes");

int rpt_upload_gaussians(
    void* handle,
    uint32_t count,
    const RptGaussianDesc* gaussians_in,
    const float* sh1_coeffs12) {
    auto* eng = static_cast<radeon_pt::PathTracerEngine*>(handle);
    if (!eng || (count > 0u && !gaussians_in)) return 0;
    try {
        if (count == 0u) {
            eng->clearGaussians();
            return 1;
        }
        std::vector<radeon_pt::GpuGaussianData> data(count);
        std::memcpy(data.data(), gaussians_in, size_t(count) * sizeof(radeon_pt::GpuGaussianData));
        std::vector<float> sh1;
        if (sh1_coeffs12) {
            sh1.assign(sh1_coeffs12, sh1_coeffs12 + size_t(count) * 12u);
        }
        eng->uploadGaussians(data, sh1);
        return 1;
    } catch (const std::exception& e) {
        std::cerr << "[radeon_pathtracer_engine] rpt_upload_gaussians failed: " << e.what() << "\n";
        return 0;
    }
}

uint32_t rpt_get_gaussian_count(void* handle) {
    auto* eng = static_cast<radeon_pt::PathTracerEngine*>(handle);
    return eng ? eng->gaussianCount() : 0u;
}

int rpt_update_gaussian_group_transforms(
    void* handle,
    uint32_t group_count,
    const float* pos_scale4_quat4) {
    auto* eng = static_cast<radeon_pt::PathTracerEngine*>(handle);
    if (!eng || (group_count > 0u && !pos_scale4_quat4)) return 0;
    try {
        return eng->updateGaussianGroupTransforms(group_count, pos_scale4_quat4) ? 1 : 0;
    } catch (const std::exception& e) {
        std::cerr << "[radeon_pathtracer_engine] rpt_update_gaussian_group_transforms failed: " << e.what() << "\n";
        return 0;
    }
}

int rpt_set_gaussian_shadow_catcher(
    void* handle,
    float shadow_strength,
    float ao_strength,
    float ao_radius) {
    auto* eng = static_cast<radeon_pt::PathTracerEngine*>(handle);
    if (!eng) return 0;
    eng->setGaussianShadowCatcher(shadow_strength, ao_strength, ao_radius);
    return 1;
}

} // extern "C"
