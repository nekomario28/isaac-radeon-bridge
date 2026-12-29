// Copyright 2026 isaac-radeon-bridge contributors
// SPDX-License-Identifier: Apache-2.0
//
// Canonical C ABI contract for `libradeon_pathtracer_engine.so` (PathTracerEngine v7.3).
// Single source of truth shared between `radeon_pathtracer_capi.cpp`, Python ctypes bindings
// (`compat/isaaclab_radeon_renderer.py`), and automated ABI parity tests.

#ifndef ISAAC_RADEON_PATHTRACER_CAPI_H
#define ISAAC_RADEON_PATHTRACER_CAPI_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RPT_ABI_VERSION 5u

typedef struct RptMeshDesc {
    uint64_t geometry_key;
    const float* positions;      // 3 * num_verts
    const float* normals;        // 3 * num_verts (nullable)
    const float* uvs;            // 2 * num_verts (nullable)
    const float* uvs1;           // 2 * num_verts (nullable)
    const float* display_colors; // 3 * num_verts (nullable)
    uint32_t num_verts;
    const uint32_t* indices;     // num_indices
    uint32_t num_indices;
    uint32_t material_id;
    int32_t material_bound;      // bit 0: material bound, bit 1: deformable BLAS refit
    int32_t prim_id;
    int32_t instance_id;
    float transform[12];         // row-major 3x4
} RptMeshDesc;

typedef struct RptMaterialDesc {
    float albedo[3];
    float metallic;
    float roughness;
    float ior;
    float transmission;
    float clearcoat;
    float emissive[3];
    float emissive_strength;
    int32_t tex_ids[4];          // albedo, normal, roughness, metallic (-1=none, <=-2=UDIM)
    int32_t opacity_tex_id;
    int32_t emissive_tex_id;
    int32_t ao_tex_id;
    uint32_t opacity_flags;
    float opacity_const;
    float opacity_threshold;
    float bump_factor;
    float ao_strength;
} RptMaterialDesc;

typedef struct RptLightDesc {
    float pos_dir[3];
    float type;                  // 0=Distant, 1=Sphere, 2=Rect, 3=Disk, 4=Dome, 5=Cylinder, 6=Portal
    float color[3];
    float intensity;
    float size_params[4];        // radius/width, height, coneHalfAngleRad, enabled
    float right_vec[4];          // xyz + coneSoftness
    float up_vec[4];
} RptLightDesc;

typedef struct RptGaussianDesc {
    float pos[3];
    float opacity;
    float quat[4];               // unit xyzw
    float scale[3];              // positive world scales
    float sh_degree;             // 0 or 1
    float color[3];              // linear base RGB (SH0 / DC)
    float pad;
} RptGaussianDesc;

uint32_t rpt_abi_version(void);
int rpt_struct_sizes(uint64_t* out_mesh_bytes, uint64_t* out_material_bytes, uint64_t* out_light_bytes);
uint64_t rpt_aov_generation(void* handle);

void* rpt_create(
    const char* spv_path,
    const char* denoise_spv_path,
    const char* aa_spv_path,
    const char* restir_gi_spv_path);
void rpt_destroy(void* handle);
const char* rpt_device_name(void* handle);
const char* rpt_device_pci_bus_id(void* handle);

int rpt_upload_textures(
    void* handle,
    uint32_t count,
    const uint32_t* widths,
    const uint32_t* heights,
    const uint32_t* is_srgb,
    const float* const* rgba_ptrs,
    int32_t env_tex_id);
int rpt_upload_udim_table(void* handle, const int32_t* entries, uint32_t count);

int rpt_upload_scene(
    void* handle,
    uint32_t mesh_count,
    const RptMeshDesc* meshes_in,
    uint32_t mat_count,
    const RptMaterialDesc* mats_in,
    uint32_t light_count,
    const RptLightDesc* lights_in,
    const float* dome_tint3);

int rpt_update_transforms(void* handle, const float* transforms12, uint32_t count);
int rpt_update_materials(void* handle, uint32_t mat_count, const RptMaterialDesc* mats_in);
int rpt_update_lights(
    void* handle,
    uint32_t light_count,
    const RptLightDesc* lights_in,
    const float* dome_tint3,
    float hdri_yaw_rad);
int rpt_update_mesh_vertices(
    void* handle,
    uint32_t instance_idx,
    const float* positions3,
    const float* normals3,
    uint32_t vert_count);

int rpt_set_render_scale(void* handle, float scale);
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
    float max_fov_rad);
int rpt_set_camera_clip_range(void* handle, float near_clip, float far_clip);
void rpt_reset_accumulation(void* handle, int invalidate_history);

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
    int flip_y);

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
    int32_t* out_instance_id);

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
    uint32_t* out_rows);

int rpt_export_aov_fd(
    void* handle,
    const char* aov_name,
    int* out_fd,
    uint64_t* out_alloc_size,
    uint64_t* out_data_size,
    uint32_t* out_width,
    uint32_t* out_height);

int rpt_get_stats(
    void* handle,
    double* out_last_ms,
    uint64_t* out_blas_builds,
    uint64_t* out_tlas_updates,
    uint32_t* out_tri_count);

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
    int32_t* out_is_integrated_gpu);

int rpt_set_profile_enabled(void* handle, int enabled);
int rpt_get_pass_timings_json(void* handle, char* out_buf, uint32_t out_cap);

int rpt_upload_gaussians(
    void* handle,
    uint32_t count,
    const RptGaussianDesc* gaussians_in,
    const float* sh1_coeffs12);
uint32_t rpt_get_gaussian_count(void* handle);
int rpt_update_gaussian_group_transforms(
    void* handle,
    uint32_t group_count,
    const float* pos_scale4_quat4);
int rpt_set_gaussian_shadow_catcher(
    void* handle,
    float shadow_strength,
    float ao_strength,
    float ao_radius);

#ifdef __cplusplus
}
#endif

#endif // ISAAC_RADEON_PATHTRACER_CAPI_H
