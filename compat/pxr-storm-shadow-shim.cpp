#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <limits>
#include <link.h>
#include <memory>
#include <mutex>
#include <new>
#include <vector>

/*
 * Native OpenUSD 25.11 Hydra Storm Shadow Map Bridge for Isaac Sim 6.0.1 / Kit 110.
 *
 * Exact binary-verified boundaries in Kit 110 (omni.hydra.pxr 1.2.7) + OpenUSD 25.11:
 *   1. libomni.hydra.pxr.plugin.so instantiates HdxTaskController but never calls
 *      HdxTaskController::SetEnableShadows(true), leaving HdxShadowTask inactive.
 *   2. HdStLight::_ApproximateAreaLight queries HdLightTokens->hasShadow ("hasShadow"),
 *      whereas OpenUSD UsdLux.ShadowAPI exposes "shadow:enable" (inputs:shadow:enable).
 *   3. Stock OpenUSD 25.11 UsdImagingLightAdapter does not populate
 *      HdLightTokens->shadowParams (HdxShadowParams + HdxShadowMatrixComputation) or
 *      a populated HdLightTokens->shadowCollection (HdRprimCollection), so
 *      HdxSimpleLightTask::Sync clears HasShadow(false) and HdxShadowTask draws 0 prims.
 *
 * When ISAAC_RADEON_STORM_SHADOWS=1 is set, this shim:
 *   - calls OpenUSD's own HdxTaskController::SetEnableShadows(true);
 *   - bridges UsdImagingDelegate::GetLightParamValue("hasShadow") -> "shadow:enable";
 *   - tracks live world-space scene bounds via UsdImagingDelegate::GetExtent + GetTransform
 *     (separating 3D shadow casters from large flat ground planes so shadow texels stay tight);
 *   - captures the active scene HdRprimCollection from HdxTaskController::SetCollection;
 *   - supplies HdxShadowParams for every shadow-enabled non-dome light:
 *       * Directional (DistantLight, w < 0.5): texel-snapped orthographic shadow frustum
 *         auto-fitted to the live scene bounding box;
 *       * Positional (SphereLight / RectLight / DiskLight / SpotLight, w >= 0.5):
 *         perspective shadow frustum aimed along spotDirection (if focused spot) or at
 *         the live scene center with auto-computed FOV and tight [z_near, z_far];
 *       * Soft PCF blur + depth-scaled bias + quality presets (low|medium|high|ultra).
 *
 * Strictly honors UsdLux.ShadowAPI: lights with inputs:shadow:enable=false cast no shadow.
 * Zero NVIDIA/CUDA capability spoofing; zero fake geometry.
 */

#define SYM_SET_RENDER_PARAMS \
    "_ZN35pxrInternal_v0_25_11__pxrReserved__17HdxTaskController15SetRenderParamsERKNS_19HdxRenderTaskParamsE"
#define SYM_SET_LIGHTING_STATE \
    "_ZN35pxrInternal_v0_25_11__pxrReserved__17HdxTaskController16SetLightingStateERKNS_9TfWeakPtrINS_24GlfSimpleLightingContextEEE"
#define SYM_SET_ENABLE_SHADOWS \
    "_ZN35pxrInternal_v0_25_11__pxrReserved__17HdxTaskController16SetEnableShadowsEb"
#define SYM_SET_COLLECTION \
    "_ZN35pxrInternal_v0_25_11__pxrReserved__17HdxTaskController13SetCollectionERKNS_17HdRprimCollectionE"
#define SYM_HDST_LIGHT_GET \
    "_ZNK35pxrInternal_v0_25_11__pxrReserved__9HdStLight3GetERKNS_7TfTokenE"
#define SYM_USDI_GET_LIGHT_PARAM \
    "_ZN35pxrInternal_v0_25_11__pxrReserved__18UsdImagingDelegate18GetLightParamValueERKNS_7SdfPathERKNS_7TfTokenE"
#define SYM_USDI_GET_EXTENT \
    "_ZN35pxrInternal_v0_25_11__pxrReserved__18UsdImagingDelegate9GetExtentERKNS_7SdfPathE"
#define SYM_USDI_GET_TRANSFORM \
    "_ZN35pxrInternal_v0_25_11__pxrReserved__18UsdImagingDelegate12GetTransformERKNS_7SdfPathE"

#define SYM_TF_TOKEN_CTOR \
    "_ZN35pxrInternal_v0_25_11__pxrReserved__7TfTokenC1EPKcNS0_12_ImmortalTagE"
#define SYM_GLF_HAS_SHADOW \
    "_ZNK35pxrInternal_v0_25_11__pxrReserved__14GlfSimpleLight9HasShadowEv"
#define SYM_GLF_IS_DOME \
    "_ZNK35pxrInternal_v0_25_11__pxrReserved__14GlfSimpleLight11IsDomeLightEv"
#define SYM_GLF_IS_CAM_LIGHT \
    "_ZNK35pxrInternal_v0_25_11__pxrReserved__14GlfSimpleLight18IsCameraSpaceLightEv"
#define SYM_GLF_GET_POS \
    "_ZNK35pxrInternal_v0_25_11__pxrReserved__14GlfSimpleLight11GetPositionEv"
#define SYM_GLF_GET_SPOT_DIR \
    "_ZNK35pxrInternal_v0_25_11__pxrReserved__14GlfSimpleLight16GetSpotDirectionEv"
#define SYM_GLF_GET_SPOT_CUTOFF \
    "_ZNK35pxrInternal_v0_25_11__pxrReserved__14GlfSimpleLight13GetSpotCutoffEv"
#define SYM_GLF_GET_SHADOW_BIAS \
    "_ZNK35pxrInternal_v0_25_11__pxrReserved__14GlfSimpleLight13GetShadowBiasEv"
#define SYM_GLF_GET_SHADOW_BLUR \
    "_ZNK35pxrInternal_v0_25_11__pxrReserved__14GlfSimpleLight13GetShadowBlurEv"
#define SYM_GLF_GET_SHADOW_RES \
    "_ZNK35pxrInternal_v0_25_11__pxrReserved__14GlfSimpleLight19GetShadowResolutionEv"
#define SYM_GLF_SET_LIGHTS \
    "_ZN35pxrInternal_v0_25_11__pxrReserved__24GlfSimpleLightingContext9SetLightsERKSt6vectorINS_14GlfSimpleLightESaIS2_EE"
#define SYM_COLLECTION_COPY_CTOR \
    "_ZN35pxrInternal_v0_25_11__pxrReserved__17HdRprimCollectionC1ERKS0_"
#define SYM_COLLECTION_DTOR \
    "_ZN35pxrInternal_v0_25_11__pxrReserved__17HdRprimCollectionD1Ev"

#define SYM_VT_TI_SHADOW_PARAMS \
    "_ZZN35pxrInternal_v0_25_11__pxrReserved__7VtValue5_InitINS_15HdxShadowParamsEE12_GetTypeInfoEvE2ti"
#define SYM_VT_TI_COLLECTION \
    "_ZZN35pxrInternal_v0_25_11__pxrReserved__7VtValue5_InitINS_17HdRprimCollectionEE12_GetTypeInfoEvE2ti"
#define SYM_VT_TI_GLF_LIGHT \
    "_ZZN35pxrInternal_v0_25_11__pxrReserved__7VtValue5_InitINS_14GlfSimpleLightEE12_GetTypeInfoEvE2ti"

namespace {

constexpr double kPi = 3.14159265358979323846;

struct alignas(8) RawTfToken {
    uintptr_t rep;
};

struct alignas(8) RawVtValue {
    void *storage;
    uintptr_t info;
};

struct RawGfVec3f {
    float v[3];
};

struct RawGfVec4f {
    float v[4];
};

struct RawGfRange3d {
    double min[3];
    double max[3];
};
static_assert(sizeof(RawGfRange3d) == 48, "GfRange3d ABI mismatch");

struct RawGfMatrix4d {
    double m[4][4];
};
static_assert(sizeof(RawGfMatrix4d) == 128, "GfMatrix4d ABI mismatch");

struct Aabb {
    double min[3];
    double max[3];
    bool valid;

    void reset() {
        min[0] = min[1] = min[2] = std::numeric_limits<double>::infinity();
        max[0] = max[1] = max[2] = -std::numeric_limits<double>::infinity();
        valid = false;
    }

    void expand(double x, double y, double z) {
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) return;
        if (!valid) {
            min[0] = max[0] = x;
            min[1] = max[1] = y;
            min[2] = max[2] = z;
            valid = true;
        } else {
            min[0] = std::min(min[0], x);
            min[1] = std::min(min[1], y);
            min[2] = std::min(min[2], z);
            max[0] = std::max(max[0], x);
            max[1] = std::max(max[1], y);
            max[2] = std::max(max[2], z);
        }
    }

    void expand_box(const double bmin[3], const double bmax[3]) {
        expand(bmin[0], bmin[1], bmin[2]);
        expand(bmax[0], bmax[1], bmax[2]);
    }
};

struct SceneBoundsSnapshot {
    double center[3];
    double radius;
    bool valid;
};

static std::mutex g_bounds_mu;
static const void *g_bounds_delegate = nullptr;
static Aabb g_all_bounds{{0, 0, 0}, {0, 0, 0}, false};
static Aabb g_caster_bounds{{0, 0, 0}, {0, 0, 0}, false};

static bool env_truthy(const char *name) {
    const char *v = std::getenv(name);
    if (!v || !*v) return false;
    return std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 ||
           std::strcmp(v, "TRUE") == 0 || std::strcmp(v, "yes") == 0 ||
           std::strcmp(v, "on") == 0;
}

static bool env_falsy(const char *name) {
    const char *v = std::getenv(name);
    if (!v || !*v) return false;
    return std::strcmp(v, "0") == 0 || std::strcmp(v, "false") == 0 ||
           std::strcmp(v, "FALSE") == 0 || std::strcmp(v, "no") == 0 ||
           std::strcmp(v, "off") == 0;
}

static bool env_present(const char *name) {
    const char *v = std::getenv(name);
    return v != nullptr && *v != '\0';
}

static bool shadows_enabled_by_env() {
    return env_truthy("ISAAC_RADEON_STORM_SHADOWS");
}

static bool stage_lighting_only_by_env() {
    return env_truthy("ISAAC_RADEON_STORM_STAGE_LIGHTING");
}

static bool auto_fit_enabled_by_env() {
    return !env_falsy("ISAAC_RADEON_STORM_SHADOW_AUTO_FIT");
}

static double env_double(const char *name, double fallback) {
    const char *v = std::getenv(name);
    if (!v || !*v) return fallback;
    char *end = nullptr;
    double parsed = std::strtod(v, &end);
    return (end != v && std::isfinite(parsed)) ? parsed : fallback;
}

static int env_int(const char *name, int fallback) {
    const char *v = std::getenv(name);
    if (!v || !*v) return fallback;
    char *end = nullptr;
    long parsed = std::strtol(v, &end, 10);
    return (end != v && parsed > 0) ? static_cast<int>(parsed) : fallback;
}

struct QualityPreset {
    int resolution;
    double blur_scale;
    double bias_scale;
};

static QualityPreset resolve_quality_preset() {
    const char *q = std::getenv("ISAAC_RADEON_STORM_SHADOW_QUALITY");
    if (q && *q) {
        if (std::strcmp(q, "low") == 0) {
            return {1024, 0.0028, 1.35};
        }
        if (std::strcmp(q, "medium") == 0) {
            return {2048, 0.0024, 1.15};
        }
        if (std::strcmp(q, "ultra") == 0) {
            return {4096, 0.0014, 0.75};
        }
    }
    // Default "high": 2048x2048 with soft PCF blur and tight depth-scaled bias.
    return {2048, 0.0020, 1.0};
}

static void record_world_aabb(const void *delegate, const double wmin[3], const double wmax[3]) {
    const double sx = wmax[0] - wmin[0];
    const double sy = wmax[1] - wmin[1];
    const double sz = wmax[2] - wmin[2];
    if (!std::isfinite(sx) || !std::isfinite(sy) || !std::isfinite(sz)) return;
    if (sx < 0.0 || sy < 0.0 || sz < 0.0) return;

    const double diag = std::sqrt(sx * sx + sy * sy + sz * sz);
    if (!std::isfinite(diag) || diag < 1e-4 || diag > 500.0) return;

    // Classify 3D shadow-casting subjects vs huge thin ground planes.
    // A large flat ground plane (e.g. 50x50x0.01 m) has one tiny axis and a large
    // horizontal span; excluding it from caster_bounds keeps shadow texels concentrated
    // on robots, props, cloth, and fluid without wasting resolution on empty floor.
    double dims[3] = {sx, sy, sz};
    std::sort(dims, dims + 3);
    const bool is_large_flat_plane = (dims[2] > 16.0 && dims[0] < 0.25);
    const bool is_caster = (!is_large_flat_plane && diag <= 45.0);

    std::lock_guard<std::mutex> lk(g_bounds_mu);
    if (delegate != nullptr && delegate != g_bounds_delegate) {
        g_bounds_delegate = delegate;
        g_all_bounds.reset();
        g_caster_bounds.reset();
    }
    g_all_bounds.expand_box(wmin, wmax);
    if (is_caster) {
        g_caster_bounds.expand_box(wmin, wmax);
    }
}

static SceneBoundsSnapshot compute_snapshot_from_aabbs(const Aabb &caster, const Aabb &all) {
    SceneBoundsSnapshot snap{{0.0, 0.0, 0.0}, 4.5, false};
    const Aabb *chosen = caster.valid ? &caster : (all.valid ? &all : nullptr);
    if (!chosen) return snap;

    snap.center[0] = 0.5 * (chosen->min[0] + chosen->max[0]);
    snap.center[1] = 0.5 * (chosen->min[1] + chosen->max[1]);
    snap.center[2] = 0.5 * (chosen->min[2] + chosen->max[2]);
    const double hx = 0.5 * (chosen->max[0] - chosen->min[0]);
    const double hy = 0.5 * (chosen->max[1] - chosen->min[1]);
    const double hz = 0.5 * (chosen->max[2] - chosen->min[2]);
    snap.radius = std::sqrt(hx * hx + hy * hy + hz * hz);
    snap.valid = std::isfinite(snap.radius) && snap.radius > 1e-4;
    return snap;
}

static SceneBoundsSnapshot snapshot_scene_bounds() {
    std::lock_guard<std::mutex> lk(g_bounds_mu);
    return compute_snapshot_from_aabbs(g_caster_bounds, g_all_bounds);
}

static RawGfMatrix4d mat_mul(const RawGfMatrix4d &A, const RawGfMatrix4d &B) {
    RawGfMatrix4d M{};
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            double s = 0.0;
            for (int k = 0; k < 4; ++k) {
                s += A.m[r][k] * B.m[k][c];
            }
            M.m[r][c] = s;
        }
    }
    return M;
}

static void build_ortho_basis(double lx, double ly, double lz,
                              double &rx, double &ry, double &rz,
                              double &tx, double &ty, double &tz) {
    double ux = 0.0, uy = 1.0, uz = 0.0;
    if (std::fabs(ly) > 0.95) {
        ux = 0.0;
        uy = 0.0;
        uz = 1.0;
    }
    rx = uy * lz - uz * ly;
    ry = uz * lx - ux * lz;
    rz = ux * ly - uy * lx;
    const double rlen = std::sqrt(rx * rx + ry * ry + rz * rz);
    if (rlen > 1e-9) {
        rx /= rlen;
        ry /= rlen;
        rz /= rlen;
    } else {
        rx = 1.0;
        ry = 0.0;
        rz = 0.0;
    }
    tx = ly * rz - lz * ry;
    ty = lz * rx - lx * rz;
    tz = lx * ry - ly * rx;
}

static RawGfMatrix4d make_look_at(double ex, double ey, double ez,
                                  double lx, double ly, double lz) {
    double rx, ry, rz, tx, ty, tz;
    build_ortho_basis(lx, ly, lz, rx, ry, rz, tx, ty, tz);

    // OpenUSD row-major View matrix (p_cam = p_world * V), camera looks down -L.
    RawGfMatrix4d V{};
    V.m[0][0] = rx;
    V.m[1][0] = ry;
    V.m[2][0] = rz;
    V.m[3][0] = -(rx * ex + ry * ey + rz * ez);

    V.m[0][1] = tx;
    V.m[1][1] = ty;
    V.m[2][1] = tz;
    V.m[3][1] = -(tx * ex + ty * ey + tz * ez);

    V.m[0][2] = lx;
    V.m[1][2] = ly;
    V.m[2][2] = lz;
    V.m[3][2] = -(lx * ex + ly * ey + lz * ez);

    V.m[3][3] = 1.0;
    return V;
}

static RawGfMatrix4d compute_directional_matrix(RawGfVec4f light_pos,
                                                const SceneBoundsSnapshot &bounds,
                                                double extent_override,
                                                double depth_override,
                                                int resolution,
                                                bool auto_fit) {
    double lx = static_cast<double>(light_pos.v[0]);
    double ly = static_cast<double>(light_pos.v[1]);
    double lz = static_cast<double>(light_pos.v[2]);
    double len = std::sqrt(lx * lx + ly * ly + lz * lz);
    if (len < 1e-6) {
        lx = 0.4;
        ly = 0.8;
        lz = 0.4;
        len = std::sqrt(lx * lx + ly * ly + lz * lz);
    }
    lx /= len;
    ly /= len;
    lz /= len;

    double cx = 0.0, cy = 0.0, cz = 0.0;
    double extent = (extent_override > 0.0) ? extent_override : 8.0;
    if (auto_fit && bounds.valid) {
        cx = bounds.center[0];
        cy = bounds.center[1];
        cz = bounds.center[2];
        if (extent_override <= 0.0) {
            extent = std::clamp(bounds.radius * 1.45 + 0.65, 2.5, 40.0);
        }
    }
    const double near_far = (depth_override > 0.0) ? depth_override : std::max(24.0, extent * 5.0);

    // Snap frustum center to shadow-map texel grid in light space to prevent edge shimmer.
    double rx, ry, rz, tx, ty, tz;
    build_ortho_basis(lx, ly, lz, rx, ry, rz, tx, ty, tz);
    if (resolution >= 64) {
        const double texel = (2.0 * extent) / static_cast<double>(resolution);
        const double cu = cx * rx + cy * ry + cz * rz;
        const double cv = cx * tx + cy * ty + cz * tz;
        const double cw = cx * lx + cy * ly + cz * lz;
        const double su = std::floor(cu / texel + 0.5) * texel;
        const double sv = std::floor(cv / texel + 0.5) * texel;
        cx = su * rx + sv * tx + cw * lx;
        cy = su * ry + sv * ty + cw * ly;
        cz = su * rz + sv * tz + cw * lz;
    }

    const double dist = near_far * 0.5;
    const double ex = cx + lx * dist;
    const double ey = cy + ly * dist;
    const double ez = cz + lz * dist;
    const RawGfMatrix4d V = make_look_at(ex, ey, ez, lx, ly, lz);

    const double inv_e = 1.0 / extent;
    const double z_near = 0.1;
    const double z_far = near_far;
    RawGfMatrix4d P{};
    P.m[0][0] = inv_e;
    P.m[1][1] = inv_e;
    P.m[2][2] = -2.0 / (z_far - z_near);
    P.m[3][2] = -(z_far + z_near) / (z_far - z_near);
    P.m[3][3] = 1.0;
    return mat_mul(V, P);
}

static RawGfMatrix4d compute_positional_matrix(RawGfVec4f light_pos,
                                               RawGfVec3f spot_dir,
                                               float spot_cutoff_deg,
                                               const SceneBoundsSnapshot &bounds,
                                               double extent_override,
                                               double depth_override,
                                               bool auto_fit) {
    const double px = static_cast<double>(light_pos.v[0]);
    const double py = static_cast<double>(light_pos.v[1]);
    const double pz = static_cast<double>(light_pos.v[2]);

    double cx = 0.0, cy = 0.0, cz = 0.0;
    double radius = (extent_override > 0.0) ? extent_override : 6.0;
    if (auto_fit && bounds.valid) {
        cx = bounds.center[0];
        cy = bounds.center[1];
        cz = bounds.center[2];
        if (extent_override <= 0.0) {
            radius = std::clamp(bounds.radius * 1.25 + 0.5, 2.0, 35.0);
        }
    }

    // Determine forward direction (from light toward scene) and half-angle FOV.
    double fx = cx - px;
    double fy = cy - py;
    double fz = cz - pz;
    double dist = std::sqrt(fx * fx + fy * fy + fz * fz);
    if (dist < 1e-4) {
        fx = 0.0;
        fy = -1.0;
        fz = 0.0;
        dist = 1.0;
    } else {
        fx /= dist;
        fy /= dist;
        fz /= dist;
    }

    double fov_deg = 90.0;
    double proj_dist = dist;
    const double sdx = static_cast<double>(spot_dir.v[0]);
    const double sdy = static_cast<double>(spot_dir.v[1]);
    const double sdz = static_cast<double>(spot_dir.v[2]);
    const double sd_len = std::sqrt(sdx * sdx + sdy * sdy + sdz * sdz);
    if (spot_cutoff_deg > 1.0f && spot_cutoff_deg < 89.0f && sd_len > 1e-4) {
        // Focused SpotLight (UsdLux.ShapingAPI): strictly honor authored cone direction & angle.
        const double ux = sdx / sd_len;
        const double uy = sdy / sd_len;
        const double uz = sdz / sd_len;
        const double dot_c = (cx - px) * ux + (cy - py) * uy + (cz - pz) * uz;
        fx = ux;
        fy = uy;
        fz = uz;
        if (dot_c > 0.25) {
            proj_dist = dot_c;
        }
        fov_deg = std::clamp(static_cast<double>(spot_cutoff_deg) * 2.0, 15.0, 125.0);
    } else if (spot_cutoff_deg >= 89.0f && spot_cutoff_deg <= 91.0f && sd_len > 1e-4) {
        // Directional area emitters (UsdLux.RectLight / UsdLux.DiskLight emit into local -Z hemisphere).
        const double ux = sdx / sd_len;
        const double uy = sdy / sd_len;
        const double uz = sdz / sd_len;
        const double dot_c = (cx - px) * ux + (cy - py) * uy + (cz - pz) * uz;
        if (dot_c > 0.15) {
            // Aim slightly toward scene center while staying aligned with the emitter normal.
            const double bx = 0.65 * ux + 0.35 * fx;
            const double by = 0.65 * uy + 0.35 * fy;
            const double bz = 0.65 * uz + 0.35 * fz;
            const double blen = std::sqrt(bx * bx + by * by + bz * bz);
            if (blen > 1e-4) {
                fx = bx / blen;
                fy = by / blen;
                fz = bz / blen;
            }
            proj_dist = dot_c;
        } else {
            fx = ux;
            fy = uy;
            fz = uz;
        }
        const double half_rad = std::atan2(radius, std::max(proj_dist, 0.35));
        fov_deg = std::clamp((half_rad * 2.0) * (180.0 / kPi) + 14.0, 35.0, 122.0);
    } else {
        const double half_rad = std::atan2(radius, std::max(dist, 0.35));
        fov_deg = std::clamp((half_rad * 2.0) * (180.0 / kPi) + 12.0, 28.0, 120.0);
    }

    // Camera looks down -Z, so +Z axis is L = -forward.
    const RawGfMatrix4d V = make_look_at(px, py, pz, -fx, -fy, -fz);

    const double z_near = std::clamp(proj_dist - radius * 1.4, 0.12, 2.0);
    const double z_far = (depth_override > 0.0)
                             ? std::max(z_near + 2.0, depth_override)
                             : std::max(z_near + 4.0, proj_dist + radius * 2.5);
    const double f = 1.0 / std::tan(0.5 * fov_deg * (kPi / 180.0));

    // OpenUSD row-major right-handed OpenGL perspective matrix (z_ndc in [-1, 1]).
    RawGfMatrix4d P{};
    P.m[0][0] = f;
    P.m[1][1] = f;
    P.m[2][2] = -(z_far + z_near) / (z_far - z_near);
    P.m[2][3] = -1.0;
    P.m[3][2] = -(2.0 * z_far * z_near) / (z_far - z_near);
    P.m[3][3] = 0.0;
    return mat_mul(V, P);
}

// Matches pxrInternal_v0_25_11__pxrReserved__::HdxShadowMatrixComputation vtable layout:
//   vtable[0]    = Compute(GfVec4f const&, CameraUtilConformWindowPolicy)
//   vtable[1]    = Compute(CameraUtilFraming const&, CameraUtilConformWindowPolicy)
//   vtable[2..3] = virtual ~HdxShadowMatrixComputation()
class RadeonShadowMatrixComputation {
public:
    RadeonShadowMatrixComputation(RawGfVec4f light_pos,
                                  RawGfVec3f spot_dir,
                                  float spot_cutoff,
                                  double extent_override,
                                  double depth_override,
                                  int resolution,
                                  bool auto_fit)
        : light_pos_(light_pos),
          spot_dir_(spot_dir),
          spot_cutoff_(spot_cutoff),
          extent_override_(extent_override),
          depth_override_(depth_override),
          resolution_(resolution),
          auto_fit_(auto_fit) {}

    virtual std::vector<RawGfMatrix4d> ComputeViewport(const void * /*viewport*/, int /*policy*/) {
        return compute_matrix();
    }

    virtual std::vector<RawGfMatrix4d> ComputeFraming(const void * /*framing*/, int /*policy*/) {
        return compute_matrix();
    }

    virtual ~RadeonShadowMatrixComputation() = default;

private:
    std::vector<RawGfMatrix4d> compute_matrix() const {
        const SceneBoundsSnapshot bounds = snapshot_scene_bounds();
        if (light_pos_.v[3] >= 0.5f) {
            return std::vector<RawGfMatrix4d>{compute_positional_matrix(
                light_pos_, spot_dir_, spot_cutoff_, bounds, extent_override_, depth_override_, auto_fit_)};
        }
        return std::vector<RawGfMatrix4d>{compute_directional_matrix(
            light_pos_, bounds, extent_override_, depth_override_, resolution_, auto_fit_)};
    }

    RawGfVec4f light_pos_;
    RawGfVec3f spot_dir_;
    float spot_cutoff_;
    double extent_override_;
    double depth_override_;
    int resolution_;
    bool auto_fit_;
};

// Byte-exact layout verified against OpenUSD 25.11 libusd_hdx.so
struct RawHdxShadowParams {
    std::shared_ptr<RadeonShadowMatrixComputation> shadowMatrix; // 0x00 (16 bytes)
    double bias;                                                 // 0x10 (8 bytes)
    double blur;                                                 // 0x18 (8 bytes)
    int32_t resolution;                                          // 0x20 (4 bytes)
    bool enabled;                                                // 0x24 (1 byte)
};
static_assert(sizeof(RawHdxShadowParams) == 0x28, "HdxShadowParams ABI mismatch");

struct CountedShadowParams {
    RawHdxShadowParams data;
    std::atomic<int32_t> count;
};
static_assert(offsetof(CountedShadowParams, count) == 0x28, "CountedShadowParams count offset mismatch");
static_assert(sizeof(CountedShadowParams) == 0x30, "CountedShadowParams size mismatch");

struct alignas(8) RawHdRprimCollectionStorage {
    unsigned char bytes[0x68];
};

struct CountedCollection {
    RawHdRprimCollectionStorage data;
    std::atomic<int32_t> count;
};
static_assert(offsetof(CountedCollection, count) == 0x68, "CountedCollection count offset mismatch");
static_assert(sizeof(CountedCollection) == 0x70, "CountedCollection size mismatch");

using set_render_params_fn = void (*)(void *, const void *);
using set_lighting_state_fn = void (*)(void *, const void *);
using set_enable_shadows_fn = void (*)(void *, bool);
using set_collection_fn = void (*)(void *, const void *);
using hdst_light_get_fn = RawVtValue *(*)(RawVtValue *, const void *, const RawTfToken *);
using usdi_get_light_param_fn = RawVtValue *(*)(RawVtValue *, void *, const void *, const RawTfToken *);
using usdi_get_extent_fn = RawGfRange3d *(*)(RawGfRange3d *, void *, const void *);
using usdi_get_transform_fn = RawGfMatrix4d *(*)(RawGfMatrix4d *, void *, const void *);
using tf_token_immortal_ctor_fn = void (*)(RawTfToken *, const char *, int);
using glf_bool_fn = bool (*)(const void *);
using glf_get_pos_fn = const RawGfVec4f &(*)(const void *);
using glf_get_vec3_fn = const RawGfVec3f &(*)(const void *);
using glf_get_float_ref_fn = const float &(*)(const void *);
using glf_get_float_val_fn = float (*)(const void *);
using glf_get_int_val_fn = int (*)(const void *);
using glf_set_lights_fn = void (*)(void *, const void *);
using collection_copy_ctor_fn = void (*)(void *, const void *);
using collection_dtor_fn = void (*)(void *);

static void *g_hdx = nullptr;
static void *g_hdst = nullptr;
static void *g_hd = nullptr;
static void *g_glf = nullptr;
static void *g_tf = nullptr;
static void *g_usdi = nullptr;

static set_render_params_fn g_real_set_render_params = nullptr;
static set_lighting_state_fn g_real_set_lighting_state = nullptr;
static set_enable_shadows_fn g_real_set_enable_shadows = nullptr;
static set_collection_fn g_real_set_collection = nullptr;
static hdst_light_get_fn g_real_hdst_light_get = nullptr;
static usdi_get_light_param_fn g_real_usdi_get_light_param = nullptr;
static usdi_get_extent_fn g_real_usdi_get_extent = nullptr;
static usdi_get_transform_fn g_real_usdi_get_transform = nullptr;
static tf_token_immortal_ctor_fn g_tf_token_ctor = nullptr;
static glf_bool_fn g_glf_has_shadow = nullptr;
static glf_bool_fn g_glf_is_dome = nullptr;
static glf_bool_fn g_glf_is_cam_light = nullptr;
static glf_get_pos_fn g_glf_get_pos = nullptr;
static glf_get_vec3_fn g_glf_get_spot_dir = nullptr;
static glf_get_float_ref_fn g_glf_get_spot_cutoff = nullptr;
static glf_get_float_val_fn g_glf_get_shadow_bias = nullptr;
static glf_get_float_val_fn g_glf_get_shadow_blur = nullptr;
static glf_get_int_val_fn g_glf_get_shadow_res = nullptr;
static glf_set_lights_fn g_real_glf_set_lights = nullptr;
static collection_copy_ctor_fn g_collection_copy_ctor = nullptr;
static collection_dtor_fn g_collection_dtor = nullptr;
static void *g_ti_shadow_params = nullptr;
static void *g_ti_collection = nullptr;
static void *g_ti_glf_light = nullptr;

static RawTfToken g_tok_shadow_params{0};
static RawTfToken g_tok_shadow_collection{0};
static RawTfToken g_tok_params{0};
static RawTfToken g_tok_has_shadow{0};
static RawTfToken g_tok_shadow_enable{0};
static bool g_tokens_ready = false;

static std::mutex g_collection_mu;
static bool g_has_scene_collection = false;
static RawHdRprimCollectionStorage g_scene_collection{};

static int g_logged_enable = 0;
static int g_logged_shadow_params = 0;
static int g_logged_shadow_collection = 0;
static int g_logged_stage_lighting = 0;
static std::atomic<bool> g_scene_light_seen{false};
static std::atomic<bool> g_non_dome_light_seen{false};

static int find_libs_cb(struct dl_phdr_info *info, size_t /*size*/, void * /*data*/) {
    if (!info->dlpi_name) return 0;
    if (!g_hdx && std::strstr(info->dlpi_name, "libusd_hdx.so"))
        g_hdx = dlopen(info->dlpi_name, RTLD_LAZY | RTLD_NOLOAD);
    if (!g_hdst && std::strstr(info->dlpi_name, "libusd_hdSt.so"))
        g_hdst = dlopen(info->dlpi_name, RTLD_LAZY | RTLD_NOLOAD);
    if (!g_hd && std::strstr(info->dlpi_name, "libusd_hd.so"))
        g_hd = dlopen(info->dlpi_name, RTLD_LAZY | RTLD_NOLOAD);
    if (!g_glf && std::strstr(info->dlpi_name, "libusd_glf.so"))
        g_glf = dlopen(info->dlpi_name, RTLD_LAZY | RTLD_NOLOAD);
    if (!g_tf && std::strstr(info->dlpi_name, "libusd_tf.so"))
        g_tf = dlopen(info->dlpi_name, RTLD_LAZY | RTLD_NOLOAD);
    if (!g_usdi && std::strstr(info->dlpi_name, "libusd_usdImaging.so"))
        g_usdi = dlopen(info->dlpi_name, RTLD_LAZY | RTLD_NOLOAD);
    return 0;
}

static void resolve_symbols() {
    if (!g_hdx || !g_hdst || !g_hd || !g_glf || !g_tf || !g_usdi) {
        dl_iterate_phdr(find_libs_cb, nullptr);
    }
    if (g_hdx) {
        if (!g_real_set_render_params)
            g_real_set_render_params = reinterpret_cast<set_render_params_fn>(dlsym(g_hdx, SYM_SET_RENDER_PARAMS));
        if (!g_real_set_lighting_state)
            g_real_set_lighting_state = reinterpret_cast<set_lighting_state_fn>(dlsym(g_hdx, SYM_SET_LIGHTING_STATE));
        if (!g_real_set_enable_shadows)
            g_real_set_enable_shadows = reinterpret_cast<set_enable_shadows_fn>(dlsym(g_hdx, SYM_SET_ENABLE_SHADOWS));
        if (!g_real_set_collection)
            g_real_set_collection = reinterpret_cast<set_collection_fn>(dlsym(g_hdx, SYM_SET_COLLECTION));
        if (!g_ti_shadow_params)
            g_ti_shadow_params = dlsym(g_hdx, SYM_VT_TI_SHADOW_PARAMS);
        if (!g_ti_collection)
            g_ti_collection = dlsym(g_hdx, SYM_VT_TI_COLLECTION);
    }
    if (g_hdst) {
        if (!g_real_hdst_light_get)
            g_real_hdst_light_get = reinterpret_cast<hdst_light_get_fn>(dlsym(g_hdst, SYM_HDST_LIGHT_GET));
        if (!g_ti_glf_light)
            g_ti_glf_light = dlsym(g_hdst, SYM_VT_TI_GLF_LIGHT);
    }
    if (g_usdi) {
        if (!g_real_usdi_get_light_param)
            g_real_usdi_get_light_param =
                reinterpret_cast<usdi_get_light_param_fn>(dlsym(g_usdi, SYM_USDI_GET_LIGHT_PARAM));
        if (!g_real_usdi_get_extent)
            g_real_usdi_get_extent =
                reinterpret_cast<usdi_get_extent_fn>(dlsym(g_usdi, SYM_USDI_GET_EXTENT));
        if (!g_real_usdi_get_transform)
            g_real_usdi_get_transform =
                reinterpret_cast<usdi_get_transform_fn>(dlsym(g_usdi, SYM_USDI_GET_TRANSFORM));
    }
    if (g_hd) {
        if (!g_collection_copy_ctor)
            g_collection_copy_ctor = reinterpret_cast<collection_copy_ctor_fn>(dlsym(g_hd, SYM_COLLECTION_COPY_CTOR));
        if (!g_collection_dtor)
            g_collection_dtor = reinterpret_cast<collection_dtor_fn>(dlsym(g_hd, SYM_COLLECTION_DTOR));
    }
    if (g_glf) {
        if (!g_glf_has_shadow)
            g_glf_has_shadow = reinterpret_cast<glf_bool_fn>(dlsym(g_glf, SYM_GLF_HAS_SHADOW));
        if (!g_glf_is_dome)
            g_glf_is_dome = reinterpret_cast<glf_bool_fn>(dlsym(g_glf, SYM_GLF_IS_DOME));
        if (!g_glf_is_cam_light)
            g_glf_is_cam_light = reinterpret_cast<glf_bool_fn>(dlsym(g_glf, SYM_GLF_IS_CAM_LIGHT));
        if (!g_glf_get_pos)
            g_glf_get_pos = reinterpret_cast<glf_get_pos_fn>(dlsym(g_glf, SYM_GLF_GET_POS));
        if (!g_glf_get_spot_dir)
            g_glf_get_spot_dir = reinterpret_cast<glf_get_vec3_fn>(dlsym(g_glf, SYM_GLF_GET_SPOT_DIR));
        if (!g_glf_get_spot_cutoff)
            g_glf_get_spot_cutoff = reinterpret_cast<glf_get_float_ref_fn>(dlsym(g_glf, SYM_GLF_GET_SPOT_CUTOFF));
        if (!g_glf_get_shadow_bias)
            g_glf_get_shadow_bias = reinterpret_cast<glf_get_float_val_fn>(dlsym(g_glf, SYM_GLF_GET_SHADOW_BIAS));
        if (!g_glf_get_shadow_blur)
            g_glf_get_shadow_blur = reinterpret_cast<glf_get_float_val_fn>(dlsym(g_glf, SYM_GLF_GET_SHADOW_BLUR));
        if (!g_glf_get_shadow_res)
            g_glf_get_shadow_res = reinterpret_cast<glf_get_int_val_fn>(dlsym(g_glf, SYM_GLF_GET_SHADOW_RES));
        if (!g_real_glf_set_lights)
            g_real_glf_set_lights = reinterpret_cast<glf_set_lights_fn>(dlsym(g_glf, SYM_GLF_SET_LIGHTS));
    }
    if (g_tf) {
        if (!g_tf_token_ctor)
            g_tf_token_ctor = reinterpret_cast<tf_token_immortal_ctor_fn>(dlsym(g_tf, SYM_TF_TOKEN_CTOR));
    }
    if (!g_tokens_ready && g_tf_token_ctor) {
        g_tf_token_ctor(&g_tok_shadow_params, "shadowParams", 0);
        g_tf_token_ctor(&g_tok_shadow_collection, "shadowCollection", 0);
        g_tf_token_ctor(&g_tok_params, "params", 0);
        g_tf_token_ctor(&g_tok_has_shadow, "hasShadow", 0);
        g_tf_token_ctor(&g_tok_shadow_enable, "shadow:enable", 0);
        g_tokens_ready = true;
    }
}

static void destroy_vt_value(RawVtValue &v) {
    if (v.info == 0) return;
    if ((v.info & 3ULL) != 3ULL) {
        void **ti = reinterpret_cast<void **>(v.info & ~7ULL);
        auto dtor = reinterpret_cast<void (*)(void *)>(ti[4]);
        if (dtor) dtor(&v.storage);
    }
    v.storage = nullptr;
    v.info = 0;
}

static bool same_token(const RawTfToken *a, const RawTfToken *b) {
    if (!a || !b) return false;
    return (a->rep & ~7ULL) == (b->rep & ~7ULL) && (a->rep & ~7ULL) != 0;
}

static void maybe_enable_shadows(void *self, const char *hook_name) {
    if (!shadows_enabled_by_env() || !self) return;
    if (g_real_set_enable_shadows) {
        g_real_set_enable_shadows(self, true);
        if (!g_logged_enable) {
            g_logged_enable = 1;
            std::fprintf(stderr,
                         "[isaac-radeon-storm-shadow-shim] enabled HdxTaskController::SetEnableShadows(true) via %s\n",
                         hook_name);
        }
    }
}

} // namespace

extern "C" {

// Pure-C helpers exported for offline unit tests (tests/test_pxr_storm_shadow_shim.py).
void isaac_radeon_fit_scene_bounds(const double *aabbs_xyz_minmax,
                                   int count,
                                   double out_center[3],
                                   double *out_radius,
                                   int *out_valid) {
    Aabb all{}, caster{};
    all.reset();
    caster.reset();
    for (int i = 0; i < count; ++i) {
        const double *b = aabbs_xyz_minmax + i * 6;
        const double sx = b[3] - b[0];
        const double sy = b[4] - b[1];
        const double sz = b[5] - b[2];
        if (!std::isfinite(sx) || !std::isfinite(sy) || !std::isfinite(sz)) continue;
        if (sx < 0.0 || sy < 0.0 || sz < 0.0) continue;
        const double diag = std::sqrt(sx * sx + sy * sy + sz * sz);
        if (!std::isfinite(diag) || diag < 1e-4 || diag > 500.0) continue;
        double dims[3] = {sx, sy, sz};
        std::sort(dims, dims + 3);
        const bool is_large_flat_plane = (dims[2] > 16.0 && dims[0] < 0.25);
        all.expand_box(b, b + 3);
        if (!is_large_flat_plane && diag <= 45.0) {
            caster.expand_box(b, b + 3);
        }
    }
    const SceneBoundsSnapshot snap = compute_snapshot_from_aabbs(caster, all);
    out_center[0] = snap.center[0];
    out_center[1] = snap.center[1];
    out_center[2] = snap.center[2];
    *out_radius = snap.radius;
    *out_valid = snap.valid ? 1 : 0;
}

void isaac_radeon_compute_shadow_matrix(const float light_pos[4],
                                        const float spot_dir[3],
                                        float spot_cutoff_deg,
                                        const double scene_center[3],
                                        double scene_radius,
                                        int scene_valid,
                                        int resolution,
                                        double out_mat16[16]) {
    RawGfVec4f lp{{light_pos[0], light_pos[1], light_pos[2], light_pos[3]}};
    RawGfVec3f sd{{spot_dir[0], spot_dir[1], spot_dir[2]}};
    SceneBoundsSnapshot snap{{scene_center[0], scene_center[1], scene_center[2]}, scene_radius, scene_valid != 0};
    RawGfMatrix4d M = (lp.v[3] >= 0.5f)
                          ? compute_positional_matrix(lp, sd, spot_cutoff_deg, snap, 0.0, 0.0, true)
                          : compute_directional_matrix(lp, snap, 0.0, 0.0, resolution, true);
    std::memcpy(out_mat16, M.m, sizeof(M.m));
}

void _ZN35pxrInternal_v0_25_11__pxrReserved__17HdxTaskController15SetRenderParamsERKNS_19HdxRenderTaskParamsE(
    void *self, const void *params) {
    resolve_symbols();
    if (g_real_set_render_params) {
        g_real_set_render_params(self, params);
    }
    maybe_enable_shadows(self, "SetRenderParams");
}

void _ZN35pxrInternal_v0_25_11__pxrReserved__17HdxTaskController16SetLightingStateERKNS_9TfWeakPtrINS_24GlfSimpleLightingContextEEE(
    void *self, const void *ctx) {
    resolve_symbols();
    if (g_real_set_lighting_state) {
        g_real_set_lighting_state(self, ctx);
    }
    maybe_enable_shadows(self, "SetLightingState");
}

void _ZN35pxrInternal_v0_25_11__pxrReserved__17HdxTaskController13SetCollectionERKNS_17HdRprimCollectionE(
    void *self, const void *collection) {
    resolve_symbols();
    if (collection && g_collection_copy_ctor && g_collection_dtor) {
        std::lock_guard<std::mutex> lk(g_collection_mu);
        if (g_has_scene_collection) {
            g_collection_dtor(&g_scene_collection);
            g_has_scene_collection = false;
        }
        g_collection_copy_ctor(&g_scene_collection, collection);
        g_has_scene_collection = true;
    }
    if (g_real_set_collection) {
        g_real_set_collection(self, collection);
    }
}

void _ZN35pxrInternal_v0_25_11__pxrReserved__24GlfSimpleLightingContext9SetLightsERKSt6vectorINS_14GlfSimpleLightESaIS2_EE(
    void *self, const void *lights_vec) {
    resolve_symbols();
    if (!g_real_glf_set_lights) return;
    if (stage_lighting_only_by_env() && g_non_dome_light_seen.load(std::memory_order_relaxed) &&
        lights_vec && g_glf_is_cam_light) {
        const auto *vec_ptrs = reinterpret_cast<const void *const *>(lights_vec);
        const void *begin = vec_ptrs[0];
        const void *end = vec_ptrs[1];
        // Only suppress calls passing synthetic camera-space headlights; never strip UsdLux stage lights.
        if (begin != nullptr && begin != end && g_glf_is_cam_light(begin)) {
            static const void *kEmptyVec[3] = {nullptr, nullptr, nullptr};
            g_real_glf_set_lights(self, kEmptyVec);
            if (!g_logged_stage_lighting) {
                g_logged_stage_lighting = 1;
                std::fprintf(stderr,
                             "[isaac-radeon-storm-shadow-shim] suppressed synthetic camera headlight (stage UsdLux lights active)\n");
            }
            return;
        }
    }
    g_real_glf_set_lights(self, lights_vec);
}

RawGfRange3d *_ZN35pxrInternal_v0_25_11__pxrReserved__18UsdImagingDelegate9GetExtentERKNS_7SdfPathE(
    RawGfRange3d *sret, void *self, const void *id) {
    resolve_symbols();
    if (!g_real_usdi_get_extent) {
        sret->min[0] = sret->min[1] = sret->min[2] = std::numeric_limits<double>::infinity();
        sret->max[0] = sret->max[1] = sret->max[2] = -std::numeric_limits<double>::infinity();
        return sret;
    }
    g_real_usdi_get_extent(sret, self, id);
    if (shadows_enabled_by_env() && auto_fit_enabled_by_env() && g_real_usdi_get_transform &&
        sret->min[0] <= sret->max[0] && sret->min[1] <= sret->max[1] && sret->min[2] <= sret->max[2] &&
        std::isfinite(sret->min[0]) && std::isfinite(sret->max[0])) {
        RawGfMatrix4d xf{};
        g_real_usdi_get_transform(&xf, self, id);
        double wmin[3] = {std::numeric_limits<double>::infinity(),
                          std::numeric_limits<double>::infinity(),
                          std::numeric_limits<double>::infinity()};
        double wmax[3] = {-std::numeric_limits<double>::infinity(),
                          -std::numeric_limits<double>::infinity(),
                          -std::numeric_limits<double>::infinity()};
        for (int mask = 0; mask < 8; ++mask) {
            const double lx = (mask & 1) ? sret->max[0] : sret->min[0];
            const double ly = (mask & 2) ? sret->max[1] : sret->min[1];
            const double lz = (mask & 4) ? sret->max[2] : sret->min[2];
            const double wx = lx * xf.m[0][0] + ly * xf.m[1][0] + lz * xf.m[2][0] + xf.m[3][0];
            const double wy = lx * xf.m[0][1] + ly * xf.m[1][1] + lz * xf.m[2][1] + xf.m[3][1];
            const double wz = lx * xf.m[0][2] + ly * xf.m[1][2] + lz * xf.m[2][2] + xf.m[3][2];
            wmin[0] = std::min(wmin[0], wx);
            wmin[1] = std::min(wmin[1], wy);
            wmin[2] = std::min(wmin[2], wz);
            wmax[0] = std::max(wmax[0], wx);
            wmax[1] = std::max(wmax[1], wy);
            wmax[2] = std::max(wmax[2], wz);
        }
        record_world_aabb(self, wmin, wmax);
    }
    return sret;
}

RawVtValue *_ZN35pxrInternal_v0_25_11__pxrReserved__18UsdImagingDelegate18GetLightParamValueERKNS_7SdfPathERKNS_7TfTokenE(
    RawVtValue *sret, void *self, const void *id, const RawTfToken *token) {
    resolve_symbols();
    if (!g_real_usdi_get_light_param) {
        sret->storage = nullptr;
        sret->info = 0;
        return sret;
    }
    g_real_usdi_get_light_param(sret, self, id, token);
    if (shadows_enabled_by_env() && sret->info == 0 && g_tokens_ready &&
        same_token(token, &g_tok_has_shadow)) {
        g_real_usdi_get_light_param(sret, self, id, &g_tok_shadow_enable);
    }
    return sret;
}

RawVtValue *_ZNK35pxrInternal_v0_25_11__pxrReserved__9HdStLight3GetERKNS_7TfTokenE(
    RawVtValue *sret, const void *self, const RawTfToken *token) {
    resolve_symbols();
    if (!g_real_hdst_light_get || !token) {
        sret->storage = nullptr;
        sret->info = 0;
        return sret;
    }

    // OpenUSD 25.11 HdxShadowTask::Sync only queries GetSprim for simpleLight/distantLight;
    // for SphereLight/RectLight/DiskLight it can invoke HdStLight::Get(nullptr, shadowCollection).
    // Guard against the NULL dereference and still supply the active scene collection.
    if (!self) {
        sret->storage = nullptr;
        sret->info = 0;
        if (shadows_enabled_by_env() && g_tokens_ready &&
            same_token(token, &g_tok_shadow_collection) &&
            g_ti_collection && g_collection_copy_ctor) {
            std::lock_guard<std::mutex> lk(g_collection_mu);
            if (g_has_scene_collection) {
                auto *counted = static_cast<CountedCollection *>(::operator new(sizeof(CountedCollection)));
                g_collection_copy_ctor(&counted->data, &g_scene_collection);
                new (&counted->count) std::atomic<int32_t>(1);
                sret->storage = counted;
                sret->info = reinterpret_cast<uintptr_t>(g_ti_collection);
            }
        }
        return sret;
    }

    g_real_hdst_light_get(sret, self, token);
    g_scene_light_seen.store(true, std::memory_order_relaxed);
    if (g_tokens_ready && same_token(token, &g_tok_params) &&
        g_ti_glf_light && g_glf_is_dome &&
        sret->info != 0 &&
        (sret->info & ~7ULL) == reinterpret_cast<uintptr_t>(g_ti_glf_light) &&
        sret->storage != nullptr &&
        !g_glf_is_dome(sret->storage)) {
        g_non_dome_light_seen.store(true, std::memory_order_relaxed);
    }
    if (!shadows_enabled_by_env() || !g_tokens_ready) {
        return sret;
    }

    if (same_token(token, &g_tok_shadow_collection) &&
        g_ti_collection && g_collection_copy_ctor) {
        std::lock_guard<std::mutex> lk(g_collection_mu);
        if (g_has_scene_collection) {
            destroy_vt_value(*sret);
            auto *counted = static_cast<CountedCollection *>(::operator new(sizeof(CountedCollection)));
            g_collection_copy_ctor(&counted->data, &g_scene_collection);
            new (&counted->count) std::atomic<int32_t>(1);

            sret->storage = counted;
            sret->info = reinterpret_cast<uintptr_t>(g_ti_collection);

            if (!g_logged_shadow_collection) {
                g_logged_shadow_collection = 1;
                std::fprintf(stderr,
                             "[isaac-radeon-storm-shadow-shim] supplied scene HdRprimCollection for shadowCollection\n");
            }
            return sret;
        }
    }

    if (sret->info != 0) {
        return sret;
    }

    if (same_token(token, &g_tok_shadow_params) &&
        g_ti_shadow_params && g_ti_glf_light &&
        g_glf_has_shadow && g_glf_is_dome && g_glf_get_pos) {
        RawVtValue params_val{nullptr, 0};
        g_real_hdst_light_get(&params_val, self, &g_tok_params);
        bool make_shadow = false;
        RawGfVec4f light_pos{{0.0f, 1.0f, 0.0f, 0.0f}};
        RawGfVec3f spot_dir{{0.0f, 0.0f, -1.0f}};
        float spot_cutoff = 180.0f;
        float usd_bias = 0.0f;
        float usd_blur = 0.0f;
        int usd_res = 0;
        if (params_val.info != 0 &&
            (params_val.info & ~7ULL) == reinterpret_cast<uintptr_t>(g_ti_glf_light) &&
            params_val.storage != nullptr) {
            const void *glf_light = params_val.storage;
            if (g_glf_has_shadow(glf_light) && !g_glf_is_dome(glf_light)) {
                make_shadow = true;
                light_pos = g_glf_get_pos(glf_light);
                if (g_glf_get_spot_dir) spot_dir = g_glf_get_spot_dir(glf_light);
                if (g_glf_get_spot_cutoff) spot_cutoff = g_glf_get_spot_cutoff(glf_light);
                if (g_glf_get_shadow_bias) usd_bias = g_glf_get_shadow_bias(glf_light);
                if (g_glf_get_shadow_blur) usd_blur = g_glf_get_shadow_blur(glf_light);
                if (g_glf_get_shadow_res) usd_res = g_glf_get_shadow_res(glf_light);
            }
        }
        destroy_vt_value(params_val);

        if (make_shadow) {
            const QualityPreset preset = resolve_quality_preset();
            const bool auto_fit = auto_fit_enabled_by_env();
            const SceneBoundsSnapshot bounds = snapshot_scene_bounds();
            const double extent_override =
                env_present("ISAAC_RADEON_STORM_SHADOW_EXTENT")
                    ? env_double("ISAAC_RADEON_STORM_SHADOW_EXTENT", 8.0)
                    : 0.0;
            const double depth_override =
                env_present("ISAAC_RADEON_STORM_SHADOW_DEPTH")
                    ? env_double("ISAAC_RADEON_STORM_SHADOW_DEPTH", 40.0)
                    : 0.0;
            const double effective_extent =
                (extent_override > 0.0)
                    ? extent_override
                    : ((auto_fit && bounds.valid) ? std::clamp(bounds.radius * 1.45 + 0.65, 2.5, 40.0) : 8.0);
            const double effective_depth =
                (depth_override > 0.0) ? depth_override : std::max(24.0, effective_extent * 5.0);

            int resolution = preset.resolution;
            if (usd_res >= 256 && usd_res <= 8192 && usd_res != 512) {
                resolution = usd_res;
            }
            if (env_present("ISAAC_RADEON_STORM_SHADOW_RES")) {
                resolution = env_int("ISAAC_RADEON_STORM_SHADOW_RES", preset.resolution);
            }

            const bool is_positional = (light_pos.v[3] >= 0.5f);
            const bool is_focused_spot = (is_positional && spot_cutoff > 1.0f && spot_cutoff < 89.0f);
            const double res_scale = 2048.0 / static_cast<double>(std::max(512, resolution));
            double default_bias =
                is_positional
                    ? (-(is_focused_spot ? 0.00055 : 0.00085) * res_scale * preset.bias_scale)
                    : -std::clamp(((2.0 * effective_extent / static_cast<double>(resolution)) / effective_depth) *
                                      3.2 * preset.bias_scale,
                                  0.00035, 0.0020);
            double bias = (std::fabs(usd_bias) > 1e-6f) ? static_cast<double>(usd_bias) : default_bias;
            if (env_present("ISAAC_RADEON_STORM_SHADOW_BIAS")) {
                bias = env_double("ISAAC_RADEON_STORM_SHADOW_BIAS", default_bias);
            }

            double default_blur = std::clamp(effective_extent * preset.blur_scale, 0.005, 0.032);
            double blur = (usd_blur > 1e-5f) ? static_cast<double>(usd_blur) : default_blur;
            if (env_present("ISAAC_RADEON_STORM_SHADOW_BLUR")) {
                blur = env_double("ISAAC_RADEON_STORM_SHADOW_BLUR", default_blur);
            }

            auto *counted = new CountedShadowParams();
            counted->data.shadowMatrix = std::make_shared<RadeonShadowMatrixComputation>(
                light_pos, spot_dir, spot_cutoff, extent_override, depth_override, resolution, auto_fit);
            counted->data.bias = bias;
            counted->data.blur = blur;
            counted->data.resolution = resolution;
            counted->data.enabled = true;
            counted->count.store(1, std::memory_order_relaxed);

            sret->storage = counted;
            sret->info = reinterpret_cast<uintptr_t>(g_ti_shadow_params);

            if (g_logged_shadow_params < 4) {
                ++g_logged_shadow_params;
                std::fprintf(
                    stderr,
                    "[isaac-radeon-storm-shadow-shim] synthesized HdxShadowParams #%d "
                    "(kind=%s, res=%d, extent=%.2f, bias=%.5f, blur=%.4f, autoFit=%d, "
                    "center=[%.2f,%.2f,%.2f], lightPos=[%.2f,%.2f,%.2f,%.1f])\n",
                    g_logged_shadow_params,
                    is_positional ? "positional" : "directional",
                    resolution, effective_extent, bias, blur, auto_fit ? 1 : 0,
                    bounds.center[0], bounds.center[1], bounds.center[2],
                    light_pos.v[0], light_pos.v[1], light_pos.v[2], light_pos.v[3]);
            }
            return sret;
        }
    }

    return sret;
}

} // extern "C"

// ── Mesa OpenGL Interop Binary-Semaphore Guard ───────────────────────────────
// NVIDIA's carb.glinterop.plugin unconditionally invokes
//   glSemaphoreParameterui64vEXT(sem, 0x9595 /* GL_TIMELINE_SEMAPHORE_VALUE_NV */, &val)
// right after glSignalSemaphoreEXT() + glFlush() on every frame, even when `sem`
// was imported as a binary Vulkan FD semaphore (GL_SEMAPHORE_TYPE_BINARY_NV = 0x95B4).
// Per GL_NV_timeline_semaphore, setting GL_TIMELINE_SEMAPHORE_VALUE_NV (0x9595)
// on a binary semaphore is strictly GL_INVALID_OPERATION (1282), which Mesa
// RadeonSI enforces on every frame (flooding logs with 1282 warnings).
//
// This guard patches libGLEW's __glewSemaphoreParameterui64vEXT pointer on
// glFlush() (covering both GLX GUI and headless EGL without hooking glX/egl
// proc-address loaders). When pname == 0x9595, it queries the semaphore's actual
// type via glGetSemaphoreParameterivNV(sem, GL_SEMAPHORE_TYPE_NV):
//   - Timeline semaphores (GL_SEMAPHORE_TYPE_TIMELINE_NV = 0x95B5): forwarded!
//   - Binary semaphores (GL_SEMAPHORE_TYPE_BINARY_NV = 0x95B4) or contexts
//     without GL_NV_timeline_semaphore: clean no-op (zero GL_INVALID_OPERATION).

namespace {

using pfn_gl_sem_param_ui64v_t = void (*)(uint32_t, uint32_t, const uint64_t *);
using pfn_gl_get_sem_param_iv_t = void (*)(uint32_t, uint32_t, int32_t *);
using pfn_gl_get_integerv_t = void (*)(uint32_t, int32_t *);
using pfn_gl_get_stringi_t = const unsigned char *(*)(uint32_t, uint32_t);
using pfn_gl_flush_t = void (*)(void);
using pfn_glx_get_proc_t = void (*(*)(const unsigned char *))(void);
using pfn_egl_get_proc_t = void (*(*)(const char *))(void);

constexpr uint32_t kGlNumExtensions = 0x821Du;
constexpr uint32_t kGlExtensions = 0x1F03u;
constexpr uint32_t kGlTimelineSemaphoreValueNv = 0x9595u;
constexpr uint32_t kGlSemaphoreTypeNv = 0x95B3u;
constexpr uint32_t kGlSemaphoreTypeTimelineNv = 0x95B5u;

static std::atomic<pfn_gl_sem_param_ui64v_t> g_real_gl_sem_param{nullptr};
static std::atomic<pfn_gl_get_sem_param_iv_t> g_gl_get_sem_param_iv{nullptr};
static std::atomic<bool> g_gl_get_sem_param_iv_resolved{false};
static std::atomic<void **> g_glew_sem_param_slot{nullptr};
static std::atomic<int> g_has_nv_timeline_sem{-1};
static std::atomic<int> g_logged_gl_sem_guard{0};

static void *resolve_gl_symbol(const char *name) {
    if (void *s = dlsym(RTLD_NEXT, name)) return s;
    static const char *const kGlLibs[] = {
        "libGL.so.1",
        "libGLX.so.0",
        "libEGL.so.1",
        "libOpenGL.so.0",
        "libGLdispatch.so.0",
    };
    for (const char *lib : kGlLibs) {
        if (void *h = dlopen(lib, RTLD_LAZY | RTLD_NOLOAD)) {
            if (void *s = dlsym(h, name)) return s;
        }
    }
    return nullptr;
}

static void *resolve_gl_proc_address(const char *name) {
    if (auto *glx_gpa = reinterpret_cast<pfn_glx_get_proc_t>(resolve_gl_symbol("glXGetProcAddressARB"))) {
        if (void *p = reinterpret_cast<void *>(glx_gpa(reinterpret_cast<const unsigned char *>(name)))) {
            return p;
        }
    }
    if (auto *egl_gpa = reinterpret_cast<pfn_egl_get_proc_t>(resolve_gl_symbol("eglGetProcAddress"))) {
        if (void *p = reinterpret_cast<void *>(egl_gpa(name))) {
            return p;
        }
    }
    return resolve_gl_symbol(name);
}

static bool gl_context_supports_nv_timeline_semaphore() {
    int cached = g_has_nv_timeline_sem.load(std::memory_order_acquire);
    if (cached >= 0) return cached == 1;

    auto *fn_get_int = reinterpret_cast<pfn_gl_get_integerv_t>(resolve_gl_symbol("glGetIntegerv"));
    auto *fn_get_str = reinterpret_cast<pfn_gl_get_stringi_t>(resolve_gl_symbol("glGetStringi"));
    if (!fn_get_int || !fn_get_str) {
        return false;
    }

    int32_t num_ext = 0;
    fn_get_int(kGlNumExtensions, &num_ext);
    if (num_ext <= 0 || num_ext > 16384) {
        return false;
    }

    bool found = false;
    for (int32_t i = 0; i < num_ext; ++i) {
        const unsigned char *ext = fn_get_str(kGlExtensions, static_cast<uint32_t>(i));
        if (ext && std::strcmp(reinterpret_cast<const char *>(ext), "GL_NV_timeline_semaphore") == 0) {
            found = true;
            break;
        }
    }
    g_has_nv_timeline_sem.store(found ? 1 : 0, std::memory_order_release);
    return found;
}

static bool is_timeline_semaphore(uint32_t semaphore) {
    if (!gl_context_supports_nv_timeline_semaphore()) {
        return false;
    }
    if (!g_gl_get_sem_param_iv_resolved.load(std::memory_order_acquire)) {
        auto *fn = reinterpret_cast<pfn_gl_get_sem_param_iv_t>(
            resolve_gl_proc_address("glGetSemaphoreParameterivNV"));
        g_gl_get_sem_param_iv.store(fn, std::memory_order_release);
        g_gl_get_sem_param_iv_resolved.store(true, std::memory_order_release);
    }
    auto *fn_get_iv = g_gl_get_sem_param_iv.load(std::memory_order_acquire);
    if (!fn_get_iv) {
        return false;
    }
    int32_t sem_type = 0;
    fn_get_iv(semaphore, kGlSemaphoreTypeNv, &sem_type);
    return static_cast<uint32_t>(sem_type) == kGlSemaphoreTypeTimelineNv;
}

static void radeon_glSemaphoreParameterui64vEXT(
    uint32_t semaphore,
    uint32_t pname,
    const uint64_t *params) {
    if (pname == kGlTimelineSemaphoreValueNv &&
        !env_truthy("ISAAC_RADEON_DISABLE_GLINTEROP_SEMAPHORE_FIX") &&
        !is_timeline_semaphore(semaphore)) {
        if (g_logged_gl_sem_guard.exchange(1, std::memory_order_relaxed) == 0) {
            std::fprintf(
                stderr,
                "[isaac-radeon-storm-shadow-shim] guarded binary-semaphore "
                "glSemaphoreParameterui64vEXT(0x9595) to prevent Mesa GL_INVALID_OPERATION (1282)\n");
        }
        return;
    }
    auto *real_fn = g_real_gl_sem_param.load(std::memory_order_acquire);
    if (real_fn) {
        real_fn(semaphore, pname, params);
    }
}

static int find_glew_slot_cb(struct dl_phdr_info *info, size_t /*size*/, void *data) {
    if (!info->dlpi_name || !std::strstr(info->dlpi_name, "libGLEW.so")) {
        return 0;
    }
    void *h = dlopen(info->dlpi_name, RTLD_LAZY | RTLD_NOLOAD);
    if (!h) return 0;
    void *sym = dlsym(h, "__glewSemaphoreParameterui64vEXT");
    if (sym) {
        *static_cast<void ***>(data) = static_cast<void **>(sym);
        return 1;
    }
    return 0;
}

static void maybe_patch_glew_semaphore_param_slot() {
    if (env_truthy("ISAAC_RADEON_DISABLE_GLINTEROP_SEMAPHORE_FIX")) return;
    void **slot = g_glew_sem_param_slot.load(std::memory_order_acquire);
    if (!slot) {
        slot = static_cast<void **>(dlsym(RTLD_DEFAULT, "__glewSemaphoreParameterui64vEXT"));
        if (!slot) {
            dl_iterate_phdr(find_glew_slot_cb, &slot);
        }
        if (slot) {
            g_glew_sem_param_slot.store(slot, std::memory_order_release);
        } else {
            return;
        }
    }
    void *cur = *slot;
    void *wrapper = reinterpret_cast<void *>(&radeon_glSemaphoreParameterui64vEXT);
    if (cur && cur != wrapper) {
        g_real_gl_sem_param.store(reinterpret_cast<pfn_gl_sem_param_ui64v_t>(cur), std::memory_order_release);
        *slot = wrapper;
    }
}

} // namespace

extern "C" {

__attribute__((visibility("default")))
void glFlush(void) {
    static std::atomic<pfn_gl_flush_t> real_gl_flush{nullptr};
    auto *fn = real_gl_flush.load(std::memory_order_acquire);
    if (!fn) {
        fn = reinterpret_cast<pfn_gl_flush_t>(resolve_gl_symbol("glFlush"));
        if (fn) real_gl_flush.store(fn, std::memory_order_release);
    }
    if (fn) fn();
    maybe_patch_glew_semaphore_param_slot();
}

} // extern "C"
