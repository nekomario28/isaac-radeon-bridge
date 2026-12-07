#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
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
 *   - captures the active scene HdRprimCollection from HdxTaskController::SetCollection;
 *   - supplies HdxShadowParams (with an orthographic HdxShadowMatrixComputation aligned
 *     to each shadow-enabled non-dome light) and scene shadowCollection to HdStLight::Get.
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

struct alignas(8) RawTfToken {
    uintptr_t rep;
};

struct alignas(8) RawVtValue {
    void *storage;
    uintptr_t info;
};

struct RawGfVec4f {
    float v[4];
};

struct RawGfMatrix4d {
    double m[4][4];
};

// Matches pxrInternal_v0_25_11__pxrReserved__::HdxShadowMatrixComputation vtable layout:
//   vtable[0]    = Compute(GfVec4f const&, CameraUtilConformWindowPolicy)
//   vtable[1]    = Compute(CameraUtilFraming const&, CameraUtilConformWindowPolicy)
//   vtable[2..3] = virtual ~HdxShadowMatrixComputation()
class RadeonShadowMatrixComputation {
public:
    explicit RadeonShadowMatrixComputation(RawGfVec4f light_pos, double extent, double near_far)
        : light_pos_(light_pos), extent_(extent), near_far_(near_far) {}

    virtual std::vector<RawGfMatrix4d> ComputeViewport(const void * /*viewport*/, int /*policy*/) {
        return compute_ortho();
    }

    virtual std::vector<RawGfMatrix4d> ComputeFraming(const void * /*framing*/, int /*policy*/) {
        return compute_ortho();
    }

    virtual ~RadeonShadowMatrixComputation() = default;

private:
    std::vector<RawGfMatrix4d> compute_ortho() const {
        double lx = static_cast<double>(light_pos_.v[0]);
        double ly = static_cast<double>(light_pos_.v[1]);
        double lz = static_cast<double>(light_pos_.v[2]);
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

        const double dist = near_far_ * 0.5;
        const double ex = lx * dist;
        const double ey = ly * dist;
        const double ez = lz * dist;

        double ux = 0.0, uy = 1.0, uz = 0.0;
        if (std::fabs(ly) > 0.95) {
            ux = 0.0;
            uy = 0.0;
            uz = 1.0;
        }

        // right = normalize(cross(up, L))
        double rx = uy * lz - uz * ly;
        double ry = uz * lx - ux * lz;
        double rz = ux * ly - uy * lx;
        double rlen = std::sqrt(rx * rx + ry * ry + rz * rz);
        rx /= rlen;
        ry /= rlen;
        rz /= rlen;

        // true_up = cross(L, right)
        double tx = ly * rz - lz * ry;
        double ty = lz * rx - lx * rz;
        double tz = lx * ry - ly * rx;

        // OpenUSD row-major View matrix (p_cam = p_world * V)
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

        const double inv_e = 1.0 / extent_;
        const double z_near = 0.1;
        const double z_far = near_far_;
        RawGfMatrix4d P{};
        P.m[0][0] = inv_e;
        P.m[1][1] = inv_e;
        P.m[2][2] = -2.0 / (z_far - z_near);
        P.m[3][2] = -(z_far + z_near) / (z_far - z_near);
        P.m[3][3] = 1.0;

        RawGfMatrix4d M{};
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 4; ++c) {
                double s = 0.0;
                for (int k = 0; k < 4; ++k) {
                    s += V.m[r][k] * P.m[k][c];
                }
                M.m[r][c] = s;
            }
        }
        return std::vector<RawGfMatrix4d>{M};
    }

    RawGfVec4f light_pos_;
    double extent_;
    double near_far_;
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
using tf_token_immortal_ctor_fn = void (*)(RawTfToken *, const char *, int);
using glf_bool_fn = bool (*)(const void *);
using glf_get_pos_fn = const RawGfVec4f &(*)(const void *);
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
static tf_token_immortal_ctor_fn g_tf_token_ctor = nullptr;
static glf_bool_fn g_glf_has_shadow = nullptr;
static glf_bool_fn g_glf_is_dome = nullptr;
static glf_bool_fn g_glf_is_cam_light = nullptr;
static glf_get_pos_fn g_glf_get_pos = nullptr;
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

static bool env_truthy(const char *name) {
    const char *v = std::getenv(name);
    if (!v || !*v) return false;
    return std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 ||
           std::strcmp(v, "TRUE") == 0 || std::strcmp(v, "yes") == 0 ||
           std::strcmp(v, "on") == 0;
}

static bool shadows_enabled_by_env() {
    return env_truthy("ISAAC_RADEON_STORM_SHADOWS");
}

static bool stage_lighting_only_by_env() {
    return env_truthy("ISAAC_RADEON_STORM_STAGE_LIGHTING");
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
    if (stage_lighting_only_by_env() && g_scene_light_seen.load(std::memory_order_relaxed) &&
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
    if (!g_real_hdst_light_get) {
        sret->storage = nullptr;
        sret->info = 0;
        return sret;
    }

    g_real_hdst_light_get(sret, self, token);
    g_scene_light_seen.store(true, std::memory_order_relaxed);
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
        if (params_val.info != 0 &&
            (params_val.info & ~7ULL) == reinterpret_cast<uintptr_t>(g_ti_glf_light) &&
            params_val.storage != nullptr) {
            const void *glf_light = params_val.storage;
            if (g_glf_has_shadow(glf_light) && !g_glf_is_dome(glf_light)) {
                make_shadow = true;
                light_pos = g_glf_get_pos(glf_light);
            }
        }
        destroy_vt_value(params_val);

        if (make_shadow) {
            const double extent = env_double("ISAAC_RADEON_STORM_SHADOW_EXTENT", 8.0);
            const double near_far = env_double("ISAAC_RADEON_STORM_SHADOW_DEPTH", 40.0);
            const double bias = env_double("ISAAC_RADEON_STORM_SHADOW_BIAS", -0.001);
            const double blur = env_double("ISAAC_RADEON_STORM_SHADOW_BLUR", 0.002);
            const int resolution = env_int("ISAAC_RADEON_STORM_SHADOW_RES", 2048);

            auto *counted = new CountedShadowParams();
            counted->data.shadowMatrix =
                std::make_shared<RadeonShadowMatrixComputation>(light_pos, extent, near_far);
            counted->data.bias = bias;
            counted->data.blur = blur;
            counted->data.resolution = resolution;
            counted->data.enabled = true;
            counted->count.store(1, std::memory_order_relaxed);

            sret->storage = counted;
            sret->info = reinterpret_cast<uintptr_t>(g_ti_shadow_params);

            if (!g_logged_shadow_params) {
                g_logged_shadow_params = 1;
                std::fprintf(stderr,
                             "[isaac-radeon-storm-shadow-shim] synthesized HdxShadowParams "
                             "(res=%d, extent=%.1f, lightPos=[%.2f,%.2f,%.2f,%.1f])\n",
                             resolution, extent, light_pos.v[0], light_pos.v[1], light_pos.v[2], light_pos.v[3]);
            }
            return sret;
        }
    }

    return sret;
}

} // extern "C"
