// Copyright 2026 isaac-radeon-bridge contributors
// SPDX-License-Identifier: Apache-2.0
//
// OpenUSD Hydra Render Delegate ("Radeon Path Tracer v2") backed by Vulkan
// VK_KHR_ray_query progressive Monte Carlo Path Tracing on AMD Radeon GPUs.
//
// Features:
//  - BLAS geometry caching & zero-BLAS-rebuild incremental TLAS updates on motion
//  - UV 2D textures (Albedo, Tangent-Space Normal Map, Roughness, Metallic) via HioImage
//  - Equirectangular HDRI DomeLight IBL (.hdr/.exr/.png/.jpg) via HioImage
//  - Edge-preserving 3-pass A-Trous spatial denoiser for clean low-SPP interactive frames
//  - Integrates directly with Isaac Sim 6.0.1's `omni.hydra.pxr` engine via
//    PXR_PLUGINPATH_NAME (`--/pxr/rendermode=HdRadeonRendererPlugin`).

#include "radeon_pathtracer_vk.hpp"

#include "pxr/pxr.h"
#include "pxr/base/gf/half.h"
#include "pxr/base/gf/matrix4d.h"
#include "pxr/base/gf/matrix4f.h"
#include "pxr/base/gf/quaternion.h"
#include "pxr/base/gf/quatd.h"
#include "pxr/base/gf/quatf.h"
#include "pxr/base/gf/quath.h"
#include "pxr/base/gf/rotation.h"
#include "pxr/base/gf/vec2d.h"
#include "pxr/base/gf/vec2f.h"
#include "pxr/base/gf/vec3f.h"
#include "pxr/base/gf/vec3h.h"
#include "pxr/base/gf/vec3i.h"
#include "pxr/base/gf/vec4f.h"
#include "pxr/base/tf/registryManager.h"
#include "pxr/base/tf/staticTokens.h"
#include "pxr/base/tf/type.h"
#include "pxr/base/vt/array.h"
#include "pxr/base/vt/value.h"
#include "pxr/imaging/hd/aov.h"
#include "pxr/imaging/hd/basisCurves.h"
#include "pxr/imaging/hd/basisCurvesTopology.h"
#include "pxr/imaging/hd/camera.h"
#include "pxr/imaging/hd/driver.h"
#include "pxr/imaging/hd/extComputation.h"
#include "pxr/imaging/hd/extComputationUtils.h"
#include "pxr/imaging/hd/geomSubset.h"
#include "pxr/imaging/hd/instancer.h"
#include "pxr/imaging/hd/light.h"
#include "pxr/imaging/hd/material.h"
#include "pxr/imaging/hd/mesh.h"
#include "pxr/imaging/hd/meshUtil.h"
#include "pxr/imaging/hd/points.h"
#include "pxr/imaging/hd/renderBuffer.h"
#include "pxr/imaging/hd/renderDelegate.h"
#include "pxr/imaging/hd/renderIndex.h"
#include "pxr/imaging/hd/renderPass.h"
#include "pxr/imaging/hd/renderPassState.h"
#include "pxr/imaging/hd/rendererCreateArgs.h"
#include "pxr/imaging/hd/rendererPlugin.h"
#include "pxr/imaging/hd/rendererPluginRegistry.h"
#include "pxr/imaging/hd/resourceRegistry.h"
#include "pxr/imaging/hd/sceneDelegate.h"
#include "pxr/imaging/hd/tokens.h"
#include "pxr/imaging/hgi/hgi.h"
#include "pxr/imaging/hgi/texture.h"
#include "pxr/imaging/hgi/tokens.h"
#include "pxr/imaging/hio/image.h"
#include "pxr/imaging/hio/types.h"
#include "pxr/usd/ar/asset.h"
#include "pxr/usd/ar/resolvedPath.h"
#include "pxr/usd/ar/resolver.h"
#include "pxr/usd/sdf/assetPath.h"
#include "pxr/usd/sdr/registry.h"
#include "pxr/usd/sdr/shaderNode.h"
#include "pxr/usd/usd/stage.h"
#include "pxr/base/gf/vec2i.h"
#include "pxr/usd/usdShade/material.h"
#include "pxr/usd/usdShade/shader.h"
#include "pxr/usd/usdUtils/stageCache.h"

#include <dlfcn.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

PXR_NAMESPACE_OPEN_SCOPE

namespace {

TF_DEFINE_PRIVATE_TOKENS(
    _settingTokens,
    (qualityPreset)
    (samplesPerFrame)
    (maxSamples)
    (maxBounces)
    (exposure)
    (denoise)
    (stageUpAxis)
    (renderScale)
    (restirGi)
    (denoiserMode)
    (oidnQuality)
    (fxaa)
);

std::string resolveSpirvFile(const char* envVar, const char* filename) {
    if (envVar) {
        if (const char* env = std::getenv(envVar)) {
            if (*env && std::filesystem::exists(env)) {
                return std::string(env);
            }
        }
    }
    Dl_info info{};
    if (dladdr(reinterpret_cast<const void*>(&resolveSpirvFile), &info) && info.dli_fname) {
        std::filesystem::path soPath(info.dli_fname);
        std::filesystem::path beside = soPath.parent_path() / filename;
        if (std::filesystem::exists(beside)) {
            return beside.string();
        }
        std::filesystem::path shadersDir = soPath.parent_path().parent_path() / "shaders" / filename;
        if (std::filesystem::exists(shadersDir)) {
            return shadersDir.string();
        }
    }
    return std::filesystem::exists(filename) ? std::string(filename) : std::string();
}

inline void gfMatrix4dToRowMajor3x4(const GfMatrix4d& m, float out[12]) {
    // OpenUSD GfMatrix4d is row-vector-on-left: p_world = p_local * M
    // Translation is in row 3: (m[3][0], m[3][1], m[3][2]).
    // Vulkan VkTransformMatrixKHR is column-vector-on-right (3x4 row-major):
    // out[row*4 + col] = M^T[row][col] = M[col][row].
    out[0] = float(m[0][0]); out[1] = float(m[1][0]); out[2] = float(m[2][0]); out[3] = float(m[3][0]);
    out[4] = float(m[0][1]); out[5] = float(m[1][1]); out[6] = float(m[2][1]); out[7] = float(m[3][1]);
    out[8] = float(m[0][2]); out[9] = float(m[1][2]); out[10] = float(m[2][2]); out[11] = float(m[3][2]);
}

inline void gfMatrix4dToGlslMat4(const GfMatrix4d& m, float out[16]) {
    const double* src = m.GetArray();
    for (int i = 0; i < 16; ++i) {
        out[i] = static_cast<float>(src[i]);
    }
}

inline float srgbByteToLinear(uint8_t b) {
    const float c = float(b) / 255.0f;
    return (c <= 0.04045f) ? (c / 12.92f) : std::pow((c + 0.055f) / 1.055f, 2.4f);
}

inline uint64_t fnv1aUpdate(uint64_t h, const void* data, size_t bytes) {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < bytes; ++i) {
        h ^= uint64_t(p[i]);
        h *= 1099511628211ull;
    }
    return h;
}

inline uint64_t computeGeometryHash(
    const std::string& primId,
    const std::vector<float>& positions,
    const std::vector<float>& normals,
    const std::vector<float>& uvs,
    const std::vector<uint32_t>& indices,
    bool hasDisplayColors,
    const std::vector<float>* uvs1 = nullptr,
    bool includePrimId = false,
    const std::vector<float>* displayColors = nullptr,
    const std::vector<uint32_t>* triMaterialSlots = nullptr,
    const std::vector<SdfPath>* subsetMaterialIds = nullptr) {
    uint64_t h = 14695981039346656037ull;
    if (includePrimId) {
        h = fnv1aUpdate(h, primId.data(), primId.size());
    }
    const uint64_t counts[8] = {
        positions.size(), normals.size(), uvs.size(), indices.size(),
        hasDisplayColors ? 1ull : 0ull,
        uvs1 ? uvs1->size() : 0ull,
        triMaterialSlots ? triMaterialSlots->size() : 0ull,
        subsetMaterialIds ? subsetMaterialIds->size() : 0ull,
    };
    h = fnv1aUpdate(h, counts, sizeof(counts));
    if (!positions.empty()) h = fnv1aUpdate(h, positions.data(), positions.size() * sizeof(float));
    if (!normals.empty()) h = fnv1aUpdate(h, normals.data(), normals.size() * sizeof(float));
    if (!uvs.empty()) h = fnv1aUpdate(h, uvs.data(), uvs.size() * sizeof(float));
    if (uvs1 && !uvs1->empty()) h = fnv1aUpdate(h, uvs1->data(), uvs1->size() * sizeof(float));
    if (!indices.empty()) h = fnv1aUpdate(h, indices.data(), indices.size() * sizeof(uint32_t));
    if (hasDisplayColors && displayColors && !displayColors->empty()) {
        h = fnv1aUpdate(h, displayColors->data(), displayColors->size() * sizeof(float));
    }
    if (triMaterialSlots && !triMaterialSlots->empty()) {
        h = fnv1aUpdate(h, triMaterialSlots->data(), triMaterialSlots->size() * sizeof(uint32_t));
    }
    if (subsetMaterialIds && !subsetMaterialIds->empty()) {
        for (const SdfPath& sp : *subsetMaterialIds) {
            const std::string s = sp.GetString();
            const uint64_t len = s.size();
            h = fnv1aUpdate(h, &len, sizeof(len));
            if (!s.empty()) h = fnv1aUpdate(h, s.data(), s.size());
        }
    }
    return (h == 0ull) ? 1ull : h;
}

struct Affine2 {
    float a = 1.0f, b = 0.0f;
    float c = 0.0f, d = 1.0f;
    float tx = 0.0f, ty = 0.0f;
};

inline Affine2 makeSrtAffine2(float sx, float sy, float rotDeg, float tx, float ty) {
    constexpr float kDegToRad = 3.14159265358979323846f / 180.0f;
    const float rad = rotDeg * kDegToRad;
    const float cs = std::cos(rad);
    const float sn = std::sin(rad);
    // UsdTransform2d & OmniPBR order: scale -> CCW rotate -> translate
    // u' = (u*sx)*cos - (v*sy)*sin + tx
    // v' = (u*sx)*sin + (v*sy)*cos + ty
    Affine2 m;
    m.a = sx * cs;
    m.b = -sy * sn;
    m.c = sx * sn;
    m.d = sy * cs;
    m.tx = tx;
    m.ty = ty;
    return m;
}

inline Affine2 composeAffine2(const Affine2& outer, const Affine2& inner) {
    Affine2 r;
    r.a = outer.a * inner.a + outer.b * inner.c;
    r.b = outer.a * inner.b + outer.b * inner.d;
    r.c = outer.c * inner.a + outer.d * inner.c;
    r.d = outer.c * inner.b + outer.d * inner.d;
    r.tx = outer.a * inner.tx + outer.b * inner.ty + outer.tx;
    r.ty = outer.c * inner.tx + outer.d * inner.ty + outer.ty;
    return r;
}

inline std::array<float, 12> extractOrthonormalBasis3x3(const GfMatrix4d& m) {
    GfVec3d x = m.TransformDir(GfVec3d(1.0, 0.0, 0.0));
    GfVec3d y = m.TransformDir(GfVec3d(0.0, 1.0, 0.0));
    GfVec3d z = m.TransformDir(GfVec3d(0.0, 0.0, 1.0));
    if (x.GetLengthSq() > 1e-12) x.Normalize();
    else x = GfVec3d(1.0, 0.0, 0.0);
    y = y - x * GfDot(y, x);
    if (y.GetLengthSq() > 1e-12) y.Normalize();
    else {
        GfVec3d tmp = (std::abs(x[0]) < 0.9) ? GfVec3d(1.0, 0.0, 0.0) : GfVec3d(0.0, 1.0, 0.0);
        y = GfCross(x, tmp).GetNormalized();
    }
    GfVec3d zOrtho = GfCross(x, y);
    if (GfDot(zOrtho, z) < 0.0) zOrtho = -zOrtho;
    if (zOrtho.GetLengthSq() > 1e-12) zOrtho.Normalize();
    else zOrtho = GfVec3d(0.0, 0.0, 1.0);
    return {
        float(x[0]), float(x[1]), float(x[2]), 0.0f,
        float(y[0]), float(y[1]), float(y[2]), 0.0f,
        float(zOrtho[0]), float(zOrtho[1]), float(zOrtho[2]), 0.0f,
    };
}

inline std::string toLowerCopy(std::string s) {
    for (char& c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

inline bool isLinearHdrExtension(const std::string& path) {
    const size_t qpos = path.find_first_of("?#");
    const std::string clean = (qpos == std::string::npos) ? path : path.substr(0, qpos);
    const std::string ext = toLowerCopy(std::filesystem::path(clean).extension().string());
    return ext == ".hdr" || ext == ".exr" || ext == ".pic" || ext == ".pfm";
}

inline GfVec3f kelvinToLinearRgb(float kelvin) {
    // Tanner Helland blackbody approximation converted to linear RGB (normalized at D65 ~6500K).
    const float t = std::clamp(kelvin, 1000.0f, 15000.0f) / 100.0f;
    float r, g, b;
    if (t <= 66.0f) {
        r = 1.0f;
        g = std::clamp((99.4708025861f * std::log(std::max(t, 1.0f)) - 161.1195681661f) / 255.0f, 0.0f, 1.0f);
        b = (t <= 19.0f)
            ? 0.0f
            : std::clamp((138.5177312231f * std::log(t - 10.0f) - 305.0447927307f) / 255.0f, 0.0f, 1.0f);
    } else {
        r = std::clamp((329.698727446f * std::pow(t - 60.0f, -0.1332047592f)) / 255.0f, 0.0f, 1.0f);
        g = std::clamp((288.1221695283f * std::pow(t - 60.0f, -0.0755148492f)) / 255.0f, 0.0f, 1.0f);
        b = 1.0f;
    }
    auto toLin = [](float c) {
        return (c <= 0.04045f) ? (c / 12.92f) : std::pow((c + 0.055f) / 1.055f, 2.4f);
    };
    return GfVec3f(toLin(r), toLin(g), toLin(b));
}

inline std::string normalizeAssetUri(const std::string& raw) {
    size_t b = 0;
    size_t e = raw.size();
    while (b < e && std::isspace(static_cast<unsigned char>(raw[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(raw[e - 1]))) --e;
    std::string s = raw.substr(b, e - b);
    if (s.empty()) return s;

    // Preserve USDZ package paths verbatim (foo.usdz[inner/tex.png])
    if (s.find('[') != std::string::npos) return s;

    const size_t schemePos = s.find("://");
    std::string prefix;
    std::string pathPart;
    std::string suffix;
    if (schemePos != std::string::npos) {
        const size_t pathStart = s.find('/', schemePos + 3);
        if (pathStart == std::string::npos) return s;
        const size_t qPos = s.find_first_of("?#", pathStart);
        prefix = s.substr(0, pathStart);
        if (qPos != std::string::npos) {
            pathPart = s.substr(pathStart, qPos - pathStart);
            suffix = s.substr(qPos);
        } else {
            pathPart = s.substr(pathStart);
        }
    } else {
        pathPart = s;
    }

    const bool leadingSlash = !pathPart.empty() && pathPart[0] == '/';
    std::vector<std::string> segs;
    size_t i = 0;
    while (i < pathPart.size()) {
        while (i < pathPart.size() && pathPart[i] == '/') ++i;
        if (i >= pathPart.size()) break;
        size_t j = pathPart.find('/', i);
        if (j == std::string::npos) j = pathPart.size();
        const std::string seg = pathPart.substr(i, j - i);
        if (seg == ".") {
            // skip
        } else if (seg == "..") {
            if (!segs.empty() && segs.back() != "..") {
                segs.pop_back();
            } else if (!leadingSlash) {
                segs.push_back(seg);
            }
        } else {
            segs.push_back(seg);
        }
        i = j;
    }
    std::string norm = prefix;
    if (leadingSlash) norm += '/';
    for (size_t k = 0; k < segs.size(); ++k) {
        if (k > 0) norm += '/';
        norm += segs[k];
    }
    norm += suffix;
    return norm;
}

inline std::string resolveRelativeAssetUri(const std::string& relPath, const std::string& anchorUri) {
    if (relPath.empty()) return {};
    if (relPath.find("://") != std::string::npos || relPath[0] == '/') {
        return normalizeAssetUri(relPath);
    }
    if (!anchorUri.empty()) {
        // First try ArResolver::CreateIdentifier for USDZ/Omniverse/Ar-anchored resolution
        const std::string arId = ArGetResolver().CreateIdentifier(relPath, ArResolvedPath(anchorUri));
        if (!arId.empty() && (arId.find("://") != std::string::npos || arId[0] == '/')) {
            return normalizeAssetUri(arId);
        }
        const size_t slash = anchorUri.find_last_of('/');
        if (slash != std::string::npos) {
            return normalizeAssetUri(anchorUri.substr(0, slash + 1) + relPath);
        }
    }
    return normalizeAssetUri(relPath);
}

struct MdlParsedDefaults {
    bool valid = false;
    bool isGlass = false;
    bool isOmniShader = false;
    int opacityMode = -1; // -1=unset, 0=alpha, 1=average, 2=luminance, 3=maximum
    std::unordered_map<std::string, std::string> textures;
    std::unordered_map<std::string, std::array<float, 3>> colors;
    std::unordered_map<std::string, std::array<float, 2>> vec2s;
    std::unordered_map<std::string, float> floats;
    std::unordered_map<std::string, bool> bools;
};

inline std::string stripMdlComments(const std::string& src) {
    std::string out;
    out.reserve(src.size());
    bool inStr = false;
    for (size_t i = 0; i < src.size(); ++i) {
        const char c = src[i];
        if (inStr) {
            out.push_back(c);
            if (c == '\\' && i + 1 < src.size()) {
                out.push_back(src[++i]);
            } else if (c == '"') {
                inStr = false;
            }
            continue;
        }
        if (c == '"') {
            inStr = true;
            out.push_back(c);
            continue;
        }
        if (c == '/' && i + 1 < src.size() && src[i + 1] == '*') {
            i += 2;
            while (i + 1 < src.size() && !(src[i] == '*' && src[i + 1] == '/')) ++i;
            ++i;
            out.push_back(' ');
            continue;
        }
        if (c == '/' && i + 1 < src.size() && src[i + 1] == '/') {
            i += 2;
            while (i < src.size() && src[i] != '\n') ++i;
            if (i < src.size()) out.push_back('\n');
            continue;
        }
        out.push_back(c);
    }
    return out;
}

inline bool parseMdlFloatList(const std::string& inner, std::vector<float>& outVals) {
    outVals.clear();
    size_t pos = 0;
    while (pos < inner.size()) {
        while (pos < inner.size() && (std::isspace(static_cast<unsigned char>(inner[pos])) || inner[pos] == ',')) ++pos;
        if (pos >= inner.size()) break;
        const char* start = inner.c_str() + pos;
        char* end = nullptr;
        const float v = std::strtof(start, &end);
        if (end == start) return false;
        outVals.push_back(v);
        pos = static_cast<size_t>(end - inner.c_str());
        if (pos < inner.size() && (inner[pos] == 'f' || inner[pos] == 'F')) ++pos;
    }
    return !outVals.empty();
}

inline MdlParsedDefaults parseMdlDefaultsFromText(const std::string& rawSrc, const std::string& mdlUri) {
    MdlParsedDefaults d{};
    if (rawSrc.empty()) return d;
    const std::string src = stripMdlComments(rawSrc);

    auto recordValue = [&](const std::string& key, std::string val) {
        // Strip trailing MDL annotations `[[...]]` attached to parameter defaults
        const size_t annPos = val.find("[[");
        if (annPos != std::string::npos) {
            val.resize(annPos);
        }
        while (!val.empty() && std::isspace(static_cast<unsigned char>(val.back()))) val.pop_back();
        size_t lead = 0;
        while (lead < val.size() && std::isspace(static_cast<unsigned char>(val[lead]))) ++lead;
        if (lead > 0) val.erase(0, lead);
        if (key.empty() || val.empty()) return;

        if (val.rfind("texture_2d(", 0) == 0) {
            const size_t q1 = val.find('"');
            if (q1 != std::string::npos) {
                const size_t q2 = val.find('"', q1 + 1);
                if (q2 != std::string::npos && q2 > q1 + 1) {
                    const std::string relTex = val.substr(q1 + 1, q2 - q1 - 1);
                    const std::string resolved = resolveRelativeAssetUri(relTex, mdlUri);
                    if (!resolved.empty()) {
                        d.textures[key] = resolved;
                    }
                }
            }
        } else if (val.rfind("color(", 0) == 0 && val.back() == ')') {
            std::vector<float> nums;
            if (parseMdlFloatList(val.substr(6, val.size() - 7), nums)) {
                if (nums.size() == 1) {
                    d.colors[key] = {nums[0], nums[0], nums[0]};
                } else if (nums.size() >= 3) {
                    d.colors[key] = {nums[0], nums[1], nums[2]};
                }
            }
        } else if ((val.rfind("float4(", 0) == 0 || val.rfind("float3(", 0) == 0) && val.back() == ')') {
            std::vector<float> nums;
            if (parseMdlFloatList(val.substr(7, val.size() - 8), nums)) {
                if (nums.size() == 1) {
                    d.colors[key] = {nums[0], nums[0], nums[0]};
                    d.vec2s[key] = {nums[0], nums[0]};
                } else if (nums.size() >= 3) {
                    d.colors[key] = {nums[0], nums[1], nums[2]};
                    d.vec2s[key] = {nums[0], nums[1]};
                } else if (nums.size() == 2) {
                    d.vec2s[key] = {nums[0], nums[1]};
                }
            }
        } else if (val.rfind("float2(", 0) == 0 && val.back() == ')') {
            std::vector<float> nums;
            if (parseMdlFloatList(val.substr(7, val.size() - 8), nums)) {
                if (nums.size() == 1) {
                    d.vec2s[key] = {nums[0], nums[0]};
                } else if (nums.size() >= 2) {
                    d.vec2s[key] = {nums[0], nums[1]};
                }
            }
        } else if (val == "true" || val == "false") {
            d.bools[key] = (val == "true");
        } else if (val.rfind("bool(", 0) == 0 && val.back() == ')') {
            std::string inner = val.substr(5, val.size() - 6);
            while (!inner.empty() && std::isspace(static_cast<unsigned char>(inner.front()))) inner.erase(0, 1);
            while (!inner.empty() && std::isspace(static_cast<unsigned char>(inner.back()))) inner.pop_back();
            if (inner == "true" || inner == "1") d.bools[key] = true;
            else if (inner == "false" || inner == "0") d.bools[key] = false;
        } else if ((val.rfind("float(", 0) == 0 || val.rfind("int(", 0) == 0) && val.back() == ')') {
            // Core OmniPBR.mdl declares scalar defaults via constructors e.g. `float(0.5)`, `float(0.0)`
            const size_t lp = val.find('(');
            std::vector<float> nums;
            if (lp != std::string::npos && parseMdlFloatList(val.substr(lp + 1, val.size() - lp - 2), nums) && !nums.empty()) {
                d.floats[key] = nums[0];
            }
        } else if (key == "opacity_mode" || key == "cutout_opacity_mono_source") {
            if (val.find("mono_alpha") != std::string::npos) d.opacityMode = 0;
            else if (val.find("mono_average") != std::string::npos) d.opacityMode = 1;
            else if (val.find("mono_luminance") != std::string::npos) d.opacityMode = 2;
            else if (val.find("mono_maximum") != std::string::npos) d.opacityMode = 3;
        } else {
            char* end = nullptr;
            const float fv = std::strtof(val.c_str(), &end);
            if (end != val.c_str() && (*end == '\0' || *end == 'f' || *end == 'F')) {
                d.floats[key] = fv;
            }
        }
    };

    const size_t expPos = src.find("export material");
    if (expPos == std::string::npos) return d;

    // 1) Parse `export material Name( <type> <key> = <default>, ... )` parameter defaults (UE4 / SimReady / custom MDL)
    const size_t paramLp = src.find('(', expPos);
    if (paramLp == std::string::npos) return d;
    size_t paramRp = paramLp + 1;
    {
        int pDepth = 1;
        bool inStr = false;
        while (paramRp < src.size() && pDepth > 0) {
            const char c = src[paramRp];
            if (inStr) {
                if (c == '\\' && paramRp + 1 < src.size()) ++paramRp;
                else if (c == '"') inStr = false;
            } else if (c == '"') {
                inStr = true;
            } else if (c == '(') {
                ++pDepth;
            } else if (c == ')') {
                --pDepth;
                if (pDepth == 0) break;
            }
            ++paramRp;
        }
    }
    if (paramRp < src.size()) {
        // Split parameter list on depth-0 commas (ignoring commas inside `(...)`, `[[...]]`, and `"..."`)
        size_t segStart = paramLp + 1;
        int parenD = 0;
        int brackD = 0;
        bool inStr = false;
        for (size_t p = paramLp + 1; p <= paramRp; ++p) {
            const bool atEnd = (p == paramRp);
            const char c = atEnd ? ',' : src[p];
            if (!atEnd) {
                if (inStr) {
                    if (c == '\\' && p + 1 < paramRp) { ++p; continue; }
                    if (c == '"') inStr = false;
                    continue;
                }
                if (c == '"') { inStr = true; continue; }
                if (c == '(') { ++parenD; continue; }
                if (c == ')') { --parenD; continue; }
                if (c == '[') { ++brackD; continue; }
                if (c == ']') { --brackD; continue; }
            }
            if ((c == ',' || atEnd) && parenD == 0 && brackD == 0) {
                const std::string item = src.substr(segStart, p - segStart);
                segStart = p + 1;
                // Find top-level '=' in `<type> <key> = <val>`
                size_t eq = std::string::npos;
                int dP = 0, dB = 0;
                bool sIn = false;
                for (size_t j = 0; j < item.size(); ++j) {
                    const char ch = item[j];
                    if (sIn) {
                        if (ch == '\\' && j + 1 < item.size()) ++j;
                        else if (ch == '"') sIn = false;
                    } else if (ch == '"') sIn = true;
                    else if (ch == '(') ++dP;
                    else if (ch == ')') --dP;
                    else if (ch == '[') ++dB;
                    else if (ch == ']') --dB;
                    else if (ch == '=' && dP == 0 && dB == 0) { eq = j; break; }
                }
                if (eq != std::string::npos) {
                    // Extract identifier immediately before '='
                    size_t kEnd = eq;
                    while (kEnd > 0 && std::isspace(static_cast<unsigned char>(item[kEnd - 1]))) --kEnd;
                    size_t kStart = kEnd;
                    while (kStart > 0 && (std::isalnum(static_cast<unsigned char>(item[kStart - 1])) || item[kStart - 1] == '_')) --kStart;
                    if (kEnd > kStart) {
                        recordValue(item.substr(kStart, kEnd - kStart), item.substr(eq + 1));
                    }
                }
            }
        }
    }

    // 2) Skip optional material annotation block `[[ ... ]]` after parameter ')' and locate top-level `= BaseTemplate(...)`
    size_t scan = (paramRp < src.size()) ? (paramRp + 1) : src.size();
    while (scan < src.size()) {
        while (scan < src.size() && std::isspace(static_cast<unsigned char>(src[scan]))) ++scan;
        if (scan + 1 < src.size() && src[scan] == '[' && src[scan + 1] == '[') {
            int bDepth = 1;
            bool inStr = false;
            scan += 2;
            while (scan + 1 < src.size() && bDepth > 0) {
                const char c = src[scan];
                if (inStr) {
                    if (c == '\\' && scan + 1 < src.size()) ++scan;
                    else if (c == '"') inStr = false;
                } else if (c == '"') {
                    inStr = true;
                } else if (c == '[' && src[scan + 1] == '[') {
                    ++bDepth;
                    ++scan;
                } else if (c == ']' && src[scan + 1] == ']') {
                    --bDepth;
                    ++scan;
                }
                ++scan;
            }
            continue;
        }
        break;
    }

    size_t bodyStart = std::string::npos;
    if (scan < src.size() && src[scan] == '=') {
        size_t afterEq = scan + 1;
        while (afterEq < src.size() && std::isspace(static_cast<unsigned char>(src[afterEq]))) ++afterEq;
        // Do not confuse `= let { ... } in ::OmniUe4Base(...)` with a preset call `= OmniPBR(...)`
        if (src.compare(afterEq, 3, "let") != 0) {
            const size_t lp = src.find('(', afterEq);
            if (lp != std::string::npos) {
                const std::string callee = src.substr(afterEq, lp - afterEq);
                if (callee.find("OmniGlass") != std::string::npos || callee.find("Glass") != std::string::npos) {
                    d.isGlass = true;
                    d.isOmniShader = true;
                }
                if (callee.find("OmniPBR") != std::string::npos || callee.find("OmniSurface") != std::string::npos) {
                    d.isOmniShader = true;
                }
                bodyStart = lp + 1;
            }
        }
    }

    // Walk top-level `key: value` arguments inside `= BaseTemplate(...)`
    if (bodyStart != std::string::npos) {
        int depth = 1;
        size_t i = bodyStart;
        while (i < src.size() && depth > 0) {
            while (i < src.size() && (std::isspace(static_cast<unsigned char>(src[i])) || src[i] == ',')) ++i;
            if (i >= src.size()) break;
            if (src[i] == ')') {
                --depth;
                ++i;
                break;
            }
            const size_t kStart = i;
            while (i < src.size() && (std::isalnum(static_cast<unsigned char>(src[i])) || src[i] == '_')) ++i;
            const std::string key = src.substr(kStart, i - kStart);
            while (i < src.size() && std::isspace(static_cast<unsigned char>(src[i]))) ++i;
            if (key.empty() || i >= src.size() || src[i] != ':') {
                bool inStr = false;
                while (i < src.size() && depth > 0) {
                    const char c = src[i++];
                    if (inStr) {
                        if (c == '\\' && i < src.size()) ++i;
                        else if (c == '"') inStr = false;
                    } else if (c == '"') {
                        inStr = true;
                    } else if (c == '(') {
                        ++depth;
                    } else if (c == ')') {
                        --depth;
                        if (depth == 0) break;
                    } else if (c == ',' && depth == 1) {
                        break;
                    }
                }
                continue;
            }
            ++i; // consume ':'
            while (i < src.size() && std::isspace(static_cast<unsigned char>(src[i]))) ++i;

            const size_t vStart = i;
            bool inStr = false;
            while (i < src.size() && depth > 0) {
                const char c = src[i];
                if (inStr) {
                    ++i;
                    if (c == '\\' && i < src.size()) ++i;
                    else if (c == '"') inStr = false;
                } else if (c == '"') {
                    inStr = true;
                    ++i;
                } else if (c == '(') {
                    ++depth;
                    ++i;
                } else if (c == ')') {
                    if (depth == 1) {
                        --depth;
                        break;
                    }
                    --depth;
                    ++i;
                } else if (c == ',' && depth == 1) {
                    break;
                } else {
                    ++i;
                }
            }
            size_t vEnd = i;
            while (vEnd > vStart && std::isspace(static_cast<unsigned char>(src[vEnd - 1]))) --vEnd;
            const std::string val = src.substr(vStart, vEnd - vStart);
            if (i < src.size() && src[i] == ',') ++i;
            recordValue(key, val);
        }
    }

    // 3) Fallback: extract inline `texture_2d("...", ::tex::gamma_...)` literals inside `let { ... }`
    // (UE4 materials like M_TrafficCone.mdl, M_WetFloorSign.mdl, M_AisleSign.mdl bake textures in the body)
    if (bodyStart == std::string::npos && scan < src.size()) {
        size_t pos = scan;
        auto hasAnyKey = [](const std::unordered_map<std::string, std::string>& m,
                            std::initializer_list<const char*> keys) {
            for (const char* k : keys) {
                if (m.find(k) != m.end()) return true;
            }
            return false;
        };
        while ((pos = src.find("texture_2d(", pos)) != std::string::npos) {
            const size_t rp = src.find(')', pos);
            if (rp == std::string::npos) break;
            const std::string call = src.substr(pos, rp - pos + 1);
            const size_t q1 = call.find('"');
            const size_t q2 = (q1 != std::string::npos) ? call.find('"', q1 + 1) : std::string::npos;
            if (q1 != std::string::npos && q2 != std::string::npos && q2 > q1 + 1) {
                const std::string relTex = call.substr(q1 + 1, q2 - q1 - 1);
                const std::string resolved = resolveRelativeAssetUri(relTex, mdlUri);
                if (!resolved.empty()) {
                    const std::string low = toLowerCopy(relTex);
                    const bool isSrgbLit = (call.find("gamma_srgb") != std::string::npos);
                    const bool isOrm = (low.find("_orm") != std::string::npos || low.find("merge") != std::string::npos);
                    const bool isNorm = (low.find("_n.") != std::string::npos || low.find("normal") != std::string::npos);
                    const bool isDiff = (low.find("_d.") != std::string::npos || low.find("albedo") != std::string::npos ||
                                         low.find("basecolor") != std::string::npos || low.find("diffuse") != std::string::npos ||
                                         isSrgbLit);
                    if (isOrm && !hasAnyKey(d.textures, {"ORM_texture", "orm_texture", "MergeMapInput", "AO_R_Rough_G_Metallic_B_"})) {
                        d.textures["ORM_texture"] = resolved;
                        d.bools["enable_ORM_texture"] = true;
                    } else if (isNorm && !hasAnyKey(d.textures, {"normalmap_texture", "MainNormalInput", "Normal", "normal_texture"})) {
                        d.textures["normalmap_texture"] = resolved;
                    } else if (isDiff && !hasAnyKey(d.textures, {"diffuse_texture", "AlbedoTexture", "BaseColor", "BaseColor_Texture", "Text", "TextureSelection"})) {
                        d.textures["diffuse_texture"] = resolved;
                    }
                }
            }
            pos = rp + 1;
        }
    }
    d.valid = !d.textures.empty() || !d.colors.empty() || !d.vec2s.empty() || !d.floats.empty() ||
              !d.bools.empty() || d.isGlass || d.opacityMode >= 0;
    return d;
}

inline std::string extractAssetPathString(const VtValue& v) {
    if (v.IsHolding<SdfAssetPath>()) {
        const auto& ap = v.UncheckedGet<SdfAssetPath>();
        if (!ap.GetResolvedPath().empty()) return normalizeAssetUri(ap.GetResolvedPath());
        return normalizeAssetUri(ap.GetAssetPath());
    }
    if (v.IsHolding<std::string>()) {
        return normalizeAssetUri(v.UncheckedGet<std::string>());
    }
    return {};
}

bool loadTextureHio(
    const std::string& rawPath,
    bool isSrgb,
    bool flipVertical,
    radeon_pt::TextureInput& outTex) {
    if (rawPath.empty()) {
        return false;
    }
    std::string path = normalizeAssetUri(rawPath);
    // Allow local paths, USDZ package paths, and remote https:///omniverse:// URIs via ArResolver.
    HioImageSharedPtr img = HioImage::OpenForReading(
        path,
        /*subimage=*/0,
        /*mip=*/0,
        HioImage::SourceColorSpace::Raw,
        /*suppressErrors=*/true);
    if (!img) {
        const ArResolvedPath arResolved = ArGetResolver().Resolve(path);
        const std::string rp = arResolved.GetPathString();
        if (!rp.empty() && rp != path) {
            path = rp;
            img = HioImage::OpenForReading(
                path,
                /*subimage=*/0,
                /*mip=*/0,
                HioImage::SourceColorSpace::Raw,
                /*suppressErrors=*/true);
        }
    }
    if (!img) {
        return false;
    }

    const int w = img->GetWidth();
    const int h = img->GetHeight();
    if (w <= 0 || h <= 0) {
        return false;
    }

    const size_t pixelCount = size_t(w) * size_t(h);
    std::vector<float> rgba(pixelCount * 4, 1.0f);

    // Try direct RGBA32F read first
    HioImage::StorageSpec spec{};
    spec.width = w;
    spec.height = h;
    spec.depth = 1;
    spec.format = HioFormatFloat32Vec4;
    spec.flipped = flipVertical;
    spec.data = rgba.data();

    bool ok = img->Read(spec);
    if (!ok) {
        // Fallback: read in native HioFormat and unpack cleanly to RGBA32F
        const HioFormat nativeFmt = img->GetFormat();
        const int bpp = img->GetBytesPerPixel();
        if (nativeFmt == HioFormatInvalid || bpp <= 0) {
            return false;
        }
        std::vector<uint8_t> raw(pixelCount * size_t(bpp), 0);
        spec.format = nativeFmt;
        spec.data = raw.data();
        if (!img->Read(spec)) {
            return false;
        }

        auto fillFromUnorm8 = [&](int comps) {
            for (size_t i = 0; i < pixelCount; ++i) {
                const uint8_t* p = raw.data() + i * size_t(comps);
                const float r = float(p[0]) / 255.0f;
                const float g = (comps >= 2) ? (float(p[1]) / 255.0f) : r;
                const float b = (comps >= 3) ? (float(p[2]) / 255.0f) : r;
                const float a = (comps >= 4) ? (float(p[3]) / 255.0f) : 1.0f;
                rgba[i * 4 + 0] = r;
                rgba[i * 4 + 1] = g;
                rgba[i * 4 + 2] = b;
                rgba[i * 4 + 3] = a;
            }
            return true;
        };
        auto fillFromFloat32 = [&](int comps) {
            const auto* fp = reinterpret_cast<const float*>(raw.data());
            for (size_t i = 0; i < pixelCount; ++i) {
                const float* p = fp + i * size_t(comps);
                const float r = p[0];
                const float g = (comps >= 2) ? p[1] : r;
                const float b = (comps >= 3) ? p[2] : r;
                const float a = (comps >= 4) ? p[3] : 1.0f;
                rgba[i * 4 + 0] = r;
                rgba[i * 4 + 1] = g;
                rgba[i * 4 + 2] = b;
                rgba[i * 4 + 3] = a;
            }
            return true;
        };
        auto fillFromFloat16 = [&](int comps) {
            const auto* hp = reinterpret_cast<const GfHalf*>(raw.data());
            for (size_t i = 0; i < pixelCount; ++i) {
                const GfHalf* p = hp + i * size_t(comps);
                const float r = float(p[0]);
                const float g = (comps >= 2) ? float(p[1]) : r;
                const float b = (comps >= 3) ? float(p[2]) : r;
                const float a = (comps >= 4) ? float(p[3]) : 1.0f;
                rgba[i * 4 + 0] = r;
                rgba[i * 4 + 1] = g;
                rgba[i * 4 + 2] = b;
                rgba[i * 4 + 3] = a;
            }
            return true;
        };

        switch (nativeFmt) {
            case HioFormatUNorm8:
            case HioFormatUNorm8srgb: ok = fillFromUnorm8(1); break;
            case HioFormatUNorm8Vec2:
            case HioFormatUNorm8Vec2srgb: ok = fillFromUnorm8(2); break;
            case HioFormatUNorm8Vec3:
            case HioFormatUNorm8Vec3srgb: ok = fillFromUnorm8(3); break;
            case HioFormatUNorm8Vec4:
            case HioFormatUNorm8Vec4srgb: ok = fillFromUnorm8(4); break;
            case HioFormatFloat32: ok = fillFromFloat32(1); break;
            case HioFormatFloat32Vec2: ok = fillFromFloat32(2); break;
            case HioFormatFloat32Vec3: ok = fillFromFloat32(3); break;
            case HioFormatFloat32Vec4: ok = fillFromFloat32(4); break;
            case HioFormatFloat16: ok = fillFromFloat16(1); break;
            case HioFormatFloat16Vec2: ok = fillFromFloat16(2); break;
            case HioFormatFloat16Vec3: ok = fillFromFloat16(3); break;
            case HioFormatFloat16Vec4: ok = fillFromFloat16(4); break;
            default: ok = false; break;
        }
    }

    if (!ok) {
        return false;
    }

    // Box-downsample very large textures (> 2048px) to keep SSBO footprint brisk
    uint32_t curW = static_cast<uint32_t>(w);
    uint32_t curH = static_cast<uint32_t>(h);
    while (curW > 2048u || curH > 2048u) {
        const uint32_t nextW = std::max(curW / 2u, 1u);
        const uint32_t nextH = std::max(curH / 2u, 1u);
        std::vector<float> down(size_t(nextW) * size_t(nextH) * 4, 0.0f);
        for (uint32_t y = 0; y < nextH; ++y) {
            const uint32_t y0 = std::min(y * 2u, curH - 1u);
            const uint32_t y1 = std::min(y * 2u + 1u, curH - 1u);
            for (uint32_t x = 0; x < nextW; ++x) {
                const uint32_t x0 = std::min(x * 2u, curW - 1u);
                const uint32_t x1 = std::min(x * 2u + 1u, curW - 1u);
                const size_t i00 = (size_t(y0) * curW + x0) * 4;
                const size_t i10 = (size_t(y0) * curW + x1) * 4;
                const size_t i01 = (size_t(y1) * curW + x0) * 4;
                const size_t i11 = (size_t(y1) * curW + x1) * 4;
                const size_t dst = (size_t(y) * nextW + x) * 4;
                for (int c = 0; c < 4; ++c) {
                    down[dst + c] = 0.25f * (rgba[i00 + c] + rgba[i10 + c] + rgba[i01 + c] + rgba[i11 + c]);
                }
            }
        }
        rgba = std::move(down);
        curW = nextW;
        curH = nextH;
    }

    outTex.width = curW;
    outTex.height = curH;
    outTex.isSrgb = isSrgb;
    outTex.rgba32f = std::move(rgba);
    return true;
}

struct MeshRecord {
    uint64_t geometryKey = 0;
    uint64_t deformVersion = 0;
    uint64_t uploadedDeformVersion = 0;
    std::vector<float> positions;
    std::vector<float> normals;
    std::vector<float> uvs;
    std::vector<float> uvs1;
    std::vector<float> displayColors; // 3 floats per resolved vertex (optional)
    std::shared_ptr<const std::vector<float>> cachedDisplayColors;
    std::vector<uint32_t> indices;
    std::vector<uint32_t> triMaterialSlots; // per-tri index into subsetMaterialIds, or UINT32_MAX
    std::vector<SdfPath> subsetMaterialIds;
    std::shared_ptr<const std::vector<uint32_t>> cachedTriMats;
    uint32_t cachedTriMatsBaseId = UINT32_MAX;
    size_t cachedTriMatsMatCount = 0;
    std::vector<GfMatrix4d> transforms;
    SdfPath materialId;
    GfVec3f displayColor{0.72f, 0.72f, 0.72f};
    bool hasDisplayColor = false;
    bool deformable = false;
    bool visible = true;
    int32_t primId = 0;
};

struct LightRecord {
    TfToken typeId;
    GfMatrix4d transform{1.0};
    GfMatrix4d domeOffset{1.0};
    bool hasDomeOffset = false;
    GfVec3f color{1.0f, 1.0f, 1.0f};
    float intensity = 1.0f;
    float exposure = 0.0f;
    float angleDeg = 0.53f;
    float radius = 0.25f;
    float width = 1.0f;
    float height = 1.0f;
    float length = 1.0f;
    float coneHalfAngleRad = 0.0f; // 0 = no cone shaping
    float coneSoftness = 0.0f;     // [0..1]
    float coneFocus = 0.0f;        // UsdLuxShapingAPI shaping:focus exponent
    bool normalize = false;        // UsdLux inputs:normalize (constant flux regardless of area)
    int32_t hdriTexId = -1;
    bool visible = true;
};

// ── Minimal OpenGL GL_EXT_memory_object_fd Loader (Zero GL header dependency) ─
struct GlExternalInterop {
    using GLenum = unsigned int;
    using GLuint = unsigned int;
    using GLint = int;
    using GLsizei = int;
    using GLsizeiptr = std::ptrdiff_t;
    using GLuint64 = uint64_t;
    using GLubyte = unsigned char;

    static constexpr GLenum kGL_NO_ERROR = 0;
    static constexpr GLenum kGL_TRUE = 1;
    static constexpr GLenum kGL_VERSION = 0x1F02;
    static constexpr GLenum kGL_TEXTURE_2D = 0x0DE1;
    static constexpr GLenum kGL_TEXTURE_BINDING_2D = 0x8069;
    static constexpr GLenum kGL_TEXTURE_INTERNAL_FORMAT = 0x1003;
    static constexpr GLenum kGL_PIXEL_UNPACK_BUFFER = 0x88EC;
    static constexpr GLenum kGL_PIXEL_UNPACK_BUFFER_BINDING = 0x88EF;
    static constexpr GLenum kGL_PIXEL_PACK_BUFFER = 0x88EB;
    static constexpr GLenum kGL_PIXEL_PACK_BUFFER_BINDING = 0x88ED;
    static constexpr GLenum kGL_UNPACK_ROW_LENGTH = 0x0CF2;
    static constexpr GLenum kGL_UNPACK_ALIGNMENT = 0x0CF5;
    static constexpr GLenum kGL_PACK_ROW_LENGTH = 0x0D02;
    static constexpr GLenum kGL_PACK_ALIGNMENT = 0x0D05;
    static constexpr GLenum kGL_RGBA = 0x1908;
    static constexpr GLenum kGL_RED = 0x1903;
    static constexpr GLenum kGL_DEPTH_COMPONENT = 0x1902;
    static constexpr GLenum kGL_DEPTH_COMPONENT16 = 0x81A5;
    static constexpr GLenum kGL_DEPTH_COMPONENT24 = 0x81A6;
    static constexpr GLenum kGL_DEPTH_COMPONENT32 = 0x81A7;
    static constexpr GLenum kGL_DEPTH_COMPONENT32F = 0x8CAC;
    static constexpr GLenum kGL_HALF_FLOAT = 0x140B;
    static constexpr GLenum kGL_FLOAT = 0x1406;
    static constexpr GLenum kGL_DEDICATED_MEMORY_OBJECT_EXT = 0x9581;
    static constexpr GLenum kGL_HANDLE_TYPE_OPAQUE_FD_EXT = 0x9586;

    using PFN_glGetString = const GLubyte* (*)(GLenum);
    using PFN_glGetError = GLenum (*)();
    using PFN_glGetIntegerv = void (*)(GLenum, GLint*);
    using PFN_glPixelStorei = void (*)(GLenum, GLint);
    using PFN_glGenBuffers = void (*)(GLsizei, GLuint*);
    using PFN_glDeleteBuffers = void (*)(GLsizei, const GLuint*);
    using PFN_glBindBuffer = void (*)(GLenum, GLuint);
    using PFN_glBindTexture = void (*)(GLenum, GLuint);
    using PFN_glTexSubImage2D = void (*)(GLenum, GLint, GLint, GLint, GLsizei, GLsizei, GLenum, GLenum, const void*);
    using PFN_glGetTexImage = void (*)(GLenum, GLint, GLenum, GLenum, void*);
    using PFN_glGetTexLevelParameteriv = void (*)(GLenum, GLint, GLenum, GLint*);
    using PFN_glCreateMemoryObjectsEXT = void (*)(GLsizei, GLuint*);
    using PFN_glDeleteMemoryObjectsEXT = void (*)(GLsizei, const GLuint*);
    using PFN_glMemoryObjectParameterivEXT = void (*)(GLuint, GLenum, const GLint*);
    using PFN_glImportMemoryFdEXT = void (*)(GLuint, GLuint64, GLenum, GLint);
    using PFN_glBufferStorageMemEXT = void (*)(GLenum, GLsizeiptr, GLuint, GLuint64);

    PFN_glGetString glGetString = nullptr;
    PFN_glGetError glGetError = nullptr;
    PFN_glGetIntegerv glGetIntegerv = nullptr;
    PFN_glPixelStorei glPixelStorei = nullptr;
    PFN_glGenBuffers glGenBuffers = nullptr;
    PFN_glDeleteBuffers glDeleteBuffers = nullptr;
    PFN_glBindBuffer glBindBuffer = nullptr;
    PFN_glBindTexture glBindTexture = nullptr;
    PFN_glTexSubImage2D glTexSubImage2D = nullptr;
    PFN_glGetTexImage glGetTexImage = nullptr;
    PFN_glGetTexLevelParameteriv glGetTexLevelParameteriv = nullptr;
    PFN_glCreateMemoryObjectsEXT glCreateMemoryObjectsEXT = nullptr;
    PFN_glDeleteMemoryObjectsEXT glDeleteMemoryObjectsEXT = nullptr;
    PFN_glMemoryObjectParameterivEXT glMemoryObjectParameterivEXT = nullptr;
    PFN_glImportMemoryFdEXT glImportMemoryFdEXT = nullptr;
    PFN_glBufferStorageMemEXT glBufferStorageMemEXT = nullptr;

    bool attempted = false;
    bool available = false;
    std::mutex initMutex;

    static GlExternalInterop& instance() {
        static GlExternalInterop g;
        return g;
    }

    bool ensureLoaded() {
        std::lock_guard<std::mutex> lk(initMutex);
        if (attempted) return available;
        attempted = true;

        using PFN_glXGetProcAddress = void* (*)(const unsigned char*);
        using PFN_eglGetProcAddress = void* (*)(const char*);

        std::array<void*, 6> handles{};
        size_t handleCount = 0;
        const char* const libNames[] = {
            "libGL.so.1",
            "libGLX.so.0",
            "libEGL.so.1",
            "libOpenGL.so.0",
            "libGLdispatch.so.0",
        };
        for (const char* lib : libNames) {
            void* h = dlopen(lib, RTLD_LAZY | RTLD_NOLOAD);
            if (!h) h = dlopen(lib, RTLD_LAZY | RTLD_LOCAL);
            if (h && handleCount < handles.size()) {
                handles[handleCount++] = h;
            }
        }

        auto findSym = [&](const char* sym) -> void* {
            if (void* p = dlsym(RTLD_DEFAULT, sym)) return p;
            for (size_t i = 0; i < handleCount; ++i) {
                if (void* p = dlsym(handles[i], sym)) return p;
            }
            return nullptr;
        };

        auto glxGetProc = reinterpret_cast<PFN_glXGetProcAddress>(findSym("glXGetProcAddressARB"));
        if (!glxGetProc) {
            glxGetProc = reinterpret_cast<PFN_glXGetProcAddress>(findSym("glXGetProcAddress"));
        }
        auto eglGetProc = reinterpret_cast<PFN_eglGetProcAddress>(findSym("eglGetProcAddress"));

        auto loadFn = [&](const char* name) -> void* {
            void* p = nullptr;
            if (glxGetProc) p = glxGetProc(reinterpret_cast<const unsigned char*>(name));
            if (!p && eglGetProc) p = eglGetProc(name);
            if (!p) p = findSym(name);
            return p;
        };

        glGetString = reinterpret_cast<PFN_glGetString>(loadFn("glGetString"));
        glGetError = reinterpret_cast<PFN_glGetError>(loadFn("glGetError"));
        glGetIntegerv = reinterpret_cast<PFN_glGetIntegerv>(loadFn("glGetIntegerv"));
        glPixelStorei = reinterpret_cast<PFN_glPixelStorei>(loadFn("glPixelStorei"));
        glGenBuffers = reinterpret_cast<PFN_glGenBuffers>(loadFn("glGenBuffers"));
        glDeleteBuffers = reinterpret_cast<PFN_glDeleteBuffers>(loadFn("glDeleteBuffers"));
        glBindBuffer = reinterpret_cast<PFN_glBindBuffer>(loadFn("glBindBuffer"));
        glBindTexture = reinterpret_cast<PFN_glBindTexture>(loadFn("glBindTexture"));
        glTexSubImage2D = reinterpret_cast<PFN_glTexSubImage2D>(loadFn("glTexSubImage2D"));
        glGetTexImage = reinterpret_cast<PFN_glGetTexImage>(loadFn("glGetTexImage"));
        glGetTexLevelParameteriv = reinterpret_cast<PFN_glGetTexLevelParameteriv>(loadFn("glGetTexLevelParameteriv"));
        glCreateMemoryObjectsEXT = reinterpret_cast<PFN_glCreateMemoryObjectsEXT>(loadFn("glCreateMemoryObjectsEXT"));
        glDeleteMemoryObjectsEXT = reinterpret_cast<PFN_glDeleteMemoryObjectsEXT>(loadFn("glDeleteMemoryObjectsEXT"));
        glMemoryObjectParameterivEXT = reinterpret_cast<PFN_glMemoryObjectParameterivEXT>(loadFn("glMemoryObjectParameterivEXT"));
        glImportMemoryFdEXT = reinterpret_cast<PFN_glImportMemoryFdEXT>(loadFn("glImportMemoryFdEXT"));
        glBufferStorageMemEXT = reinterpret_cast<PFN_glBufferStorageMemEXT>(loadFn("glBufferStorageMemEXT"));

        available = glGetString && glGetError && glGetIntegerv && glPixelStorei &&
                    glGenBuffers && glDeleteBuffers && glBindBuffer &&
                    glBindTexture && glTexSubImage2D && glGetTexImage && glGetTexLevelParameteriv &&
                    glCreateMemoryObjectsEXT && glDeleteMemoryObjectsEXT &&
                    glImportMemoryFdEXT && glBufferStorageMemEXT;
        return available;
    }

    bool hasCurrentContext() const {
        return available && glGetString && (glGetString(kGL_VERSION) != nullptr);
    }

    static bool isDepthInternalFormat(GLint fmt) {
        return fmt == static_cast<GLint>(kGL_DEPTH_COMPONENT) ||
               fmt == static_cast<GLint>(kGL_DEPTH_COMPONENT16) ||
               fmt == static_cast<GLint>(kGL_DEPTH_COMPONENT24) ||
               fmt == static_cast<GLint>(kGL_DEPTH_COMPONENT32) ||
               fmt == static_cast<GLint>(kGL_DEPTH_COMPONENT32F);
    }
};

class HdRadeonRenderParam;
static std::mutex gActiveParamMutex;
static HdRadeonRenderParam* gActiveRenderParam = nullptr;

// ── Shared Scene Param & Lazy Vulkan Engine ──────────────────────────────────
class HdRadeonRenderParam final : public HdRenderParam {
public:
    HdRadeonRenderParam() {
        std::lock_guard<std::mutex> lk(gActiveParamMutex);
        gActiveRenderParam = this;
    }
    ~HdRadeonRenderParam() override {
        std::lock_guard<std::mutex> lk(gActiveParamMutex);
        if (gActiveRenderParam == this) gActiveRenderParam = nullptr;
    }

    std::mutex mutex;
    std::map<SdfPath, MeshRecord> meshes;
    std::map<SdfPath, radeon_pt::GpuMaterialData> materials;
    std::map<SdfPath, LightRecord> lights;

    std::vector<radeon_pt::TextureInput> textures;
    std::map<std::string, int32_t> textureCache;
    std::condition_variable texCv;
    std::unordered_set<std::string> inFlightTextures;
    std::unordered_map<std::string, MdlParsedDefaults> mdlCache;
    std::unordered_set<std::string> inFlightMdl;
    std::atomic<uint32_t> mdlFilesParsed{0};
    std::atomic<uint32_t> mdlMaterialsSynced{0};
    bool texturesDirty = false;
    std::vector<int32_t> udimTable;
    bool udimDirty = false;
    int32_t uploadedHdriTexId = -1;

    std::atomic<uint64_t> sceneVersion{1};
    uint64_t uploadedVersion = 0;

    std::unique_ptr<radeon_pt::PathTracerEngine> engine;
    std::string initError;
    bool initAttempted = false;

    // Optional HgiGL driver from Hydra RenderIndex for Vulkan <-> OpenGL zero-copy GetResource()
    Hgi* hgi = nullptr;
    std::atomic<bool> zeroCopyEnabled{true};
    std::atomic<bool> zeroCopyLogged{false};

    std::atomic<int> samplesPerFrame{4};
    std::atomic<int> maxSamples{128};
    std::atomic<int> maxBounces{6};
    std::atomic<float> exposure{1.0f};
    bool hasRestirGiOverride = false;
    bool restirGiOverride = true;
    std::string denoiserModeOverride;
    std::string oidnQualityOverride;
    bool hasFxaaOverride = false;
    bool fxaaOverride = true;
    std::atomic<float> renderScale{1.0f};
    std::atomic<bool> denoiseEnabled{true};
    std::atomic<bool> logStats{false};
    std::atomic<int> stageUpAxis{2}; // 0=Y-up, 1=Z-up, 2=auto
    std::string qualityPreset{"balanced"};
    bool activeDomeHasZOffset = false;

    bool applyQualityPreset(const std::string& rawPreset) {
        const std::string p = toLowerCopy(rawPreset);
        if (p == "realtime" || p == "60fps" || p == "upscale") {
            samplesPerFrame.store(2);
            maxSamples.store(32);
            maxBounces.store(4);
            renderScale.store(0.67f);
            if (engine) engine->setRenderScale(0.67f);
            qualityPreset = "realtime";
            return true;
        }
        if (p == "fast" || p == "interactive" || p == "low") {
            samplesPerFrame.store(2);
            maxSamples.store(64);
            maxBounces.store(6);
            renderScale.store(1.0f);
            if (engine) engine->setRenderScale(1.0f);
            qualityPreset = "fast";
            return true;
        }
        if (p == "balanced" || p == "default" || p == "medium") {
            samplesPerFrame.store(4);
            maxSamples.store(128);
            maxBounces.store(6);
            renderScale.store(1.0f);
            if (engine) engine->setRenderScale(1.0f);
            qualityPreset = "balanced";
            return true;
        }
        if (p == "high" || p == "quality" || p == "production") {
            samplesPerFrame.store(8);
            maxSamples.store(256);
            maxBounces.store(8);
            renderScale.store(1.0f);
            if (engine) engine->setRenderScale(1.0f);
            qualityPreset = (p == "production") ? "production" : "high";
            return true;
        }
        if (p == "ultra" || p == "reference" || p == "cinematic") {
            samplesPerFrame.store(16);
            maxSamples.store(512);
            maxBounces.store(8);
            renderScale.store(1.0f);
            if (engine) engine->setRenderScale(1.0f);
            qualityPreset = (p == "cinematic") ? "cinematic" : "ultra";
            return true;
        }
        return false;
    }

    MdlParsedDefaults getMdlDefaults(const std::string& rawMdlUri) {
        if (rawMdlUri.empty()) return {};
        const std::string mdlUri = normalizeAssetUri(rawMdlUri);
        {
            std::unique_lock<std::mutex> lk(mutex);
            while (inFlightMdl.count(mdlUri) != 0u) {
                texCv.wait(lk);
            }
            auto it = mdlCache.find(mdlUri);
            if (it != mdlCache.end()) {
                return it->second;
            }
            inFlightMdl.insert(mdlUri);
        }

        MdlParsedDefaults parsed{};
        try {
            ArResolvedPath resolved = ArGetResolver().Resolve(mdlUri);
            if (resolved.empty()) {
                resolved = ArResolvedPath(mdlUri);
            }
            std::shared_ptr<ArAsset> asset = ArGetResolver().OpenAsset(resolved);
            if (asset) {
                const size_t sz = asset->GetSize();
                if (sz > 0 && sz <= (4u * 1024u * 1024u)) {
                    std::shared_ptr<const char> buf = asset->GetBuffer();
                    if (buf) {
                        std::string text(buf.get(), sz);
                        parsed = parseMdlDefaultsFromText(text, resolved.GetPathString().empty() ? mdlUri : resolved.GetPathString());
                        if (parsed.valid) {
                            mdlFilesParsed.fetch_add(1u, std::memory_order_relaxed);
                        }
                    }
                }
            }
        } catch (...) {
            parsed = MdlParsedDefaults{};
        }

        {
            std::lock_guard<std::mutex> lk(mutex);
            mdlCache[mdlUri] = parsed;
            inFlightMdl.erase(mdlUri);
        }
        texCv.notify_all();
        return parsed;
    }

    int32_t registerTexture(const std::string& rawInputPath, bool isSrgb, bool flipVertical) {
        const std::string rawPath = normalizeAssetUri(rawInputPath);
        if (rawPath.empty()) return -1;
        const std::string key = rawPath + "|" + (isSrgb ? "1" : "0") + "|" + (flipVertical ? "1" : "0");
        {
            std::unique_lock<std::mutex> lk(mutex);
            while (inFlightTextures.count(key) != 0u) {
                texCv.wait(lk);
            }
            auto it = textureCache.find(key);
            if (it != textureCache.end()) {
                return it->second;
            }
            inFlightTextures.insert(key);
        }

        auto finishKey = [&](int32_t resultId, bool markDirty) -> int32_t {
            {
                std::lock_guard<std::mutex> lk(mutex);
                textureCache[key] = resultId;
                inFlightTextures.erase(key);
                if (markDirty) texturesDirty = true;
            }
            texCv.notify_all();
            return resultId;
        };

        // Detect <UDIM> / <udim> multi-tile texture templates (e.g. diffuse.<UDIM>.png -> 1001..1099)
        size_t udimPos = rawPath.find("<UDIM>");
        if (udimPos == std::string::npos) udimPos = rawPath.find("<udim>");
        if (udimPos != std::string::npos) {
            const std::string prefix = rawPath.substr(0, udimPos);
            const std::string suffix = rawPath.substr(udimPos + 6);
            const bool isRemote = (rawPath.find("://") != std::string::npos);
            std::array<int32_t, 100> tiles;
            tiles.fill(-1);
            int loadedCount = 0;
            const int maxV = isRemote ? 2 : 10;
            const int maxU = isRemote ? 4 : 10;
            for (int vTile = 0; vTile < maxV; ++vTile) {
                for (int uTile = 0; uTile < maxU; ++uTile) {
                    const int tileNum = 1001 + vTile * 10 + uTile;
                    const std::string tilePath = prefix + std::to_string(tileNum) + suffix;
                    if (!isRemote) {
                        std::error_code ec;
                        if (!std::filesystem::exists(tilePath, ec)) continue;
                    }
                    const int32_t tid = registerTexture(tilePath, isSrgb, flipVertical);
                    if (tid >= 0) {
                        tiles[size_t(vTile * 10 + uTile)] = tid;
                        loadedCount++;
                    }
                }
            }
            if (loadedCount == 0) {
                return finishKey(-1, false);
            }
            int32_t encodedId = -1;
            {
                std::lock_guard<std::mutex> lk(mutex);
                const int32_t udimSetIdx = static_cast<int32_t>(udimTable.size() / 100u);
                udimTable.insert(udimTable.end(), tiles.begin(), tiles.end());
                udimDirty = true;
                encodedId = -(udimSetIdx + 2);
                textureCache[key] = encodedId;
                inFlightTextures.erase(key);
                std::cerr << "[HdRadeonPathTracer] Loaded UDIM set #" << udimSetIdx
                          << " (" << loadedCount << " tiles): " << rawPath << "\n";
            }
            texCv.notify_all();
            return encodedId;
        }

        // Perform remote/disk Hio image I/O and decoding WITHOUT holding param->mutex so TBB threads parallelize!
        radeon_pt::TextureInput tex;
        if (!loadTextureHio(rawPath, isSrgb, flipVertical, tex)) {
            return finishKey(-1, false);
        }
        int32_t id = -1;
        {
            std::lock_guard<std::mutex> lk(mutex);
            if (textures.size() < radeon_pt::PathTracerEngine::kMaxTextures) {
                id = static_cast<int32_t>(textures.size());
                std::cerr << "[HdRadeonPathTracer] Loaded texture #" << id << ": " << rawPath
                          << " (" << tex.width << "x" << tex.height
                          << (isSrgb ? ", sRGB" : ", Linear") << ")\n";
                textures.push_back(std::move(tex));
                texturesDirty = true;
            } else {
                std::cerr << "[HdRadeonPathTracer] Texture capacity limit ("
                          << radeon_pt::PathTracerEngine::kMaxTextures << ") reached; skipping: " << rawPath << "\n";
            }
            textureCache[key] = id;
            inFlightTextures.erase(key);
        }
        texCv.notify_all();
        return id;
    }

    radeon_pt::PathTracerEngine* getOrCreateEngineLocked() {
        if (!initAttempted) {
            initAttempted = true;
            try {
                const std::string spv = resolveSpirvFile("ISAAC_RADEON_PATHTRACER_SPV", "radeon-pathtracer.comp.spv");
                const std::string denoiseSpv = resolveSpirvFile("ISAAC_RADEON_PATHTRACER_DENOISE_SPV", "radeon-pathtracer-denoise.comp.spv");
                const std::string aaSpv = resolveSpirvFile("ISAAC_RADEON_PATHTRACER_AA_SPV", "radeon-pathtracer-aa.comp.spv");
                const std::string restirGiSpv = resolveSpirvFile("ISAAC_RADEON_PATHTRACER_RESTIR_GI_SPV", "radeon-pathtracer-restir-gi.comp.spv");
                engine = std::make_unique<radeon_pt::PathTracerEngine>(spv, denoiseSpv, aaSpv, restirGiSpv);
                engine->setRenderScale(renderScale.load());
                if (hasRestirGiOverride) engine->setRestirGiEnabled(restirGiOverride);
                if (!denoiserModeOverride.empty()) engine->setDenoiserMode(denoiserModeOverride);
                if (!oidnQualityOverride.empty()) engine->setOidnQuality(oidnQualityOverride);
                if (hasFxaaOverride) engine->setFxaaEnabled(fxaaOverride);
                std::cerr << "[HdRadeonPathTracer] Vulkan Ray-Query v7.3 initialized on: "
                          << engine->deviceName()
                          << " (Preset: " << qualityPreset
                          << ", SPP: " << samplesPerFrame.load()
                          << ", RenderScale: " << renderScale.load()
                          << ", SPV: " << spv
                          << ", Denoise: " << (denoiseSpv.empty() ? "off" : denoiseSpv)
                          << ", FXAA: " << (aaSpv.empty() ? "off" : aaSpv)
                          << ", ReSTIR-GI-Spatial: " << (restirGiSpv.empty() ? "off" : restirGiSpv) << ")\n";
            } catch (const std::exception& e) {
                initError = e.what();
                std::cerr << "[HdRadeonPathTracer] Vulkan init failed: " << initError << "\n";
            }
        }
        return engine.get();
    }

    void maybeReclaimTexturesOnEmptySceneLocked() {
        if (!meshes.empty() || !materials.empty() || !lights.empty()) return;
        if (!inFlightTextures.empty()) return;
        if (textures.empty() && textureCache.empty() && udimTable.empty() && uploadedHdriTexId < 0) return;
        textures.clear();
        textureCache.clear();
        udimTable.clear();
        uploadedHdriTexId = -1;
        texturesDirty = true;
        udimDirty = true;
    }

    void syncSceneToGpuLocked() {
        const uint64_t curVer = sceneVersion.load();
        if (curVer == uploadedVersion && !texturesDirty) return;
        if (!engine) return;

        // Resolve active HDRI DomeLight texture ID & orientation
        int32_t activeHdriTexId = -1;
        const LightRecord* activeDome = nullptr;
        for (const auto& [path, lr] : lights) {
            if (!lr.visible) continue;
            if (lr.typeId == HdPrimTypeTokens->domeLight) {
                if (!activeDome) activeDome = &lr;
                if (lr.hdriTexId >= 0) {
                    activeHdriTexId = lr.hdriTexId;
                    activeDome = &lr;
                    break;
                }
            }
        }
        activeDomeHasZOffset = false;
        std::array<float, 12> domeEnvToWorld = {
            1.0f, 0.0f, 0.0f, 0.0f,
            0.0f, 1.0f, 0.0f, 0.0f,
            0.0f, 0.0f, 1.0f, 0.0f,
        };
        bool domeHasExplicitOffset = false;
        if (activeDome) {
            domeHasExplicitOffset = activeDome->hasDomeOffset;
            if (activeDome->hasDomeOffset) {
                const GfVec3d yMapped = activeDome->domeOffset.TransformDir(GfVec3d(0.0, 1.0, 0.0));
                if (std::abs(yMapped[2]) > 0.7) {
                    activeDomeHasZOffset = true;
                }
            }
            const GfMatrix4d envToWorldMat = activeDome->hasDomeOffset
                ? (activeDome->domeOffset * activeDome->transform)
                : activeDome->transform;
            domeEnvToWorld = extractOrthonormalBasis3x3(envToWorldMat);
        }

        if (texturesDirty || activeHdriTexId != uploadedHdriTexId) {
            engine->uploadTextures(textures, activeHdriTexId);
            texturesDirty = false;
            uploadedHdriTexId = activeHdriTexId;
        }
        if (udimDirty) {
            engine->uploadUdimTable(udimTable);
            udimDirty = false;
        }

        if (curVer == uploadedVersion) return;

        std::vector<radeon_pt::GpuMaterialData> gpuMats;
        std::map<SdfPath, uint32_t> matIndex;
        // Material 0 = default neutral PBR (opacityFlags bit3=0 -> allows displayColor tint)
        gpuMats.push_back(radeon_pt::GpuMaterialData{});
        for (const auto& [path, mat] : materials) {
            matIndex[path] = static_cast<uint32_t>(gpuMats.size());
            gpuMats.push_back(mat);
        }

        // Pre-scan geometry keys so transform-only animation frames skip ALL CPU vertex/index deep copies!
        std::vector<uint64_t> geomKeys;
        geomKeys.reserve(meshes.size());
        for (const auto& [path, rec] : meshes) {
            if (!rec.visible || rec.positions.empty() || rec.indices.empty()) continue;
            const size_t xCount = rec.transforms.empty() ? 1u : rec.transforms.size();
            for (size_t xi = 0; xi < xCount; ++xi) {
                geomKeys.push_back(rec.geometryKey);
            }
        }
        const bool skipGeomCopy = engine->hasMatchingLayout(geomKeys);

        std::vector<radeon_pt::MeshInput> gpuMeshes;
        gpuMeshes.reserve(geomKeys.size());
        std::unordered_set<uint64_t> populatedGeomKeys;
        populatedGeomKeys.reserve(meshes.size());
        struct PendingRefit {
            uint32_t instIdx;
            const std::vector<float>* positions;
            const std::vector<float>* normals;
            uint32_t vertCount;
        };
        std::vector<PendingRefit> pendingRefits;
        const size_t totalMatCount = gpuMats.size();
        for (auto& [path, rec] : meshes) {
            if (!rec.visible || rec.positions.empty() || rec.indices.empty()) continue;

            uint32_t mId = 0;
            auto mit = matIndex.find(rec.materialId);
            const bool materialBound = (mit != matIndex.end());
            if (materialBound) {
                mId = mit->second;
            } else if (rec.hasDisplayColor) {
                radeon_pt::GpuMaterialData dispMat{};
                dispMat.albedoMetallic[0] = rec.displayColor[0];
                dispMat.albedoMetallic[1] = rec.displayColor[1];
                dispMat.albedoMetallic[2] = rec.displayColor[2];
                dispMat.albedoMetallic[3] = 0.0f;
                dispMat.roughnessIorTrans[0] = 0.50f;
                // Keep bit3 (hasAuthoredDiffuse) = 0 so per-vertex displayColors override cleanly
                mId = static_cast<uint32_t>(gpuMats.size());
                gpuMats.push_back(dispMat);
            }

            std::shared_ptr<const std::vector<uint32_t>> triMats;
            if (!rec.triMaterialSlots.empty()) {
                if (rec.cachedTriMats &&
                    rec.cachedTriMats->size() == rec.triMaterialSlots.size() &&
                    rec.cachedTriMatsBaseId == mId &&
                    rec.cachedTriMatsMatCount == totalMatCount) {
                    triMats = rec.cachedTriMats;
                } else {
                    auto tm = std::make_shared<std::vector<uint32_t>>(rec.triMaterialSlots.size(), mId);
                    for (size_t t = 0; t < tm->size(); ++t) {
                        const uint32_t sl = rec.triMaterialSlots[t];
                        if (sl != std::numeric_limits<uint32_t>::max() && sl < rec.subsetMaterialIds.size()) {
                            auto sit = matIndex.find(rec.subsetMaterialIds[sl]);
                            if (sit != matIndex.end()) {
                                (*tm)[t] = sit->second;
                            }
                        }
                    }
                    rec.cachedTriMats = tm;
                    rec.cachedTriMatsBaseId = mId;
                    rec.cachedTriMatsMatCount = totalMatCount;
                    triMats = std::move(tm);
                }
            }

            std::shared_ptr<const std::vector<float>> dispCols;
            if (!rec.displayColors.empty() && rec.displayColors.size() == rec.positions.size()) {
                if (!rec.cachedDisplayColors || rec.cachedDisplayColors->size() != rec.displayColors.size()) {
                    rec.cachedDisplayColors = std::make_shared<std::vector<float>>(rec.displayColors);
                }
                dispCols = rec.cachedDisplayColors;
            }

            const auto& xforms = rec.transforms.empty()
                ? std::vector<GfMatrix4d>{GfMatrix4d(1.0)}
                : rec.transforms;
            const bool needsRefit = skipGeomCopy && rec.deformable &&
                (rec.deformVersion != rec.uploadedDeformVersion);
            int32_t instIdx = 0;
            for (const GfMatrix4d& xf : xforms) {
                const uint32_t globalInstIdx = static_cast<uint32_t>(gpuMeshes.size());
                if (needsRefit && instIdx == 0) {
                    pendingRefits.push_back(PendingRefit{
                        globalInstIdx,
                        &rec.positions,
                        rec.normals.size() == rec.positions.size() ? &rec.normals : nullptr,
                        static_cast<uint32_t>(rec.positions.size() / 3u),
                    });
                }
                radeon_pt::MeshInput mi;
                mi.geometryKey = rec.geometryKey;
                const bool needGeom = !skipGeomCopy &&
                    (rec.geometryKey == 0u || populatedGeomKeys.insert(rec.geometryKey).second);
                if (needGeom) {
                    mi.positions = rec.positions;
                    mi.normals = rec.normals;
                    mi.uvs = rec.uvs;
                    mi.uvs1 = rec.uvs1;
                    mi.indices = rec.indices;
                }
                mi.materialId = mId;
                mi.triMaterialIds = triMats;
                mi.displayColors = dispCols;
                mi.materialBound = materialBound;
                mi.deformable = rec.deformable;
                mi.primId = rec.primId;
                mi.instanceId = instIdx++;
                gfMatrix4dToRowMajor3x4(xf, mi.transform);
                gpuMeshes.push_back(std::move(mi));
            }
            if (needsRefit || !skipGeomCopy) {
                rec.uploadedDeformVersion = rec.deformVersion;
            }
        }

        std::vector<radeon_pt::GpuLightData> gpuLights;
        std::array<float, 3> domeTint = {0.75f, 0.82f, 0.92f};

        bool hasStageUsdLuxLight = false;
        bool hasStageDomeLight = false;
        bool hasStageDistantLight = false;
        for (const auto& [path, lr] : lights) {
            if (!lr.visible) continue;
            if (lr.typeId != HdPrimTypeTokens->simpleLight) {
                hasStageUsdLuxLight = true;
            }
            if (lr.typeId == HdPrimTypeTokens->domeLight) {
                hasStageDomeLight = true;
            } else if (lr.typeId == HdPrimTypeTokens->distantLight) {
                hasStageDistantLight = true;
            }
        }
        // Indoor scenes lit strictly by local UsdLux fixtures (Rect/Sphere/Disk/Cylinder, no Dome/Sun)
        // should NOT receive a bright blue outdoor sky wash.
        if (hasStageUsdLuxLight && !hasStageDomeLight && !hasStageDistantLight) {
            domeTint = {0.06f, 0.06f, 0.065f};
        }

        for (const auto& [path, lr] : lights) {
            if (!lr.visible) continue;
            if (hasStageUsdLuxLight && lr.typeId == HdPrimTypeTokens->simpleLight) {
                continue;
            }
            const float expScale = std::pow(2.0f, std::clamp(lr.exposure, -10.0f, 12.0f));
            const float power = lr.intensity * expScale;
            if (lr.typeId == HdPrimTypeTokens->domeLight) {
                float domeScale = 0.0f;
                if (power > 1e-6f) {
                    if (lr.hdriTexId >= 0) {
                        domeScale = (power > 50.0f) ? std::clamp(power / 1000.0f, 0.1f, 3.0f)
                                                    : std::clamp(power, 0.0f, 3.0f);
                    } else {
                        domeScale = (power > 50.0f) ? std::clamp(power / 1000.0f, 0.2f, 2.0f)
                                                    : std::clamp(power * 0.55f, 0.0f, 2.5f);
                    }
                }
                domeTint = {
                    lr.color[0] * domeScale,
                    lr.color[1] * domeScale,
                    lr.color[2] * domeScale,
                };
                continue;
            }

            radeon_pt::GpuLightData gl{};
            gl.colorIntensity[0] = lr.color[0];
            gl.colorIntensity[1] = lr.color[1];
            gl.colorIntensity[2] = lr.color[2];
            gl.sizeParams[3] = 1.0f;

            const GfVec3d pos = lr.transform.ExtractTranslation();
            GfVec3d dirZ = lr.transform.TransformDir(GfVec3d(0.0, 0.0, 1.0));
            if (dirZ.GetLengthSq() > 1e-12) dirZ.Normalize();
            GfVec3d rightX = lr.transform.TransformDir(GfVec3d(1.0, 0.0, 0.0));
            const float scaleX = std::max(float(rightX.GetLength()), 1e-4f);
            if (rightX.GetLengthSq() > 1e-12) rightX.Normalize();
            GfVec3d upY = lr.transform.TransformDir(GfVec3d(0.0, 1.0, 0.0));
            const float scaleY = std::max(float(upY.GetLength()), 1e-4f);
            if (upY.GetLengthSq() > 1e-12) upY.Normalize();
            const float scaleR = 0.5f * (scaleX + scaleY);

            auto normAreaIntensity = [](float p, float area, bool normalizeArea) -> float {
                float v;
                // Omniverse / Isaac Sim UsdLux scenes author photometric intensities in nits/cd/m^2
                // (e.g., 3,000 for studio lights, 200,000-400,000 for warehouse ceiling RectLights),
                // matching ~1/1000 scene-referred radiance at EV=0; keep unit-scale scenes (p<=200) untouched.
                if (p > 200.0f) v = std::clamp(p / 1000.0f, 0.2f, 500.0f);
                else v = std::clamp(p, 0.1f, 80.0f);
                if (normalizeArea && area > 1e-4f) {
                    v = std::clamp(v / area, 0.05f, 500.0f);
                }
                return v;
            };

            if (lr.typeId == HdPrimTypeTokens->distantLight) {
                gl.posDirType[0] = float(dirZ[0]);
                gl.posDirType[1] = float(dirZ[1]);
                gl.posDirType[2] = float(dirZ[2]);
                gl.posDirType[3] = 0.0f;
                const float normI = (power > 50.0f) ? (power / 800.0f) : power;
                gl.colorIntensity[3] = std::clamp(normI, 0.2f, 12.0f);
                const float halfRad = std::clamp(lr.angleDeg, 0.25f, 15.0f) * 0.5f * (3.14159265f / 180.0f);
                gl.sizeParams[0] = std::sin(halfRad);
                gl.sizeParams[2] = lr.coneHalfAngleRad;
                gl.rightVec[3] = lr.coneSoftness;
            } else if (lr.typeId == HdPrimTypeTokens->sphereLight || lr.typeId == HdPrimTypeTokens->simpleLight) {
                gl.posDirType[0] = float(pos[0]);
                gl.posDirType[1] = float(pos[1]);
                gl.posDirType[2] = float(pos[2]);
                gl.posDirType[3] = 1.0f;
                const float rWorld = std::max(lr.radius * scaleR, 0.05f);
                gl.colorIntensity[3] = normAreaIntensity(power, 3.14159265f * rWorld * rWorld, lr.normalize);
                gl.sizeParams[0] = rWorld;
                gl.sizeParams[2] = lr.coneHalfAngleRad;
                gl.rightVec[0] = float(rightX[0]); gl.rightVec[1] = float(rightX[1]); gl.rightVec[2] = float(rightX[2]);
                gl.rightVec[3] = lr.coneSoftness;
                gl.upVec[0] = float(upY[0]); gl.upVec[1] = float(upY[1]); gl.upVec[2] = float(upY[2]);
                gl.upVec[3] = lr.coneFocus;
            } else if (lr.typeId == HdPrimTypeTokens->rectLight) {
                gl.posDirType[0] = float(pos[0]);
                gl.posDirType[1] = float(pos[1]);
                gl.posDirType[2] = float(pos[2]);
                gl.posDirType[3] = 2.0f;
                const float wWorld = std::max(lr.width * scaleX, 0.05f);
                const float hWorld = std::max(lr.height * scaleY, 0.05f);
                gl.colorIntensity[3] = normAreaIntensity(power, wWorld * hWorld, lr.normalize);
                gl.sizeParams[0] = wWorld;
                gl.sizeParams[1] = hWorld;
                gl.sizeParams[2] = lr.coneHalfAngleRad;
                gl.rightVec[0] = float(rightX[0]); gl.rightVec[1] = float(rightX[1]); gl.rightVec[2] = float(rightX[2]);
                gl.rightVec[3] = lr.coneSoftness;
                gl.upVec[0] = float(upY[0]); gl.upVec[1] = float(upY[1]); gl.upVec[2] = float(upY[2]);
                gl.upVec[3] = lr.coneFocus;
            } else if (lr.typeId == HdPrimTypeTokens->diskLight) {
                gl.posDirType[0] = float(pos[0]);
                gl.posDirType[1] = float(pos[1]);
                gl.posDirType[2] = float(pos[2]);
                gl.posDirType[3] = 3.0f;
                const float rWorld = std::max(lr.radius * scaleR, 0.05f);
                gl.colorIntensity[3] = normAreaIntensity(power, 3.14159265f * rWorld * rWorld, lr.normalize);
                gl.sizeParams[0] = rWorld;
                gl.sizeParams[2] = lr.coneHalfAngleRad;
                gl.rightVec[0] = float(rightX[0]); gl.rightVec[1] = float(rightX[1]); gl.rightVec[2] = float(rightX[2]);
                gl.rightVec[3] = lr.coneSoftness;
                gl.upVec[0] = float(upY[0]); gl.upVec[1] = float(upY[1]); gl.upVec[2] = float(upY[2]);
                gl.upVec[3] = lr.coneFocus;
            } else if (lr.typeId == HdPrimTypeTokens->cylinderLight) {
                gl.posDirType[0] = float(pos[0]);
                gl.posDirType[1] = float(pos[1]);
                gl.posDirType[2] = float(pos[2]);
                gl.posDirType[3] = 5.0f;
                const float rWorld = std::max(lr.radius * scaleY, 0.02f);
                const float lenWorld = std::max(lr.length * scaleX, 0.05f);
                gl.colorIntensity[3] = normAreaIntensity(power, 2.0f * 3.14159265f * rWorld * lenWorld, lr.normalize);
                gl.sizeParams[0] = rWorld;
                gl.sizeParams[1] = lenWorld;
                gl.sizeParams[2] = lr.coneHalfAngleRad;
                gl.rightVec[0] = float(rightX[0]); gl.rightVec[1] = float(rightX[1]); gl.rightVec[2] = float(rightX[2]);
                gl.rightVec[3] = lr.coneSoftness;
                gl.upVec[0] = float(upY[0]); gl.upVec[1] = float(upY[1]); gl.upVec[2] = float(upY[2]);
                gl.upVec[3] = lr.coneFocus;
            } else if (lr.typeId == TfToken("portalLight") || lr.typeId == HdPrimTypeTokens->pluginLight) {
                gl.posDirType[0] = float(pos[0]);
                gl.posDirType[1] = float(pos[1]);
                gl.posDirType[2] = float(pos[2]);
                gl.posDirType[3] = 6.0f;
                const float wWorld = std::max(lr.width * scaleX, 0.05f);
                const float hWorld = std::max(lr.height * scaleY, 0.05f);
                gl.colorIntensity[0] = 1.0f;
                gl.colorIntensity[1] = 1.0f;
                gl.colorIntensity[2] = 1.0f;
                gl.colorIntensity[3] = std::max(power, 1.0f);
                gl.sizeParams[0] = wWorld;
                gl.sizeParams[1] = hWorld;
                gl.sizeParams[2] = 0.0f;
                gl.rightVec[0] = float(rightX[0]); gl.rightVec[1] = float(rightX[1]); gl.rightVec[2] = float(rightX[2]);
                gl.rightVec[3] = 0.0f;
                gl.upVec[0] = float(upY[0]); gl.upVec[1] = float(upY[1]); gl.upVec[2] = float(upY[2]);
            } else {
                continue;
            }
            gpuLights.push_back(gl);
        }

        engine->uploadScene(gpuMeshes, gpuMats, gpuLights, domeTint, domeEnvToWorld, domeHasExplicitOffset);
        for (const auto& rf : pendingRefits) {
            engine->updateMeshVertices(
                rf.instIdx,
                rf.positions->data(),
                rf.normals ? rf.normals->data() : nullptr,
                rf.vertCount);
        }
        uploadedVersion = curVer;
    }
};

// ── HdRadeonInstancer (supports USD PointInstancers, thread-safe under TBB) ──
class HdRadeonInstancer final : public HdInstancer {
public:
    HdRadeonInstancer(HdSceneDelegate* delegate, SdfPath const& id)
        : HdInstancer(delegate, id) {}
    ~HdRadeonInstancer() override = default;

    void Sync(
        HdSceneDelegate* sceneDelegate,
        HdRenderParam* /*renderParam*/,
        HdDirtyBits* dirtyBits) override {
        _UpdateInstancer(sceneDelegate, dirtyBits);
        if (HdChangeTracker::IsAnyPrimvarDirty(*dirtyBits, GetId())) {
            _SyncPrimvars(sceneDelegate, dirtyBits);
        }
        *dirtyBits = HdChangeTracker::Clean;
    }

    VtMatrix4dArray ComputeInstanceTransforms(SdfPath const& prototypeId) const {
        HdSceneDelegate* delegate = GetDelegate();
        const SdfPath& id = GetId();
        const VtIntArray instanceIndices = delegate->GetInstanceIndices(id, prototypeId);
        const GfMatrix4d instancerXform = delegate->GetInstancerTransform(id);

        // Snapshot CoW VtArrays under _mutex, then read strictly via cdata() so
        // concurrent TBB prototype Sync() threads NEVER invoke _DetachIfNotUnique().
        VtVec3fArray translations;
        VtVec4fArray rotations;
        VtVec3fArray scales;
        VtMatrix4dArray instanceXforms;
        {
            std::lock_guard<std::mutex> lock(_mutex);
            translations = _translations;
            rotations = _rotations;
            scales = _scales;
            instanceXforms = _instanceXforms;
        }

        const size_t count = instanceIndices.size();
        const int* idxData = instanceIndices.cdata();
        const GfVec3f* trData = translations.cdata();
        const size_t trSize = translations.size();
        const GfVec4f* rotData = rotations.cdata();
        const size_t rotSize = rotations.size();
        const GfVec3f* scData = scales.cdata();
        const size_t scSize = scales.size();
        const GfMatrix4d* xfData = instanceXforms.cdata();
        const size_t xfSize = instanceXforms.size();

        VtMatrix4dArray transforms(count);
        GfMatrix4d* outData = transforms.data();
        for (size_t i = 0; i < count; ++i) {
            const int idx = idxData[i];
            GfMatrix4d m(1.0);
            if (idx >= 0) {
                const size_t uidx = static_cast<size_t>(idx);
                if (uidx < scSize) {
                    GfMatrix4d s(1.0);
                    s.SetScale(GfVec3d(scData[uidx]));
                    m = m * s;
                }
                if (uidx < rotSize) {
                    const GfVec4f& q = rotData[uidx];
                    GfMatrix4d r(1.0);
                    r.SetRotate(GfRotation(GfQuaternion(q[0], GfVec3d(q[1], q[2], q[3]))));
                    m = m * r;
                }
                if (uidx < trSize) {
                    GfMatrix4d t(1.0);
                    t.SetTranslate(GfVec3d(trData[uidx]));
                    m = m * t;
                }
                if (uidx < xfSize) {
                    m = m * xfData[uidx];
                }
            }
            outData[i] = m * instancerXform;
        }

        // Compose hierarchical/nested parent instancers if present.
        const SdfPath& parentId = GetParentId();
        if (!parentId.IsEmpty()) {
            auto* parentInstancer = static_cast<const HdRadeonInstancer*>(
                delegate->GetRenderIndex().GetInstancer(parentId));
            if (parentInstancer) {
                const VtMatrix4dArray parentXforms =
                    parentInstancer->ComputeInstanceTransforms(id);
                const size_t pCount = parentXforms.size();
                if (pCount > 0) {
                    VtMatrix4dArray combined(pCount * count);
                    GfMatrix4d* dst = combined.data();
                    const GfMatrix4d* pSrc = parentXforms.cdata();
                    const GfMatrix4d* cSrc = transforms.cdata();
                    for (size_t p = 0; p < pCount; ++p) {
                        for (size_t c = 0; c < count; ++c) {
                            dst[p * count + c] = cSrc[c] * pSrc[p];
                        }
                    }
                    return combined;
                }
            }
        }
        return transforms;
    }

private:
    void _SyncPrimvars(HdSceneDelegate* delegate, HdDirtyBits* dirtyBits) {
        const SdfPath& id = GetId();
        HdPrimvarDescriptorVector primvars = delegate->GetPrimvarDescriptors(id, HdInterpolationInstance);
        std::lock_guard<std::mutex> lock(_mutex);
        for (const auto& pv : primvars) {
            if (!HdChangeTracker::IsPrimvarDirty(*dirtyBits, id, pv.name)) continue;
            VtValue val = delegate->Get(id, pv.name);
            if (pv.name == HdInstancerTokens->instanceTranslations && val.IsHolding<VtVec3fArray>()) {
                _translations = val.UncheckedGet<VtVec3fArray>();
            } else if (pv.name == HdInstancerTokens->instanceRotations) {
                if (val.IsHolding<VtQuathArray>()) {
                    const VtQuathArray& qa = val.UncheckedGet<VtQuathArray>();
                    const GfQuath* src = qa.cdata();
                    VtVec4fArray out(qa.size());
                    GfVec4f* dst = out.data();
                    for (size_t i = 0; i < qa.size(); ++i) {
                        const GfVec3h im = src[i].GetImaginary();
                        dst[i] = GfVec4f(static_cast<float>(src[i].GetReal()),
                                         static_cast<float>(im[0]),
                                         static_cast<float>(im[1]),
                                         static_cast<float>(im[2]));
                    }
                    _rotations = std::move(out);
                } else if (val.IsHolding<VtQuatfArray>()) {
                    const VtQuatfArray& qa = val.UncheckedGet<VtQuatfArray>();
                    const GfQuatf* src = qa.cdata();
                    VtVec4fArray out(qa.size());
                    GfVec4f* dst = out.data();
                    for (size_t i = 0; i < qa.size(); ++i) {
                        const GfVec3f im = src[i].GetImaginary();
                        dst[i] = GfVec4f(src[i].GetReal(), im[0], im[1], im[2]);
                    }
                    _rotations = std::move(out);
                } else if (val.IsHolding<VtQuatdArray>()) {
                    const VtQuatdArray& qa = val.UncheckedGet<VtQuatdArray>();
                    const GfQuatd* src = qa.cdata();
                    VtVec4fArray out(qa.size());
                    GfVec4f* dst = out.data();
                    for (size_t i = 0; i < qa.size(); ++i) {
                        const GfVec3d im = src[i].GetImaginary();
                        dst[i] = GfVec4f(static_cast<float>(src[i].GetReal()),
                                         static_cast<float>(im[0]),
                                         static_cast<float>(im[1]),
                                         static_cast<float>(im[2]));
                    }
                    _rotations = std::move(out);
                } else if (val.IsHolding<VtVec4fArray>()) {
                    _rotations = val.UncheckedGet<VtVec4fArray>();
                }
            } else if (pv.name == HdInstancerTokens->instanceScales && val.IsHolding<VtVec3fArray>()) {
                _scales = val.UncheckedGet<VtVec3fArray>();
            } else if (pv.name == HdInstancerTokens->instanceTransforms && val.IsHolding<VtMatrix4dArray>()) {
                _instanceXforms = val.UncheckedGet<VtMatrix4dArray>();
            }
        }
    }

    mutable std::mutex _mutex;
    VtVec3fArray _translations;
    VtVec4fArray _rotations;
    VtVec3fArray _scales;
    VtMatrix4dArray _instanceXforms;
};

// ── HdRadeonMesh ─────────────────────────────────────────────────────────────
class HdRadeonMesh final : public HdMesh {
public:
    explicit HdRadeonMesh(SdfPath const& id) : HdMesh(id) {}
    ~HdRadeonMesh() override = default;

    HdDirtyBits GetInitialDirtyBitsMask() const override {
        return HdChangeTracker::Clean
            | HdChangeTracker::InitRepr
            | HdChangeTracker::DirtyPoints
            | HdChangeTracker::DirtyTopology
            | HdChangeTracker::DirtyTransform
            | HdChangeTracker::DirtyVisibility
            | HdChangeTracker::DirtyRenderTag
            | HdChangeTracker::DirtyPrimvar
            | HdChangeTracker::DirtyComputationPrimvarDesc
            | HdChangeTracker::DirtyMaterialId
            | HdChangeTracker::DirtyInstancer
            | HdChangeTracker::DirtyInstanceIndex;
    }

    void Sync(
        HdSceneDelegate* sceneDelegate,
        HdRenderParam* renderParam,
        HdDirtyBits* dirtyBits,
        TfToken const& /*reprToken*/) override {
        auto* param = static_cast<HdRadeonRenderParam*>(renderParam);
        const SdfPath& id = GetId();

        _UpdateInstancer(sceneDelegate, dirtyBits);
        HdInstancer::_SyncInstancerAndParents(sceneDelegate->GetRenderIndex(), GetInstancerId());

        if (*dirtyBits & (HdChangeTracker::DirtyVisibility | HdChangeTracker::DirtyRenderTag)) {
            _UpdateVisibility(sceneDelegate, dirtyBits);
            const TfToken renderTag = sceneDelegate->GetRenderTag(id);
            const bool renderableTag =
                renderTag != HdRenderTagTokens->guide &&
                renderTag != HdRenderTagTokens->hidden;
            _record.visible = IsVisible() && renderableTag;
        }
        if (*dirtyBits & HdChangeTracker::DirtyMaterialId) {
            SetMaterialId(sceneDelegate->GetMaterialId(id));
            _record.materialId = GetMaterialId();
        }
        if (*dirtyBits & HdChangeTracker::DirtyTransform) {
            _localTransform = sceneDelegate->GetTransform(id);
        }

        bool geomDirty = false;
        bool subsetsDirty = false;
        if (*dirtyBits & (HdChangeTracker::DirtyTopology | HdChangeTracker::DirtyMaterialId)) {
            _topology = GetMeshTopology(sceneDelegate);
            subsetsDirty = true;
            if (*dirtyBits & HdChangeTracker::DirtyTopology) {
                HdMeshUtil util(&_topology, id);
                VtVec3iArray triIndices;
                VtIntArray primParams;
                util.ComputeTriangleIndices(&triIndices, &primParams);
                _rawTriIndices = triIndices;
                _rawPrimParams = primParams;
                geomDirty = true;
            }
        }
        bool pointsFromExtComp = false;
        bool normalsFromExtComp = false;
        if (*dirtyBits & (HdChangeTracker::DirtyPoints | HdChangeTracker::DirtyPrimvar | HdChangeTracker::DirtyComputationPrimvarDesc)) {
            const HdExtComputationPrimvarDescriptorVector compPrimvars =
                sceneDelegate->GetExtComputationPrimvarDescriptors(id, HdInterpolationVertex);
            HdExtComputationPrimvarDescriptorVector activeCompPrimvars;
            activeCompPrimvars.reserve(compPrimvars.size());
            for (const HdExtComputationPrimvarDescriptor& pv : compPrimvars) {
                if (pv.name == HdTokens->points ||
                    pv.name == HdTokens->normals ||
                    HdChangeTracker::IsPrimvarDirty(*dirtyBits, id, pv.name)) {
                    activeCompPrimvars.push_back(pv);
                }
            }
            if (!activeCompPrimvars.empty()) {
                const HdExtComputationUtils::ValueStore valueStore =
                    HdExtComputationUtils::GetComputedPrimvarValues(activeCompPrimvars, sceneDelegate);
                auto pit = valueStore.find(HdTokens->points);
                if (pit != valueStore.end() && pit->second.IsHolding<VtVec3fArray>()) {
                    const auto& pts = pit->second.UncheckedGet<VtVec3fArray>();
                    if (!pts.empty()) {
                        _rawPoints = pts;
                        pointsFromExtComp = true;
                        geomDirty = true;
                    }
                }
                auto nit = valueStore.find(HdTokens->normals);
                if (nit != valueStore.end() && nit->second.IsHolding<VtVec3fArray>()) {
                    const auto& nrms = nit->second.UncheckedGet<VtVec3fArray>();
                    if (!nrms.empty()) {
                        _rawNormals = nrms;
                        normalsFromExtComp = true;
                        geomDirty = true;
                    }
                }
            }
        }
        if (pointsFromExtComp && !normalsFromExtComp && !_rawNormals.empty()) {
            // Recompute normals from deformed UsdSkel points instead of keeping stale rest-pose normals
            _rawNormals.clear();
            geomDirty = true;
        }
        if ((*dirtyBits & HdChangeTracker::DirtyPoints) && !pointsFromExtComp) {
            VtValue val = GetPoints(sceneDelegate);
            if (val.IsHolding<VtVec3fArray>()) {
                _rawPoints = val.UncheckedGet<VtVec3fArray>();
                geomDirty = true;
            }
        }
        if (*dirtyBits & HdChangeTracker::DirtyPrimvar) {
            // Normals (vertex, uniform/per-face, or face-varying); ignore degenerate all-zero fallback arrays
            if (!normalsFromExtComp && !pointsFromExtComp) {
                VtValue nVal = GetNormals(sceneDelegate);
                if (nVal.IsHolding<VtVec3fArray>()) {
                    const auto& cand = nVal.UncheckedGet<VtVec3fArray>();
                    bool hasValidNormal = false;
                    for (const GfVec3f& n : cand) {
                        const float l2 = n.GetLengthSq();
                        if (std::isfinite(l2) && l2 > 1e-8f) {
                            hasValidNormal = true;
                            break;
                        }
                    }
                    if (hasValidNormal) {
                        _rawNormals = cand;
                        geomDirty = true;
                    } else if (!_rawNormals.empty()) {
                        _rawNormals.clear();
                        geomDirty = true;
                    }
                }
            }

            // Primary UV coordinates: check st, st0, uv, uv0, primvars:st, map1
            static const std::array<TfToken, 6> uvCandidates = {
                TfToken("st"), TfToken("st0"), TfToken("uv"), TfToken("uv0"), TfToken("primvars:st"), TfToken("map1")
            };
            TfToken primaryUvTok;
            for (const TfToken& uvTok : uvCandidates) {
                VtValue uvVal = GetPrimvar(sceneDelegate, uvTok);
                if (uvVal.IsHolding<VtVec2fArray>()) {
                    const auto& arr = uvVal.UncheckedGet<VtVec2fArray>();
                    if (!arr.empty()) {
                        _rawUvs = arr;
                        primaryUvTok = uvTok;
                        geomDirty = true;
                        break;
                    }
                }
            }

            // Secondary UV coordinates: check st1, uv1, primvars:st1, map2, UVMap_1, texcoord1
            static const std::array<TfToken, 6> uv1Candidates = {
                TfToken("st1"), TfToken("uv1"), TfToken("primvars:st1"), TfToken("map2"), TfToken("UVMap_1"), TfToken("texcoord1")
            };
            bool foundUv1 = false;
            for (const TfToken& uvTok : uv1Candidates) {
                if (uvTok == primaryUvTok) continue;
                VtValue uvVal = GetPrimvar(sceneDelegate, uvTok);
                if (uvVal.IsHolding<VtVec2fArray>()) {
                    const auto& arr = uvVal.UncheckedGet<VtVec2fArray>();
                    if (!arr.empty()) {
                        _rawUvs1 = arr;
                        foundUv1 = true;
                        geomDirty = true;
                        break;
                    }
                }
            }
            if (!foundUv1 && !_rawUvs1.empty()) {
                _rawUvs1.clear();
                geomDirty = true;
            }

            // displayColor primvar (constant / vertex / uniform / faceVarying)
            VtValue cVal = GetPrimvar(sceneDelegate, HdTokens->displayColor);
            VtVec3fArray nextColors;
            if (cVal.IsHolding<VtVec3fArray>()) {
                nextColors = cVal.UncheckedGet<VtVec3fArray>();
            } else if (cVal.IsHolding<GfVec3f>()) {
                nextColors.push_back(cVal.UncheckedGet<GfVec3f>());
            } else if (cVal.IsHolding<VtVec3hArray>()) {
                const auto& hs = cVal.UncheckedGet<VtVec3hArray>();
                nextColors.reserve(hs.size());
                for (const GfVec3h& h : hs) {
                    nextColors.push_back(GfVec3f(float(h[0]), float(h[1]), float(h[2])));
                }
            }
            if (!nextColors.empty()) {
                _rawDisplayColors = std::move(nextColors);
                _record.displayColor = _rawDisplayColors[0];
                _record.hasDisplayColor = true;
                geomDirty = true;
            } else if (!_rawDisplayColors.empty()) {
                _rawDisplayColors.clear();
                _record.hasDisplayColor = false;
                geomDirty = true;
            }
        }

        // Rebuild resolved mesh buffers & geometryKey ONLY when geometry actually changed!
        // Transform-only / animation frames leave geometryKey untouched -> zero BLAS rebuild!
        // Deformable / UsdSkel point-only updates keep geometryKey stable and bump deformVersion -> BLAS refit!
        const bool topologyUnchanged =
            !(*dirtyBits & HdChangeTracker::DirtyTopology) &&
            _record.geometryKey != 0 &&
            !_record.positions.empty() &&
            !_record.indices.empty();
        if (geomDirty || _record.geometryKey == 0) {
            const uint64_t prevGeomKey = _record.geometryKey;
            const bool wasDeformable = _record.deformable;
            const size_t prevVertCount = _record.positions.size();
            const size_t prevIdxCount = _record.indices.size();
            if (pointsFromExtComp) {
                _record.deformable = true;
            }
            const bool isDeformRefit = topologyUnchanged &&
                _record.positions.size() == prevVertCount &&
                _record.indices.size() == prevIdxCount;
            if (isDeformRefit) {
                _record.deformable = true;
            }
            _rebuildResolvedGeometry(id);
            if (isDeformRefit && wasDeformable &&
                _record.positions.size() == prevVertCount &&
                _record.indices.size() == prevIdxCount) {
                // Already owns a private ALLOW_UPDATE BLAS -> keep geometryKey stable and refit in-place!
                _record.geometryKey = prevGeomKey;
                _record.deformVersion += 1;
            }
            _record.cachedDisplayColors.reset();
            subsetsDirty = true;
        }
        if (subsetsDirty) {
            _rebuildSubsets();
            _record.cachedTriMats.reset();
            if (!_record.triMaterialSlots.empty() && !_record.deformable) {
                _record.geometryKey = computeGeometryHash(
                    id.GetString(),
                    _record.positions,
                    _record.normals,
                    _record.uvs,
                    _record.indices,
                    _record.hasDisplayColor,
                    &_record.uvs1,
                    /*includePrimId=*/false,
                    _record.hasDisplayColor ? &_record.displayColors : nullptr,
                    &_record.triMaterialSlots,
                    &_record.subsetMaterialIds);
            }
        }

        // Compute world transforms (handles single mesh OR PointInstancer!)
        _record.transforms.clear();
        if (!GetInstancerId().IsEmpty()) {
            HdRenderIndex& renderIndex = sceneDelegate->GetRenderIndex();
            auto* instancer = static_cast<HdRadeonInstancer*>(renderIndex.GetInstancer(GetInstancerId()));
            if (instancer) {
                VtMatrix4dArray instXforms = instancer->ComputeInstanceTransforms(id);
                _record.transforms.reserve(instXforms.size());
                for (const GfMatrix4d& ix : instXforms) {
                    _record.transforms.push_back(_localTransform * ix);
                }
            }
        }
        if (_record.transforms.empty()) {
            _record.transforms.push_back(_localTransform);
        }

        _record.primId = GetPrimId();
        {
            std::lock_guard<std::mutex> lock(param->mutex);
            auto it = param->meshes.find(id);
            if (!geomDirty && !subsetsDirty && it != param->meshes.end() &&
                _record.geometryKey != 0 && it->second.geometryKey == _record.geometryKey) {
                // Fast transform/visibility/material-only update: avoid copying vertex/index arrays!
                it->second.transforms = _record.transforms;
                it->second.materialId = _record.materialId;
                it->second.displayColor = _record.displayColor;
                it->second.hasDisplayColor = _record.hasDisplayColor;
                it->second.visible = _record.visible;
                it->second.primId = _record.primId;
            } else {
                param->meshes[id] = _record;
            }
            param->sceneVersion.fetch_add(1);
        }

        *dirtyBits = HdChangeTracker::Clean;
    }

    void Finalize(HdRenderParam* renderParam) override {
        auto* param = static_cast<HdRadeonRenderParam*>(renderParam);
        if (param) {
            std::lock_guard<std::mutex> lock(param->mutex);
            param->meshes.erase(GetId());
            param->maybeReclaimTexturesOnEmptySceneLocked();
            param->sceneVersion.fetch_add(1);
        }
    }

protected:
    HdDirtyBits _PropagateDirtyBits(HdDirtyBits bits) const override { return bits; }
    void _InitRepr(TfToken const& /*reprToken*/, HdDirtyBits* /*dirtyBits*/) override {}

private:
    void _rebuildSubsets() {
        _record.triMaterialSlots.clear();
        _record.subsetMaterialIds.clear();
        const size_t numTris = _rawTriIndices.size();
        const size_t numFaces = _topology.GetFaceVertexCounts().size();
        if (numTris == 0 || numFaces == 0 || _rawPrimParams.size() != numTris) {
            return;
        }
        const HdGeomSubsets& subsets = _topology.GetGeomSubsets();
        if (subsets.empty()) {
            return;
        }

        std::vector<int32_t> faceSlot(numFaces, -1);
        for (const HdGeomSubset& s : subsets) {
            if (s.materialId.IsEmpty()) continue;
            const int32_t slot = static_cast<int32_t>(_record.subsetMaterialIds.size());
            _record.subsetMaterialIds.push_back(s.materialId);
            for (int f : s.indices) {
                if (f >= 0 && static_cast<size_t>(f) < numFaces && faceSlot[f] < 0) {
                    faceSlot[f] = slot;
                }
            }
        }
        if (_record.subsetMaterialIds.empty()) {
            return;
        }

        _record.triMaterialSlots.assign(numTris, std::numeric_limits<uint32_t>::max());
        for (size_t t = 0; t < numTris; ++t) {
            const int f = HdMeshUtil::DecodeFaceIndexFromCoarseFaceParam(_rawPrimParams[t]);
            if (f >= 0 && static_cast<size_t>(f) < numFaces && faceSlot[f] >= 0) {
                _record.triMaterialSlots[t] = static_cast<uint32_t>(faceSlot[f]);
            }
        }
    }

    void _rebuildResolvedGeometry(const SdfPath& id) {
        _record.positions.clear();
        _record.normals.clear();
        _record.uvs.clear();
        _record.uvs1.clear();
        _record.displayColors.clear();
        _record.indices.clear();

        const size_t numPts = _rawPoints.size();
        const size_t numTris = _rawTriIndices.size();
        if (numPts < 3 || numTris == 0) {
            _record.geometryKey = 0;
            return;
        }

        const size_t fviCount = _topology.GetFaceVertexIndices().size();
        const size_t numFaces = _topology.GetFaceVertexCounts().size();
        const bool hasPrimParams = (_rawPrimParams.size() == numTris);

        const bool uvIsVertex = (!_rawUvs.empty() && _rawUvs.size() == numPts);
        const bool uvIsFaceVarying = (!_rawUvs.empty() && !uvIsVertex && fviCount > 0 && _rawUvs.size() == fviCount);
        const bool uv1IsVertex = (!_rawUvs1.empty() && _rawUvs1.size() == numPts);
        const bool uv1IsFaceVarying = (!_rawUvs1.empty() && !uv1IsVertex && fviCount > 0 && _rawUvs1.size() == fviCount);
        const bool normIsVertex = (!_rawNormals.empty() && _rawNormals.size() == numPts);
        const bool normIsUniform = (!_rawNormals.empty() && !normIsVertex && numFaces > 0 && _rawNormals.size() == numFaces && hasPrimParams);
        const bool normIsFaceVarying = (!_rawNormals.empty() && !normIsVertex && !normIsUniform && fviCount > 0 && _rawNormals.size() == fviCount);

        const bool dcIsConstant = (_rawDisplayColors.size() == 1);
        const bool dcIsVertex = (!_rawDisplayColors.empty() && !dcIsConstant && _rawDisplayColors.size() == numPts);
        const bool dcIsUniform = (!_rawDisplayColors.empty() && !dcIsConstant && !dcIsVertex && numFaces > 0 && _rawDisplayColors.size() == numFaces && hasPrimParams);
        const bool dcIsFaceVarying = (!_rawDisplayColors.empty() && !dcIsConstant && !dcIsVertex && !dcIsUniform && fviCount > 0 && _rawDisplayColors.size() == fviCount);

        VtVec2fArray triUvs;
        bool hasTriUvs = false;
        if (uvIsFaceVarying) {
            HdMeshUtil util(&_topology, id);
            VtValue triVal;
            if (util.ComputeTriangulatedFaceVaryingPrimvar(
                    _rawUvs.data(), static_cast<int>(_rawUvs.size()), HdTypeFloatVec2, &triVal) == HdMeshComputationResult::Success &&
                triVal.IsHolding<VtVec2fArray>()) {
                triUvs = triVal.UncheckedGet<VtVec2fArray>();
                hasTriUvs = (triUvs.size() == numTris * 3);
            }
        }

        VtVec2fArray triUvs1;
        bool hasTriUvs1 = false;
        if (uv1IsFaceVarying) {
            HdMeshUtil util(&_topology, id);
            VtValue triVal;
            if (util.ComputeTriangulatedFaceVaryingPrimvar(
                    _rawUvs1.data(), static_cast<int>(_rawUvs1.size()), HdTypeFloatVec2, &triVal) == HdMeshComputationResult::Success &&
                triVal.IsHolding<VtVec2fArray>()) {
                triUvs1 = triVal.UncheckedGet<VtVec2fArray>();
                hasTriUvs1 = (triUvs1.size() == numTris * 3);
            }
        }

        VtVec3fArray triNorms;
        bool hasTriNorms = false;
        if (normIsFaceVarying) {
            HdMeshUtil util(&_topology, id);
            VtValue triVal;
            if (util.ComputeTriangulatedFaceVaryingPrimvar(
                    _rawNormals.data(), static_cast<int>(_rawNormals.size()), HdTypeFloatVec3, &triVal) == HdMeshComputationResult::Success &&
                triVal.IsHolding<VtVec3fArray>()) {
                triNorms = triVal.UncheckedGet<VtVec3fArray>();
                hasTriNorms = (triNorms.size() == numTris * 3);
            }
        }

        VtVec3fArray triDisplayColors;
        bool hasTriDisplayColors = false;
        if (dcIsFaceVarying) {
            HdMeshUtil util(&_topology, id);
            VtValue triVal;
            if (util.ComputeTriangulatedFaceVaryingPrimvar(
                    _rawDisplayColors.data(), static_cast<int>(_rawDisplayColors.size()), HdTypeFloatVec3, &triVal) == HdMeshComputationResult::Success &&
                triVal.IsHolding<VtVec3fArray>()) {
                triDisplayColors = triVal.UncheckedGet<VtVec3fArray>();
                hasTriDisplayColors = (triDisplayColors.size() == numTris * 3);
            }
        }

        const bool hasAnyDisplayColor = dcIsConstant || dcIsVertex || dcIsUniform || hasTriDisplayColors;
        const bool flipWinding = (_topology.GetOrientation() == HdTokens->leftHanded);

        if (hasTriUvs || hasTriUvs1 || hasTriNorms || normIsUniform || hasTriDisplayColors || dcIsUniform) {
            // Unroll triangles to preserve exact face-varying / uniform UVs, normals, and displayColors
            _record.positions.reserve(numTris * 9);
            _record.indices.reserve(numTris * 3);
            if (hasTriUvs || uvIsVertex) _record.uvs.reserve(numTris * 6);
            if (hasTriUvs1 || uv1IsVertex) _record.uvs1.reserve(numTris * 6);
            if (hasTriNorms || normIsVertex || normIsUniform) _record.normals.reserve(numTris * 9);
            if (hasAnyDisplayColor) _record.displayColors.reserve(numTris * 9);

            for (size_t t = 0; t < numTris; ++t) {
                const GfVec3i& tri = _rawTriIndices[t];
                const int coarseFace = hasPrimParams
                    ? HdMeshUtil::DecodeFaceIndexFromCoarseFaceParam(_rawPrimParams[t])
                    : -1;
                for (int k = 0; k < 3; ++k) {
                    const int kk = (flipWinding && k > 0) ? (3 - k) : k;
                    const uint32_t vi = static_cast<uint32_t>(std::clamp(tri[kk], 0, int(numPts) - 1));
                    const GfVec3f& p = _rawPoints[vi];
                    _record.positions.push_back(p[0]);
                    _record.positions.push_back(p[1]);
                    _record.positions.push_back(p[2]);

                    if (hasTriUvs) {
                        const GfVec2f& uv = triUvs[t * 3 + kk];
                        _record.uvs.push_back(uv[0]);
                        _record.uvs.push_back(uv[1]);
                    } else if (uvIsVertex) {
                        const GfVec2f& uv = _rawUvs[vi];
                        _record.uvs.push_back(uv[0]);
                        _record.uvs.push_back(uv[1]);
                    }

                    if (hasTriUvs1) {
                        const GfVec2f& uv1 = triUvs1[t * 3 + kk];
                        _record.uvs1.push_back(uv1[0]);
                        _record.uvs1.push_back(uv1[1]);
                    } else if (uv1IsVertex) {
                        const GfVec2f& uv1 = _rawUvs1[vi];
                        _record.uvs1.push_back(uv1[0]);
                        _record.uvs1.push_back(uv1[1]);
                    }

                    if (hasTriNorms) {
                        const GfVec3f& n = triNorms[t * 3 + kk];
                        _record.normals.push_back(n[0]);
                        _record.normals.push_back(n[1]);
                        _record.normals.push_back(n[2]);
                    } else if (normIsUniform) {
                        const int fi = std::clamp(coarseFace, 0, int(numFaces) - 1);
                        const GfVec3f& n = _rawNormals[fi];
                        _record.normals.push_back(n[0]);
                        _record.normals.push_back(n[1]);
                        _record.normals.push_back(n[2]);
                    } else if (normIsVertex) {
                        const GfVec3f& n = _rawNormals[vi];
                        _record.normals.push_back(n[0]);
                        _record.normals.push_back(n[1]);
                        _record.normals.push_back(n[2]);
                    }

                    if (hasAnyDisplayColor) {
                        GfVec3f dc(1.0f, 1.0f, 1.0f);
                        if (hasTriDisplayColors) dc = triDisplayColors[t * 3 + kk];
                        else if (dcIsUniform) dc = _rawDisplayColors[std::clamp(coarseFace, 0, int(numFaces) - 1)];
                        else if (dcIsVertex) dc = _rawDisplayColors[vi];
                        else if (dcIsConstant) dc = _rawDisplayColors[0];
                        _record.displayColors.push_back(dc[0]);
                        _record.displayColors.push_back(dc[1]);
                        _record.displayColors.push_back(dc[2]);
                    }

                    _record.indices.push_back(static_cast<uint32_t>(_record.indices.size()));
                }
            }
        } else {
            // Indexed geometry path
            _record.positions.reserve(numPts * 3);
            for (const GfVec3f& p : _rawPoints) {
                _record.positions.push_back(p[0]);
                _record.positions.push_back(p[1]);
                _record.positions.push_back(p[2]);
            }
            if (normIsVertex) {
                _record.normals.reserve(numPts * 3);
                for (const GfVec3f& n : _rawNormals) {
                    _record.normals.push_back(n[0]);
                    _record.normals.push_back(n[1]);
                    _record.normals.push_back(n[2]);
                }
            }
            if (uvIsVertex) {
                _record.uvs.reserve(numPts * 2);
                for (const GfVec2f& uv : _rawUvs) {
                    _record.uvs.push_back(uv[0]);
                    _record.uvs.push_back(uv[1]);
                }
            }
            if (uv1IsVertex) {
                _record.uvs1.reserve(numPts * 2);
                for (const GfVec2f& uv1 : _rawUvs1) {
                    _record.uvs1.push_back(uv1[0]);
                    _record.uvs1.push_back(uv1[1]);
                }
            }
            if (hasAnyDisplayColor) {
                _record.displayColors.reserve(numPts * 3);
                for (size_t v = 0; v < numPts; ++v) {
                    const GfVec3f& dc = dcIsVertex ? _rawDisplayColors[v] : _rawDisplayColors[0];
                    _record.displayColors.push_back(dc[0]);
                    _record.displayColors.push_back(dc[1]);
                    _record.displayColors.push_back(dc[2]);
                }
            }
            _record.indices.reserve(numTris * 3);
            for (const GfVec3i& tri : _rawTriIndices) {
                _record.indices.push_back(static_cast<uint32_t>(tri[0]));
                _record.indices.push_back(static_cast<uint32_t>(flipWinding ? tri[2] : tri[1]));
                _record.indices.push_back(static_cast<uint32_t>(flipWinding ? tri[1] : tri[2]));
            }
        }

        _record.hasDisplayColor = (!_record.displayColors.empty() && _record.displayColors.size() == _record.positions.size());
        _record.geometryKey = computeGeometryHash(
            id.GetString(),
            _record.positions,
            _record.normals,
            _record.uvs,
            _record.indices,
            _record.hasDisplayColor,
            &_record.uvs1,
            /*includePrimId=*/_record.deformable,
            _record.hasDisplayColor ? &_record.displayColors : nullptr);
    }

    HdMeshTopology _topology;
    VtVec3fArray _rawPoints;
    VtVec3fArray _rawNormals;
    VtVec2fArray _rawUvs;
    VtVec2fArray _rawUvs1;
    VtVec3fArray _rawDisplayColors;
    VtVec3iArray _rawTriIndices;
    VtIntArray _rawPrimParams;
    GfMatrix4d _localTransform{1.0};
    MeshRecord _record;
};

// ── HdRadeonBasisCurves (cables, wires, trajectories, fibers -> tube meshes) ─
class HdRadeonBasisCurves final : public HdBasisCurves {
public:
    explicit HdRadeonBasisCurves(SdfPath const& id) : HdBasisCurves(id) {}
    ~HdRadeonBasisCurves() override = default;

    HdDirtyBits GetInitialDirtyBitsMask() const override {
        return HdChangeTracker::Clean
            | HdChangeTracker::DirtyPoints
            | HdChangeTracker::DirtyTopology
            | HdChangeTracker::DirtyTransform
            | HdChangeTracker::DirtyVisibility
            | HdChangeTracker::DirtyMaterialId
            | HdChangeTracker::DirtyPrimvar
            | HdChangeTracker::DirtyWidths
            | HdChangeTracker::DirtyInstancer;
    }

    void Sync(
        HdSceneDelegate* sceneDelegate,
        HdRenderParam* renderParam,
        HdDirtyBits* dirtyBits,
        TfToken const& /*reprToken*/) override {
        auto* param = static_cast<HdRadeonRenderParam*>(renderParam);
        const SdfPath& id = GetId();
        HdDirtyBits bits = *dirtyBits;

        if (bits & HdChangeTracker::DirtyInstancer) {
            _UpdateInstancer(sceneDelegate, dirtyBits);
        }
        HdInstancer::_SyncInstancerAndParents(sceneDelegate->GetRenderIndex(), GetInstancerId());

        if (bits & HdChangeTracker::DirtyVisibility) {
            _UpdateVisibility(sceneDelegate, dirtyBits);
            _record.visible = IsVisible();
        }
        if (bits & HdChangeTracker::DirtyTransform) {
            _localTransform = sceneDelegate->GetTransform(id);
        }
        if (bits & HdChangeTracker::DirtyMaterialId) {
            _record.materialId = sceneDelegate->GetMaterialId(id);
        }

        bool geomChanged = false;
        if (bits & HdChangeTracker::DirtyTopology) {
            _topology = GetBasisCurvesTopology(sceneDelegate);
            geomChanged = true;
        }
        if (bits & HdChangeTracker::DirtyPoints) {
            VtValue val = sceneDelegate->Get(id, HdTokens->points);
            if (val.IsHolding<VtVec3fArray>()) {
                _rawPoints = val.UncheckedGet<VtVec3fArray>();
                geomChanged = true;
            }
        }
        if (bits & (HdChangeTracker::DirtyWidths | HdChangeTracker::DirtyPrimvar)) {
            VtValue wv = sceneDelegate->Get(id, HdTokens->widths);
            if (wv.IsHolding<VtFloatArray>()) {
                _rawWidths = wv.UncheckedGet<VtFloatArray>();
                geomChanged = true;
            }
            VtValue dcv = sceneDelegate->Get(id, HdTokens->displayColor);
            if (dcv.IsHolding<VtVec3fArray>()) {
                _rawDisplayColors = dcv.UncheckedGet<VtVec3fArray>();
                geomChanged = true;
            }
        }

        if (geomChanged) {
            _rebuildTubeGeometry(id);
        }

        _record.transforms.clear();
        if (!GetInstancerId().IsEmpty()) {
            if (auto* inst = dynamic_cast<HdRadeonInstancer*>(
                    sceneDelegate->GetRenderIndex().GetInstancer(GetInstancerId()))) {
                const VtMatrix4dArray instXforms = inst->ComputeInstanceTransforms(id);
                _record.transforms.reserve(instXforms.size());
                for (const GfMatrix4d& ix : instXforms) {
                    _record.transforms.push_back(_localTransform * ix);
                }
            }
        }
        if (_record.transforms.empty()) {
            _record.transforms.push_back(_localTransform);
        }
        _record.primId = GetPrimId();

        if (param) {
            std::lock_guard<std::mutex> lock(param->mutex);
            param->meshes[id] = _record;
            param->sceneVersion.fetch_add(1);
        }
        *dirtyBits = HdChangeTracker::Clean;
    }

    void Finalize(HdRenderParam* renderParam) override {
        auto* param = static_cast<HdRadeonRenderParam*>(renderParam);
        if (param) {
            std::lock_guard<std::mutex> lock(param->mutex);
            param->meshes.erase(GetId());
            param->maybeReclaimTexturesOnEmptySceneLocked();
            param->sceneVersion.fetch_add(1);
        }
    }

protected:
    HdDirtyBits _PropagateDirtyBits(HdDirtyBits bits) const override { return bits; }
    void _InitRepr(TfToken const& /*reprToken*/, HdDirtyBits* /*dirtyBits*/) override {}

private:
    void _rebuildTubeGeometry(const SdfPath& id) {
        _record.positions.clear();
        _record.normals.clear();
        _record.uvs.clear();
        _record.displayColors.clear();
        _record.indices.clear();

        const VtIntArray& counts = _topology.GetCurveVertexCounts();
        if (_rawPoints.size() < 2 || counts.empty()) {
            _record.geometryKey = 0;
            return;
        }

        const bool isCubic = (_topology.GetCurveType() == HdTokens->cubic);
        const bool dcPerVert = (_rawDisplayColors.size() == _rawPoints.size());
        const bool dcPerCurve = (!dcPerVert && _rawDisplayColors.size() == counts.size());
        const bool dcConst = (!_rawDisplayColors.empty() && !dcPerVert && !dcPerCurve);
        const bool wPerVert = (_rawWidths.size() == _rawPoints.size());
        const bool wPerCurve = (!wPerVert && _rawWidths.size() == counts.size());
        const bool wConst = (!_rawWidths.empty() && !wPerVert && !wPerCurve);

        constexpr int kSides = 6;
        constexpr float kTwoPi = 6.28318530718f;
        const bool emitColor = !_rawDisplayColors.empty();

        size_t ptCursor = 0;
        for (size_t cIdx = 0; cIdx < counts.size(); ++cIdx) {
            const int cnt = counts[cIdx];
            if (cnt < 2 || ptCursor + size_t(cnt) > _rawPoints.size()) {
                ptCursor += static_cast<size_t>(std::max(cnt, 0));
                continue;
            }

            // Sample polyline (linear directly, or Catmull-Rom / cubic 3x subdivision)
            std::vector<GfVec3f> spine;
            std::vector<float> radii;
            std::vector<GfVec3f> colors;
            auto widthAt = [&](int localIdx) -> float {
                if (wPerVert) return std::max(_rawWidths[ptCursor + size_t(localIdx)] * 0.5f, 0.0005f);
                if (wPerCurve) return std::max(_rawWidths[cIdx] * 0.5f, 0.0005f);
                if (wConst) return std::max(_rawWidths[0] * 0.5f, 0.0005f);
                return 0.005f;
            };
            auto colorAt = [&](int localIdx) -> GfVec3f {
                if (dcPerVert) return _rawDisplayColors[ptCursor + size_t(localIdx)];
                if (dcPerCurve) return _rawDisplayColors[cIdx];
                if (dcConst) return _rawDisplayColors[0];
                return GfVec3f(0.8f, 0.8f, 0.8f);
            };

            if (isCubic && cnt >= 4) {
                constexpr int kSub = 3;
                for (int i = 0; i < cnt - 1; ++i) {
                    const GfVec3f p0 = _rawPoints[ptCursor + size_t(std::max(i - 1, 0))];
                    const GfVec3f p1 = _rawPoints[ptCursor + size_t(i)];
                    const GfVec3f p2 = _rawPoints[ptCursor + size_t(i + 1)];
                    const GfVec3f p3 = _rawPoints[ptCursor + size_t(std::min(i + 2, cnt - 1))];
                    const float r1 = widthAt(i), r2 = widthAt(i + 1);
                    const GfVec3f c1 = colorAt(i), c2 = colorAt(i + 1);
                    const int sEnd = (i == cnt - 2) ? kSub : (kSub - 1);
                    for (int s = 0; s <= sEnd; ++s) {
                        const float t = float(s) / float(kSub);
                        const float t2 = t * t, t3 = t2 * t;
                        GfVec3f pos = 0.5f * ((2.0f * p1) + (-p0 + p2) * t +
                                              (2.0f * p0 - 5.0f * p1 + 4.0f * p2 - p3) * t2 +
                                              (-p0 + 3.0f * p1 - 3.0f * p2 + p3) * t3);
                        spine.push_back(pos);
                        radii.push_back(r1 + (r2 - r1) * t);
                        colors.push_back(c1 + (c2 - c1) * t);
                    }
                }
            } else {
                spine.reserve(size_t(cnt));
                radii.reserve(size_t(cnt));
                colors.reserve(size_t(cnt));
                for (int i = 0; i < cnt; ++i) {
                    spine.push_back(_rawPoints[ptCursor + size_t(i)]);
                    radii.push_back(widthAt(i));
                    colors.push_back(colorAt(i));
                }
            }
            ptCursor += size_t(cnt);

            const size_t nS = spine.size();
            if (nS < 2) continue;

            // Parallel-transport frame along the curve spine for twist-free circular tubes
            GfVec3f prevT(0.0f, 0.0f, 1.0f);
            GfVec3f frameU(1.0f, 0.0f, 0.0f);
            const uint32_t ringBase = static_cast<uint32_t>(_record.positions.size() / 3);
            for (size_t i = 0; i < nS; ++i) {
                GfVec3f tan = (i == 0) ? (spine[1] - spine[0])
                    : ((i + 1 == nS) ? (spine[nS - 1] - spine[nS - 2]) : (spine[i + 1] - spine[i - 1]));
                if (tan.GetLengthSq() < 1e-12f) tan = prevT;
                else tan.Normalize();

                if (i == 0) {
                    GfVec3f up = (std::abs(tan[2]) < 0.9f) ? GfVec3f(0.0f, 0.0f, 1.0f) : GfVec3f(1.0f, 0.0f, 0.0f);
                    frameU = GfCross(up, tan);
                    if (frameU.GetLengthSq() > 1e-12f) frameU.Normalize();
                    else frameU = GfVec3f(1.0f, 0.0f, 0.0f);
                } else {
                    frameU = frameU - tan * GfDot(frameU, tan);
                    if (frameU.GetLengthSq() > 1e-12f) frameU.Normalize();
                    else {
                        GfVec3f up = (std::abs(tan[2]) < 0.9f) ? GfVec3f(0.0f, 0.0f, 1.0f) : GfVec3f(1.0f, 0.0f, 0.0f);
                        frameU = GfCross(up, tan).GetNormalized();
                    }
                }
                const GfVec3f frameV = GfCross(tan, frameU);
                prevT = tan;

                const float vCoord = float(i) / float(nS - 1);
                for (int k = 0; k < kSides; ++k) {
                    const float ang = kTwoPi * float(k) / float(kSides);
                    const GfVec3f radial = frameU * std::cos(ang) + frameV * std::sin(ang);
                    const GfVec3f pos = spine[i] + radial * radii[i];
                    _record.positions.insert(_record.positions.end(), {pos[0], pos[1], pos[2]});
                    _record.normals.insert(_record.normals.end(), {radial[0], radial[1], radial[2]});
                    _record.uvs.insert(_record.uvs.end(), {float(k) / float(kSides), vCoord});
                    if (emitColor) {
                        _record.displayColors.insert(_record.displayColors.end(), {colors[i][0], colors[i][1], colors[i][2]});
                    }
                }
            }

            for (size_t i = 0; i + 1 < nS; ++i) {
                const uint32_t r0 = ringBase + static_cast<uint32_t>(i) * kSides;
                const uint32_t r1 = r0 + kSides;
                for (int k = 0; k < kSides; ++k) {
                    const uint32_t kn = static_cast<uint32_t>((k + 1) % kSides);
                    _record.indices.insert(_record.indices.end(), {r0 + uint32_t(k), r1 + uint32_t(k), r1 + kn});
                    _record.indices.insert(_record.indices.end(), {r0 + uint32_t(k), r1 + kn, r0 + kn});
                }
            }
        }

        _record.geometryKey = computeGeometryHash(
            id.GetString(), _record.positions, _record.normals, _record.uvs, _record.indices, !_record.displayColors.empty());
    }

    HdBasisCurvesTopology _topology;
    VtVec3fArray _rawPoints;
    VtFloatArray _rawWidths;
    VtVec3fArray _rawDisplayColors;
    GfMatrix4d _localTransform{1.0};
    MeshRecord _record;
};

// ── HdRadeonPoints (point clouds, LiDAR / MPM / PBD particles -> octahedra) ──
class HdRadeonPoints final : public HdPoints {
public:
    explicit HdRadeonPoints(SdfPath const& id) : HdPoints(id) {}
    ~HdRadeonPoints() override = default;

    HdDirtyBits GetInitialDirtyBitsMask() const override {
        return HdChangeTracker::Clean
            | HdChangeTracker::DirtyPoints
            | HdChangeTracker::DirtyTransform
            | HdChangeTracker::DirtyVisibility
            | HdChangeTracker::DirtyMaterialId
            | HdChangeTracker::DirtyPrimvar
            | HdChangeTracker::DirtyWidths
            | HdChangeTracker::DirtyInstancer;
    }

    void Sync(
        HdSceneDelegate* sceneDelegate,
        HdRenderParam* renderParam,
        HdDirtyBits* dirtyBits,
        TfToken const& /*reprToken*/) override {
        auto* param = static_cast<HdRadeonRenderParam*>(renderParam);
        const SdfPath& id = GetId();
        HdDirtyBits bits = *dirtyBits;

        if (bits & HdChangeTracker::DirtyInstancer) {
            _UpdateInstancer(sceneDelegate, dirtyBits);
        }
        HdInstancer::_SyncInstancerAndParents(sceneDelegate->GetRenderIndex(), GetInstancerId());

        if (bits & HdChangeTracker::DirtyVisibility) {
            _UpdateVisibility(sceneDelegate, dirtyBits);
            _record.visible = IsVisible();
        }
        if (bits & HdChangeTracker::DirtyTransform) {
            _localTransform = sceneDelegate->GetTransform(id);
        }
        if (bits & HdChangeTracker::DirtyMaterialId) {
            _record.materialId = sceneDelegate->GetMaterialId(id);
        }

        bool geomChanged = false;
        if (bits & HdChangeTracker::DirtyPoints) {
            VtValue val = sceneDelegate->Get(id, HdTokens->points);
            if (val.IsHolding<VtVec3fArray>()) {
                _rawPoints = val.UncheckedGet<VtVec3fArray>();
                geomChanged = true;
            }
        }
        if (bits & (HdChangeTracker::DirtyWidths | HdChangeTracker::DirtyPrimvar)) {
            VtValue wv = sceneDelegate->Get(id, HdTokens->widths);
            if (wv.IsHolding<VtFloatArray>()) {
                _rawWidths = wv.UncheckedGet<VtFloatArray>();
                geomChanged = true;
            }
            VtValue dcv = sceneDelegate->Get(id, HdTokens->displayColor);
            if (dcv.IsHolding<VtVec3fArray>()) {
                _rawDisplayColors = dcv.UncheckedGet<VtVec3fArray>();
                geomChanged = true;
            }
        }

        if (geomChanged) {
            _rebuildPointGeometry(id);
        }

        _record.transforms.clear();
        if (!GetInstancerId().IsEmpty()) {
            if (auto* inst = dynamic_cast<HdRadeonInstancer*>(
                    sceneDelegate->GetRenderIndex().GetInstancer(GetInstancerId()))) {
                const VtMatrix4dArray instXforms = inst->ComputeInstanceTransforms(id);
                _record.transforms.reserve(instXforms.size());
                for (const GfMatrix4d& ix : instXforms) {
                    _record.transforms.push_back(_localTransform * ix);
                }
            }
        }
        if (_record.transforms.empty()) {
            _record.transforms.push_back(_localTransform);
        }
        _record.primId = GetPrimId();

        if (param) {
            std::lock_guard<std::mutex> lock(param->mutex);
            param->meshes[id] = _record;
            param->sceneVersion.fetch_add(1);
        }
        *dirtyBits = HdChangeTracker::Clean;
    }

    void Finalize(HdRenderParam* renderParam) override {
        auto* param = static_cast<HdRadeonRenderParam*>(renderParam);
        if (param) {
            std::lock_guard<std::mutex> lock(param->mutex);
            param->meshes.erase(GetId());
            param->maybeReclaimTexturesOnEmptySceneLocked();
            param->sceneVersion.fetch_add(1);
        }
    }

protected:
    HdDirtyBits _PropagateDirtyBits(HdDirtyBits bits) const override { return bits; }
    void _InitRepr(TfToken const& /*reprToken*/, HdDirtyBits* /*dirtyBits*/) override {}

private:
    void _rebuildPointGeometry(const SdfPath& id) {
        _record.positions.clear();
        _record.normals.clear();
        _record.uvs.clear();
        _record.displayColors.clear();
        _record.indices.clear();

        constexpr size_t kMaxPoints = 250000u;
        const size_t nPts = std::min(_rawPoints.size(), kMaxPoints);
        if (nPts == 0) {
            _record.geometryKey = 0;
            return;
        }

        static constexpr float kOctPos[6][3] = {
            { 1.0f,  0.0f,  0.0f}, {-1.0f,  0.0f,  0.0f},
            { 0.0f,  1.0f,  0.0f}, { 0.0f, -1.0f,  0.0f},
            { 0.0f,  0.0f,  1.0f}, { 0.0f,  0.0f, -1.0f},
        };
        static constexpr uint32_t kOctIdx[24] = {
            4, 0, 2,  4, 2, 1,  4, 1, 3,  4, 3, 0,
            5, 2, 0,  5, 1, 2,  5, 3, 1,  5, 0, 3,
        };

        const bool wPerPt = (_rawWidths.size() >= nPts);
        const bool wConst = (!_rawWidths.empty() && !wPerPt);
        const bool dcPerPt = (_rawDisplayColors.size() >= nPts);
        const bool dcConst = (!_rawDisplayColors.empty() && !dcPerPt);
        const bool emitColor = !_rawDisplayColors.empty();

        _record.positions.reserve(nPts * 18u);
        _record.normals.reserve(nPts * 18u);
        _record.uvs.reserve(nPts * 12u);
        _record.indices.reserve(nPts * 24u);
        if (emitColor) _record.displayColors.reserve(nPts * 18u);

        for (size_t i = 0; i < nPts; ++i) {
            const GfVec3f& c = _rawPoints[i];
            const float rad = wPerPt ? std::max(_rawWidths[i] * 0.5f, 0.001f)
                : (wConst ? std::max(_rawWidths[0] * 0.5f, 0.001f) : 0.01f);
            const GfVec3f col = dcPerPt ? _rawDisplayColors[i]
                : (dcConst ? _rawDisplayColors[0] : GfVec3f(0.8f, 0.8f, 0.8f));
            const uint32_t vBase = static_cast<uint32_t>(i * 6u);
            for (int v = 0; v < 6; ++v) {
                _record.positions.insert(_record.positions.end(), {
                    c[0] + kOctPos[v][0] * rad,
                    c[1] + kOctPos[v][1] * rad,
                    c[2] + kOctPos[v][2] * rad,
                });
                _record.normals.insert(_record.normals.end(), {kOctPos[v][0], kOctPos[v][1], kOctPos[v][2]});
                _record.uvs.insert(_record.uvs.end(), {0.5f, 0.5f});
                if (emitColor) {
                    _record.displayColors.insert(_record.displayColors.end(), {col[0], col[1], col[2]});
                }
            }
            for (int k = 0; k < 24; ++k) {
                _record.indices.push_back(vBase + kOctIdx[k]);
            }
        }

        _record.geometryKey = computeGeometryHash(
            id.GetString(), _record.positions, _record.normals, _record.uvs, _record.indices, !_record.displayColors.empty());
    }

    VtVec3fArray _rawPoints;
    VtFloatArray _rawWidths;
    VtVec3fArray _rawDisplayColors;
    GfMatrix4d _localTransform{1.0};
    MeshRecord _record;
};

// ── HdRadeonMaterial ─────────────────────────────────────────────────────────
class HdRadeonMaterial final : public HdMaterial {
public:
    explicit HdRadeonMaterial(SdfPath const& id) : HdMaterial(id) {}
    ~HdRadeonMaterial() override = default;

    HdDirtyBits GetInitialDirtyBitsMask() const override { return AllDirty; }

    void Sync(
        HdSceneDelegate* sceneDelegate,
        HdRenderParam* renderParam,
        HdDirtyBits* dirtyBits) override {
        auto* param = static_cast<HdRadeonRenderParam*>(renderParam);
        const SdfPath& id = GetId();

        if (*dirtyBits & (DirtyResource | DirtyParams | DirtySurface)) {
            radeon_pt::GpuMaterialData mat{};
            bool authoredDiffuse = false;
            std::string albedoTexPath;
            std::string normalTexPath;
            std::string roughnessTexPath;
            std::string metallicTexPath;
            std::string opacityTexPath;
            std::array<Affine2, 5> slotXforms{};
            std::array<bool, 5> slotUseOmni{false, false, false, false, false};
            std::array<uint32_t, 7> slotUvSet{0u, 0u, 0u, 0u, 0u, 0u, 0u};

            float scalarOpacity = 1.0f;
            bool hasScalarOpacity = false;
            float previewOpacityThreshold = 0.0f;
            bool hasExplicitTransmission = false;
            bool isGlassShader = false;

            float omniScale[2] = {1.0f, 1.0f};
            float omniTranslate[2] = {0.0f, 0.0f};
            float omniRotateDeg = 0.0f;
            bool omniXformSet = false;
            bool hasOmniEnableOpacity = false;
            bool omniEnableOpacity = false;
            bool omniEnableOpacityTex = false;
            float omniOpacityConst = 1.0f;
            float omniOpacityThreshold = 0.0f;
            uint32_t omniMonoMode = 1u; // OmniPBR default: mono_average
            bool isOmniShader = false;
            bool projectUvw = false;
            bool worldOrObject = false;
            bool hasEnableEmission = false;
            bool enableEmission = false;
            bool hasEmissionWeight = false;
            float emissionWeight = 1.0f;
            bool diffuseFromOmniConstant = false;
            bool hasOrmEnable = false;
            bool ormEnable = false;
            bool hasRoughMin = false;
            bool hasRoughMax = false;
            float roughMinVal = 0.0f;
            float roughMaxVal = 1.0f;
            std::string ormTexPath;
            std::string emissiveTexPath;
            std::string aoTexPath;
            float aoStrength = 1.0f;
            int aoChannel = 0; // .r (ORM & grayscale compatible)
            float diffuseTint[3] = {1.0f, 1.0f, 1.0f};
            bool hasDiffuseTint = false;
            float albedoBrightness = 1.0f;
            float albedoAdd = 0.0f;
            float albedoDesaturation = 0.0f;
            float roughTexInfluence = 1.0f;
            float metalTexInfluence = 1.0f;
            float bumpFactor = 1.0f;
            bool flipTangentU = false;
            bool flipTangentV = false;
            bool thinWalled = false;
            int roughChannel = 1; // .g (ORM & grayscale compatible)
            int metalChannel = 2; // .b (ORM & grayscale compatible)

            // Advanced MDL / OmniSurface / MaterialX BSDF state
            float baseWeight = 1.0f;
            bool hasEnableCoat = false;
            bool enableCoat = true;
            float coatRoughness = 0.04f;
            float coatColor[3] = {1.0f, 1.0f, 1.0f};
            float coatIor = 1.5f;
            float anisotropy = 0.0f;
            float anisoRotationRad = 0.0f;
            bool hasEnableSss = false;
            bool enableSss = true;
            float sssWeight = 0.0f;
            float sssColor[3] = {1.0f, 1.0f, 1.0f};
            bool hasSssColor = false;
            float sssRadius = 0.05f;
            float sssAnisotropy = 0.0f;
            float sheenWeight = 0.0f;
            float sheenColor[3] = {1.0f, 1.0f, 1.0f};
            float sheenRoughness = 0.5f;

            auto extractVec3 = [](const VtValue& v, float dst[3]) -> bool {
                if (v.IsHolding<GfVec3f>()) {
                    const auto c = v.UncheckedGet<GfVec3f>();
                    dst[0] = c[0]; dst[1] = c[1]; dst[2] = c[2];
                    return true;
                }
                if (v.IsHolding<GfVec3d>()) {
                    const auto c = v.UncheckedGet<GfVec3d>();
                    dst[0] = float(c[0]); dst[1] = float(c[1]); dst[2] = float(c[2]);
                    return true;
                }
                if (v.IsHolding<GfVec4f>()) {
                    const auto c = v.UncheckedGet<GfVec4f>();
                    dst[0] = c[0]; dst[1] = c[1]; dst[2] = c[2];
                    return true;
                }
                if (v.IsHolding<GfVec4d>()) {
                    const auto c = v.UncheckedGet<GfVec4d>();
                    dst[0] = float(c[0]); dst[1] = float(c[1]); dst[2] = float(c[2]);
                    return true;
                }
                return false;
            };
            auto extractVec2 = [](const VtValue& v, float dst[2]) -> bool {
                if (v.IsHolding<GfVec2f>()) {
                    const auto c = v.UncheckedGet<GfVec2f>();
                    dst[0] = c[0]; dst[1] = c[1];
                    return true;
                }
                if (v.IsHolding<GfVec2d>()) {
                    const auto c = v.UncheckedGet<GfVec2d>();
                    dst[0] = float(c[0]); dst[1] = float(c[1]);
                    return true;
                }
                if (v.IsHolding<GfVec4f>()) {
                    const auto c = v.UncheckedGet<GfVec4f>();
                    dst[0] = c[0]; dst[1] = c[1];
                    return true;
                }
                if (v.IsHolding<GfVec4d>()) {
                    const auto c = v.UncheckedGet<GfVec4d>();
                    dst[0] = float(c[0]); dst[1] = float(c[1]);
                    return true;
                }
                return false;
            };
            auto extractFloat = [](const VtValue& v, float& dst) -> bool {
                if (v.IsHolding<float>()) { dst = v.UncheckedGet<float>(); return true; }
                if (v.IsHolding<double>()) { dst = float(v.UncheckedGet<double>()); return true; }
                if (v.IsHolding<int>()) { dst = float(v.UncheckedGet<int>()); return true; }
                return false;
            };
            auto extractBool = [](const VtValue& v, bool& dst) -> bool {
                if (v.IsHolding<bool>()) { dst = v.UncheckedGet<bool>(); return true; }
                if (v.IsHolding<int>()) { dst = (v.UncheckedGet<int>() != 0); return true; }
                return false;
            };
            auto parseMonoMode = [&](const VtValue& pVal) {
                if (pVal.IsHolding<int>()) {
                    omniMonoMode = static_cast<uint32_t>(std::clamp(pVal.UncheckedGet<int>(), 0, 3));
                } else {
                    std::string ms;
                    if (pVal.IsHolding<TfToken>()) ms = pVal.UncheckedGet<TfToken>().GetString();
                    else if (pVal.IsHolding<std::string>()) ms = pVal.UncheckedGet<std::string>();
                    if (ms.find("alpha") != std::string::npos) omniMonoMode = 0u;
                    else if (ms.find("average") != std::string::npos) omniMonoMode = 1u;
                    else if (ms.find("luminance") != std::string::npos) omniMonoMode = 2u;
                    else if (ms.find("maximum") != std::string::npos) omniMonoMode = 3u;
                }
            };
            auto applyMdlDefaults = [&](const MdlParsedDefaults& mdlDef) {
                if (mdlDef.isOmniShader) isOmniShader = true;
                if (mdlDef.isGlass) {
                    isGlassShader = true;
                    mat.roughnessIorTrans[0] = 0.02f;
                    mat.roughnessIorTrans[1] = 1.52f;
                    mat.roughnessIorTrans[2] = 1.0f;
                }
                if (mdlDef.opacityMode >= 0) {
                    omniMonoMode = static_cast<uint32_t>(std::clamp(mdlDef.opacityMode, 0, 3));
                }
                if (!mdlDef.valid) return;
                for (const auto& [k, p] : mdlDef.textures) {
                    if (p.empty()) continue;
                    if (k == "diffuse_texture" || k == "albedo_texture" || k == "base_color_texture" ||
                        k == "diffuse_reflection_color_image" || k == "AlbedoTexture" ||
                        k == "BaseColor" || k == "BaseColor_Texture" ||
                        k == "BaseColor_Box" || k == "BaseColor_Plastic" ||
                        k == "Text" || k == "TextureSelection") {
                        if (albedoTexPath.empty()) { albedoTexPath = p; slotUseOmni[0] = true; }
                    } else if (k == "normalmap_texture" || k == "normal_map_texture" ||
                               k == "normal_texture" || k == "bump_texture" ||
                               k == "geometry_normal_image" || k == "MainNormalInput" ||
                               k == "Normal" || k == "NormalMap_Box") {
                        if (normalTexPath.empty()) { normalTexPath = p; slotUseOmni[1] = true; }
                    } else if (k == "reflectionroughness_texture" || k == "roughness_texture" ||
                               k == "specular_reflection_roughness_image") {
                        if (roughnessTexPath.empty()) { roughnessTexPath = p; slotUseOmni[2] = true; roughChannel = 1; }
                    } else if (k == "metallic_texture" || k == "metalness_image") {
                        if (metallicTexPath.empty()) { metallicTexPath = p; slotUseOmni[3] = true; metalChannel = 2; }
                    } else if (k == "ORM_texture" || k == "orm_texture" ||
                               k == "MergeMapInput" || k == "AO_R_Rough_G_Metallic_B_" ||
                               k == "MultiMap_Box" || k == "MultiMap_Plastic") {
                        if (ormTexPath.empty()) { ormTexPath = p; }
                    } else if (k == "opacity_texture" || k == "cutout_opacity_texture" ||
                               k == "geometry_opacity_image") {
                        if (opacityTexPath.empty()) { opacityTexPath = p; slotUseOmni[4] = true; }
                    } else if (k == "emissive_mask_texture" || k == "emissive_color_texture" ||
                               k == "emission_color_texture" || k == "emission_color_image" ||
                               k == "emissive_texture" || k == "Emission") {
                        if (emissiveTexPath.empty()) { emissiveTexPath = p; }
                    } else if (k == "ao_texture" || k == "ambient_occlusion_texture" ||
                               k == "occlusion_texture") {
                        if (aoTexPath.empty()) { aoTexPath = p; aoChannel = 0; }
                    }
                }
                for (const auto& [k, c] : mdlDef.colors) {
                    if (k == "diffuse_color_constant" || k == "diffuse_reflection_color" ||
                        k == "base_color" || k == "ColorAlbedo" || k == "metal_color") {
                        mat.albedoMetallic[0] = c[0];
                        mat.albedoMetallic[1] = c[1];
                        mat.albedoMetallic[2] = c[2];
                        authoredDiffuse = true;
                        if (k == "diffuse_color_constant" || k == "diffuse_reflection_color" || k == "ColorAlbedo") {
                            diffuseFromOmniConstant = true;
                        }
                    } else if (k == "diffuse_tint" || k == "BaseColor_Tint" ||
                               k == "BaseColorBox_Tint" || k == "BaseColorPlastic_Tint") {
                        diffuseTint[0] = c[0]; diffuseTint[1] = c[1]; diffuseTint[2] = c[2];
                        hasDiffuseTint = true;
                    } else if (k == "glass_color" || k == "absorption_color" || k == "transmission_color") {
                        mat.glassTintPad[0] = c[0]; mat.glassTintPad[1] = c[1]; mat.glassTintPad[2] = c[2];
                        if (k != "transmission_color") {
                            mat.roughnessIorTrans[2] = 1.0f;
                            hasExplicitTransmission = true;
                        }
                    } else if (k == "emissive_color" || k == "emission_color" || k == "EmissiveColor") {
                        mat.emissiveStrength[0] = c[0];
                        mat.emissiveStrength[1] = c[1];
                        mat.emissiveStrength[2] = c[2];
                        if (k == "EmissiveColor" && mat.emissiveStrength[3] <= 0.0f) {
                            mat.emissiveStrength[3] = 1.0f;
                        }
                    }
                }
                for (const auto& [k, v2] : mdlDef.vec2s) {
                    if (k == "texture_scale" || k == "MainTiling") {
                        omniScale[0] = v2[0]; omniScale[1] = v2[1]; omniXformSet = true;
                    } else if (k == "texture_translate") {
                        omniTranslate[0] = v2[0]; omniTranslate[1] = v2[1]; omniXformSet = true;
                    }
                }
                for (const auto& [k, b] : mdlDef.bools) {
                    if (k == "enable_ORM_texture" || k == "enable_orm_texture") {
                        ormEnable = b; hasOrmEnable = true;
                    } else if (k == "enable_opacity") {
                        omniEnableOpacity = b; hasOmniEnableOpacity = true;
                    } else if (k == "enable_opacity_texture") {
                        omniEnableOpacityTex = b;
                    } else if (k == "enable_emission") {
                        enableEmission = b; hasEnableEmission = true;
                    } else if (k == "project_uvw") {
                        projectUvw = b;
                    } else if (k == "world_or_object") {
                        worldOrObject = b;
                    } else if (k == "flip_tangent_u") {
                        flipTangentU = b;
                    } else if (k == "flip_tangent_v") {
                        flipTangentV = b;
                    } else if (k == "thin_walled" || k == "geometry_thin_walled") {
                        thinWalled = b;
                    }
                }
                for (const auto& [k, fv] : mdlDef.floats) {
                    if (k == "reflection_roughness_constant" || k == "roughness" || k == "Roughness" ||
                        k == "frosting_roughness" || k == "specular_reflection_roughness") {
                        mat.roughnessIorTrans[0] = fv;
                    } else if (k == "metallic_constant" || k == "metallic" || k == "Metallic" || k == "metalness") {
                        mat.albedoMetallic[3] = fv;
                    } else if (k == "ior" || k == "glass_ior" || k == "specular_reflection_ior") {
                        mat.roughnessIorTrans[1] = fv;
                    } else if (k == "albedo_brightness") {
                        albedoBrightness = fv;
                    } else if (k == "albedo_add") {
                        albedoAdd = fv;
                    } else if (k == "albedo_desaturation" || k == "Desaturation") {
                        albedoDesaturation = fv;
                    } else if (k == "reflection_roughness_texture_influence" || k == "roughness_texture_influence") {
                        roughTexInfluence = fv;
                    } else if (k == "metallic_texture_influence") {
                        metalTexInfluence = fv;
                    } else if (k == "RoughnessMin") {
                        roughMinVal = fv; hasRoughMin = true;
                    } else if (k == "RoughnessMax") {
                        roughMaxVal = fv; hasRoughMax = true;
                    } else if (k == "U_Tiling") {
                        omniScale[0] = fv; omniXformSet = true;
                    } else if (k == "V_Tiling") {
                        omniScale[1] = fv; omniXformSet = true;
                    } else if (k == "MainTiling") {
                        omniScale[0] = fv; omniScale[1] = fv; omniXformSet = true;
                    } else if (k == "bump_factor" || k == "normal_map_strength") {
                        bumpFactor = fv;
                    } else if (k == "texture_rotate") {
                        omniRotateDeg = fv; omniXformSet = true;
                    } else if (k == "opacity_constant" || k == "cutout_opacity") {
                        omniOpacityConst = fv;
                    } else if (k == "opacity_threshold") {
                        omniOpacityThreshold = fv;
                    } else if (k == "emissive_intensity" || k == "emission_intensity" || k == "EmissiveStrength") {
                        mat.emissiveStrength[3] = fv;
                    } else if (k == "ao_to_diffuse" || k == "ao_influence") {
                        aoStrength = fv;
                    }
                }
            };
            auto applyShaderParam = [&](const std::string& k, const VtValue& pVal, const std::string& anchorUri) {
                auto resolvePathVal = [&]() -> std::string {
                    std::string p = extractAssetPathString(pVal);
                    if (!p.empty() && !anchorUri.empty() && p.find("://") == std::string::npos && p[0] != '/') {
                        p = resolveRelativeAssetUri(p, anchorUri);
                    }
                    return p;
                };
                if (k == "diffuse_texture" || k == "albedo_texture" || k == "base_color_texture" ||
                    k == "diffuse_reflection_color_image" || k == "AlbedoTexture" ||
                    k == "BaseColor_Texture" || k == "BaseColor_Box" || k == "BaseColor_Plastic" ||
                    k == "Text" || k == "TextureSelection") {
                    const std::string p = resolvePathVal();
                    if (!p.empty()) { albedoTexPath = p; slotUseOmni[0] = true; }
                } else if (k == "BaseColor") {
                    const std::string p = resolvePathVal();
                    if (!p.empty()) {
                        albedoTexPath = p; slotUseOmni[0] = true;
                    } else if (extractVec3(pVal, mat.albedoMetallic)) {
                        authoredDiffuse = true;
                    }
                } else if (k == "normalmap_texture" || k == "normal_map_texture" ||
                           k == "normal_texture" || k == "bump_texture" ||
                           k == "geometry_normal_image" || k == "MainNormalInput" ||
                           k == "Normal" || k == "NormalMap_Box") {
                    const std::string p = resolvePathVal();
                    if (!p.empty()) { normalTexPath = p; slotUseOmni[1] = true; }
                } else if (k == "detail_normalmap_texture") {
                    const std::string p = resolvePathVal();
                    if (!p.empty() && normalTexPath.empty()) { normalTexPath = p; slotUseOmni[1] = true; }
                } else if (k == "reflectionroughness_texture" || k == "roughness_texture" ||
                           k == "specular_reflection_roughness_image") {
                    const std::string p = resolvePathVal();
                    if (!p.empty()) { roughnessTexPath = p; slotUseOmni[2] = true; roughChannel = 1; }
                } else if (k == "metallic_texture" || k == "metalness_image") {
                    const std::string p = resolvePathVal();
                    if (!p.empty()) { metallicTexPath = p; slotUseOmni[3] = true; metalChannel = 2; }
                } else if (k == "ORM_texture" || k == "orm_texture" ||
                           k == "MergeMapInput" || k == "AO_R_Rough_G_Metallic_B_" ||
                           k == "MultiMap_Box" || k == "MultiMap_Plastic") {
                    const std::string p = resolvePathVal();
                    if (!p.empty()) {
                        ormTexPath = p;
                        if (k == "MergeMapInput" || k == "AO_R_Rough_G_Metallic_B_" ||
                            k == "MultiMap_Box" || k == "MultiMap_Plastic") {
                            if (!hasOrmEnable) { ormEnable = true; hasOrmEnable = true; }
                        }
                    }
                } else if (k == "enable_ORM_texture" || k == "enable_orm_texture") {
                    if (extractBool(pVal, ormEnable)) hasOrmEnable = true;
                } else if (k == "opacity_texture" || k == "cutout_opacity_texture" ||
                           k == "geometry_opacity_image") {
                    const std::string p = resolvePathVal();
                    if (!p.empty()) { opacityTexPath = p; slotUseOmni[4] = true; }
                } else if (k == "emissive_mask_texture" || k == "emissive_color_texture" ||
                           k == "emission_color_texture" || k == "emission_color_image" ||
                           k == "emissive_texture" || k == "Emission") {
                    const std::string p = resolvePathVal();
                    if (!p.empty()) { emissiveTexPath = p; }
                } else if (k == "ao_texture" || k == "ambient_occlusion_texture" ||
                           k == "occlusion_texture") {
                    const std::string p = resolvePathVal();
                    if (!p.empty()) { aoTexPath = p; aoChannel = 0; }
                } else if (k == "ao_to_diffuse" || k == "ao_influence" || k == "occlusion_strength") {
                    extractFloat(pVal, aoStrength);
                } else if (k == "texture_scale") {
                    if (extractVec2(pVal, omniScale)) omniXformSet = true;
                } else if (k == "U_Tiling") {
                    if (extractFloat(pVal, omniScale[0])) omniXformSet = true;
                } else if (k == "V_Tiling") {
                    if (extractFloat(pVal, omniScale[1])) omniXformSet = true;
                } else if (k == "MainTiling") {
                    float t = 1.0f;
                    if (extractVec2(pVal, omniScale)) {
                        omniXformSet = true;
                    } else if (extractFloat(pVal, t)) {
                        omniScale[0] = t; omniScale[1] = t; omniXformSet = true;
                    }
                } else if (k == "texture_translate") {
                    if (extractVec2(pVal, omniTranslate)) omniXformSet = true;
                } else if (k == "texture_rotate") {
                    if (extractFloat(pVal, omniRotateDeg)) omniXformSet = true;
                } else if (k == "project_uvw") {
                    extractBool(pVal, projectUvw);
                } else if (k == "world_or_object") {
                    extractBool(pVal, worldOrObject);
                } else if (k == "enable_opacity") {
                    if (extractBool(pVal, omniEnableOpacity)) hasOmniEnableOpacity = true;
                } else if (k == "enable_opacity_texture") {
                    extractBool(pVal, omniEnableOpacityTex);
                } else if (k == "opacity_constant" || k == "cutout_opacity" || k == "geometry_opacity") {
                    extractFloat(pVal, omniOpacityConst);
                } else if (k == "opacity_threshold" || k == "geometry_opacity_threshold") {
                    extractFloat(pVal, omniOpacityThreshold);
                } else if (k == "opacity_mode" || k == "cutout_opacity_mono_source") {
                    parseMonoMode(pVal);
                } else if (k == "diffuseColor" || k == "diffuse_color_constant" ||
                           k == "base_color" || k == "albedo" || k == "color" ||
                           k == "diffuse_reflection_color" || k == "ColorAlbedo" || k == "metal_color") {
                    if (extractVec3(pVal, mat.albedoMetallic)) {
                        authoredDiffuse = true;
                        if (k == "diffuse_color_constant" || k == "diffuse_reflection_color" || k == "ColorAlbedo") {
                            diffuseFromOmniConstant = true;
                        }
                    }
                } else if (k == "diffuse_tint" || k == "BaseColor_Tint" ||
                           k == "BaseColorBox_Tint" || k == "BaseColorPlastic_Tint") {
                    if (extractVec3(pVal, diffuseTint)) hasDiffuseTint = true;
                } else if (k == "albedo_brightness") {
                    extractFloat(pVal, albedoBrightness);
                } else if (k == "albedo_add") {
                    extractFloat(pVal, albedoAdd);
                } else if (k == "albedo_desaturation" || k == "Desaturation") {
                    extractFloat(pVal, albedoDesaturation);
                } else if (k == "reflection_roughness_texture_influence" || k == "roughness_texture_influence") {
                    extractFloat(pVal, roughTexInfluence);
                } else if (k == "metallic_texture_influence") {
                    extractFloat(pVal, metalTexInfluence);
                } else if (k == "RoughnessMin") {
                    if (extractFloat(pVal, roughMinVal)) hasRoughMin = true;
                } else if (k == "RoughnessMax") {
                    if (extractFloat(pVal, roughMaxVal)) hasRoughMax = true;
                } else if (k == "bump_factor" || k == "normal_map_strength" ||
                           k == "geometry_normal_strength" || k == "MainNormalStrenght" ||
                           k == "MainNormalStrength") {
                    float ns[3] = {1.0f, 1.0f, 1.0f};
                    if (extractFloat(pVal, bumpFactor)) {
                        // scalar strength
                    } else if (extractVec3(pVal, ns)) {
                        bumpFactor = std::max(0.0f, 0.5f * (ns[0] + ns[1]));
                    }
                } else if (k == "flip_tangent_u") {
                    extractBool(pVal, flipTangentU);
                } else if (k == "flip_tangent_v") {
                    extractBool(pVal, flipTangentV);
                } else if (k == "thin_walled" || k == "geometry_thin_walled") {
                    extractBool(pVal, thinWalled);
                } else if (k == "glass_color" || k == "absorption_color" || k == "transmission_color") {
                    extractVec3(pVal, mat.glassTintPad);
                    if (k != "transmission_color") {
                        mat.roughnessIorTrans[2] = 1.0f;
                        hasExplicitTransmission = true;
                    }
                } else if (k == "base" || k == "base_weight") {
                    extractFloat(pVal, baseWeight);
                } else if (k == "metallic" || k == "Metallic" || k == "metallic_constant" ||
                           k == "metalness" || k == "base_metalness") {
                    extractFloat(pVal, mat.albedoMetallic[3]);
                } else if (k == "roughness" || k == "Roughness" || k == "reflection_roughness_constant" ||
                           k == "frosting_roughness" || k == "specular_reflection_roughness" ||
                           k == "specular_roughness") {
                    extractFloat(pVal, mat.roughnessIorTrans[0]);
                } else if (k == "ior" || k == "glass_ior" || k == "specular_reflection_ior" ||
                           k == "specular_IOR" || k == "specular_ior") {
                    extractFloat(pVal, mat.roughnessIorTrans[1]);
                } else if (k == "transmission" || k == "specular_transmission" ||
                           k == "transmission_weight") {
                    if (extractFloat(pVal, mat.roughnessIorTrans[2])) {
                        hasExplicitTransmission = true;
                    }
                } else if (k == "opacity") {
                    if (extractFloat(pVal, scalarOpacity)) {
                        hasScalarOpacity = true;
                        mat.opacityConst = scalarOpacity;
                    }
                } else if (k == "opacityThreshold") {
                    extractFloat(pVal, previewOpacityThreshold);
                } else if (k == "enable_coat" || k == "enable_clearcoat") {
                    if (extractBool(pVal, enableCoat)) hasEnableCoat = true;
                } else if (k == "clearcoat" || k == "coat_weight" || k == "coat") {
                    extractFloat(pVal, mat.roughnessIorTrans[3]);
                } else if (k == "clearcoatRoughness" || k == "coat_roughness" ||
                           k == "clearcoat_roughness") {
                    extractFloat(pVal, coatRoughness);
                } else if (k == "coat_color" || k == "clearcoat_color" || k == "coat_tint") {
                    extractVec3(pVal, coatColor);
                } else if (k == "coat_ior" || k == "coat_IOR" || k == "clearcoat_ior") {
                    extractFloat(pVal, coatIor);
                } else if (k == "anisotropy" || k == "specular_reflection_anisotropy" ||
                           k == "specular_anisotropy" || k == "specular_roughness_anisotropy" ||
                           k == "anisotropy_level") {
                    extractFloat(pVal, anisotropy);
                } else if (k == "anisotropy_rotation" || k == "specular_reflection_anisotropy_rotation" ||
                           k == "specular_rotation" || k == "specular_roughness_anisotropy_rotation") {
                    float rotVal = 0.0f;
                    if (extractFloat(pVal, rotVal)) {
                        constexpr float kPi = 3.14159265358979323846f;
                        // OmniSurface / MaterialX standard_surface encode rotation in [0..1] turns;
                        // values > 1 are interpreted as degrees.
                        anisoRotationRad = (std::fabs(rotVal) <= 1.0f)
                            ? (rotVal * 2.0f * kPi)
                            : (rotVal * (kPi / 180.0f));
                    }
                } else if (k == "enable_subsurface") {
                    if (extractBool(pVal, enableSss)) hasEnableSss = true;
                } else if (k == "subsurface" || k == "subsurface_weight") {
                    extractFloat(pVal, sssWeight);
                } else if (k == "subsurface_color" || k == "subsurface_scattering_color" ||
                           k == "subsurface_transmission_color") {
                    if (extractVec3(pVal, sssColor)) hasSssColor = true;
                } else if (k == "subsurface_radius" || k == "subsurface_scale") {
                    float rVec[3] = {0.0f, 0.0f, 0.0f};
                    float rScalar = 0.0f;
                    if (extractVec3(pVal, rVec)) {
                        sssRadius = (rVec[0] + rVec[1] + rVec[2]) / 3.0f;
                    } else if (extractFloat(pVal, rScalar)) {
                        sssRadius = rScalar;
                    }
                } else if (k == "subsurface_anisotropy" || k == "subsurface_scattering_anisotropy" ||
                           k == "subsurface_scatter_anisotropy") {
                    extractFloat(pVal, sssAnisotropy);
                } else if (k == "sheen" || k == "sheen_weight" || k == "fuzz_weight") {
                    extractFloat(pVal, sheenWeight);
                } else if (k == "sheen_color" || k == "fuzz_color") {
                    extractVec3(pVal, sheenColor);
                } else if (k == "sheen_roughness" || k == "fuzz_roughness") {
                    extractFloat(pVal, sheenRoughness);
                } else if (k == "enable_emission") {
                    if (extractBool(pVal, enableEmission)) hasEnableEmission = true;
                } else if (k == "emission_weight" || k == "emission") {
                    if (extractFloat(pVal, emissionWeight)) hasEmissionWeight = true;
                } else if (k == "emissiveColor" || k == "emissive_color" ||
                           k == "emission_color" || k == "EmissiveColor") {
                    if (extractVec3(pVal, mat.emissiveStrength)) {
                        if (mat.emissiveStrength[3] <= 0.0f &&
                            (mat.emissiveStrength[0] + mat.emissiveStrength[1] + mat.emissiveStrength[2]) > 1e-4f) {
                            mat.emissiveStrength[3] = 1.0f;
                        }
                    }
                } else if (k == "emissive_intensity" || k == "emission_intensity" ||
                           k == "emission_luminance" || k == "EmissiveStrength") {
                    extractFloat(pVal, mat.emissiveStrength[3]);
                }
            };

            VtValue val = sceneDelegate->GetMaterialResource(id);
            if (val.IsHolding<HdMaterialNetworkMap>()) {
                const auto& netMap = val.UncheckedGet<HdMaterialNetworkMap>();

                for (const auto& [term, net] : netMap.map) {
                    (void)term;
                    // Build lookup of nodes, file-backed texture nodes, UV transforms, and UV-set selectors
                    std::map<SdfPath, const HdMaterialNode*> nodeByPath;
                    std::map<SdfPath, std::string> nodeFilePaths;
                    std::map<SdfPath, Affine2> xformLocal;
                    std::map<SdfPath, Affine2> texLocalXform;
                    std::map<SdfPath, uint32_t> nodeUvSet;

                    auto uvSetFromName = [](const std::string& raw) -> uint32_t {
                        const std::string s = toLowerCopy(raw);
                        if (s == "st1" || s == "uv1" || s == "primvars:st1" || s == "map2" ||
                            s == "uvmap_1" || s == "texcoord1" ||
                            s.find("st1") != std::string::npos || s.find("uv1") != std::string::npos) {
                            return 1u;
                        }
                        return 0u;
                    };

                    for (const HdMaterialNode& node : net.nodes) {
                        nodeByPath[node.path] = &node;
                        const std::string ident = node.identifier.GetString();
                        if (ident.find("UsdTransform2d") != std::string::npos) {
                            float sc[2] = {1.0f, 1.0f};
                            float tr[2] = {0.0f, 0.0f};
                            float rot = 0.0f;
                            for (const auto& [pName, pVal] : node.parameters) {
                                const std::string k = pName.GetString();
                                if (k == "scale") extractVec2(pVal, sc);
                                else if (k == "translation") extractVec2(pVal, tr);
                                else if (k == "rotation") extractFloat(pVal, rot);
                            }
                            xformLocal[node.path] = makeSrtAffine2(sc[0], sc[1], rot, tr[0], tr[1]);
                        } else if (ident.find("ND_place2d") != std::string::npos) {
                            float sc[2] = {1.0f, 1.0f};
                            float tr[2] = {0.0f, 0.0f};
                            float rot = 0.0f;
                            for (const auto& [pName, pVal] : node.parameters) {
                                const std::string k = pName.GetString();
                                if (k == "scale") extractVec2(pVal, sc);
                                else if (k == "offset") extractVec2(pVal, tr);
                                else if (k == "rotate") extractFloat(pVal, rot);
                            }
                            // MaterialX place2d divides UV by scale (or multiplies when scale == tiling);
                            // match standard UV tiling convention for positive scale.
                            xformLocal[node.path] = makeSrtAffine2(sc[0], sc[1], rot, tr[0], tr[1]);
                        } else if (ident.find("ND_tiledimage") != std::string::npos) {
                            float tiling[2] = {1.0f, 1.0f};
                            float offset[2] = {0.0f, 0.0f};
                            bool hasTile = false;
                            for (const auto& [pName, pVal] : node.parameters) {
                                const std::string k = pName.GetString();
                                if (k == "uvtiling") { if (extractVec2(pVal, tiling)) hasTile = true; }
                                else if (k == "uvoffset") { if (extractVec2(pVal, offset)) hasTile = true; }
                            }
                            if (hasTile) {
                                texLocalXform[node.path] = makeSrtAffine2(tiling[0], tiling[1], 0.0f, offset[0], offset[1]);
                            }
                        } else if (ident.find("UsdPrimvarReader") != std::string::npos ||
                                   ident.find("ND_geompropvalue") != std::string::npos) {
                            for (const auto& [pName, pVal] : node.parameters) {
                                const std::string k = pName.GetString();
                                if (k == "varname" || k == "geomprop") {
                                    std::string vn;
                                    if (pVal.IsHolding<TfToken>()) vn = pVal.UncheckedGet<TfToken>().GetString();
                                    else if (pVal.IsHolding<std::string>()) vn = pVal.UncheckedGet<std::string>();
                                    nodeUvSet[node.path] = uvSetFromName(vn);
                                }
                            }
                        } else if (ident.find("ND_texcoord") != std::string::npos) {
                            int idx = 0;
                            for (const auto& [pName, pVal] : node.parameters) {
                                if (pName.GetString() == "index") {
                                    float fidx = 0.0f;
                                    if (extractFloat(pVal, fidx)) idx = static_cast<int>(fidx + 0.5f);
                                }
                            }
                            nodeUvSet[node.path] = (idx >= 1) ? 1u : 0u;
                        }
                        for (const auto& [pName, pVal] : node.parameters) {
                            const std::string k = pName.GetString();
                            if (k == "file" || k == "filename") {
                                const std::string p = extractAssetPathString(pVal);
                                if (!p.empty()) {
                                    nodeFilePaths[node.path] = p;
                                }
                            }
                        }
                    }

                    // Map (downstreamNode, downstreamInputName) -> (upstreamNode, upstreamOutputName)
                    struct UpstreamLink {
                        SdfPath node;
                        std::string outName;
                    };
                    std::map<std::pair<SdfPath, std::string>, UpstreamLink> upstreamLinkOf;
                    for (const HdMaterialRelationship& rel : net.relationships) {
                        upstreamLinkOf[{rel.outputId, rel.outputName.GetString()}] = {
                            rel.inputId, rel.inputName.GetString()
                        };
                    }

                    // Resolve composed UV transform & UV set index (0=st0, 1=st1) upstream of a texture node
                    auto resolveUvForTexNode = [&](const SdfPath& texNodePath, Affine2& outXform, uint32_t& outUvSet) {
                        outXform = Affine2{};
                        auto lit = texLocalXform.find(texNodePath);
                        if (lit != texLocalXform.end()) outXform = lit->second;
                        outUvSet = 0u;

                        SdfPath cur = texNodePath;
                        auto findCoordParent = [&](const SdfPath& p) -> SdfPath {
                            for (const char* inp : {"st", "texcoord", "in"}) {
                                auto it = upstreamLinkOf.find({p, inp});
                                if (it != upstreamLinkOf.end()) return it->second.node;
                            }
                            return SdfPath();
                        };
                        SdfPath next = findCoordParent(cur);
                        for (int depth = 0; depth < 8 && !next.IsEmpty(); ++depth) {
                            auto uvit = nodeUvSet.find(next);
                            if (uvit != nodeUvSet.end()) {
                                outUvSet = uvit->second;
                                break;
                            }
                            auto xit = xformLocal.find(next);
                            if (xit != xformLocal.end()) {
                                outXform = composeAffine2(outXform, xit->second);
                            }
                            cur = next;
                            next = findCoordParent(cur);
                        }
                    };

                    auto channelFromOutputName = [](const std::string& inName, int fallback) -> int {
                        if (inName == "r" || inName == "x" || inName == "outx" || inName == "outr") return 0;
                        if (inName == "g" || inName == "y" || inName == "outy" || inName == "outg") return 1;
                        if (inName == "b" || inName == "z" || inName == "outz" || inName == "outb") return 2;
                        if (inName == "a" || inName == "w" || inName == "outw" || inName == "outa") return 3;
                        return fallback;
                    };

                    // Multi-hop MaterialX / USD graph tracer: resolves texture node, extracted channel,
                    // normalmap scale, and optional constant RGB/scalar multiplier along intermediate ops.
                    struct ResolvedTexChain {
                        bool found = false;
                        SdfPath texNode;
                        std::string filePath;
                        int channel = -1;
                        float normalScale = 1.0f;
                        bool hasMulRgb = false;
                        float mulRgb[3] = {1.0f, 1.0f, 1.0f};
                        bool hasMulScalar = false;
                        float mulScalar = 1.0f;
                    };
                    auto traceUpstreamTex = [&](const SdfPath& startNode, const std::string& startOutName) -> ResolvedTexChain {
                        ResolvedTexChain res{};
                        SdfPath cur = startNode;
                        std::string curOut = startOutName;
                        for (int depth = 0; depth < 8 && !cur.IsEmpty(); ++depth) {
                            auto fit = nodeFilePaths.find(cur);
                            if (fit != nodeFilePaths.end()) {
                                res.found = true;
                                res.texNode = cur;
                                res.filePath = fit->second;
                                if (res.channel < 0) {
                                    const int ch = channelFromOutputName(curOut, -1);
                                    if (ch >= 0) res.channel = ch;
                                }
                                return res;
                            }
                            auto nit = nodeByPath.find(cur);
                            if (nit == nodeByPath.end() || !nit->second) break;
                            const HdMaterialNode& nd = *nit->second;
                            const std::string ident = nd.identifier.GetString();

                            if (ident.find("ND_normalmap") != std::string::npos) {
                                float sc = 1.0f;
                                for (const auto& [pn, pv] : nd.parameters) {
                                    if (pn.GetString() == "scale") {
                                        if (extractFloat(pv, sc)) res.normalScale *= sc;
                                    }
                                }
                                auto it = upstreamLinkOf.find({cur, "in"});
                                if (it == upstreamLinkOf.end()) break;
                                cur = it->second.node;
                                curOut = it->second.outName;
                                continue;
                            }
                            if (ident.find("ND_separate") != std::string::npos ||
                                ident.find("ND_extract") != std::string::npos) {
                                const int ch = channelFromOutputName(curOut, -1);
                                if (ch >= 0) res.channel = ch;
                                for (const auto& [pn, pv] : nd.parameters) {
                                    if (pn.GetString() == "index") {
                                        float fidx = 0.0f;
                                        if (extractFloat(pv, fidx)) res.channel = std::clamp(int(fidx + 0.5f), 0, 3);
                                    }
                                }
                                auto it = upstreamLinkOf.find({cur, "in"});
                                if (it == upstreamLinkOf.end()) break;
                                cur = it->second.node;
                                curOut = it->second.outName;
                                continue;
                            }
                            if (ident.find("ND_multiply") != std::string::npos) {
                                auto it1 = upstreamLinkOf.find({cur, "in1"});
                                auto it2 = upstreamLinkOf.find({cur, "in2"});
                                const bool has1 = (it1 != upstreamLinkOf.end());
                                const bool has2 = (it2 != upstreamLinkOf.end());
                                const std::string constKey = has1 ? "in2" : "in1";
                                for (const auto& [pn, pv] : nd.parameters) {
                                    if (pn.GetString() == constKey) {
                                        float v3[3] = {1.0f, 1.0f, 1.0f};
                                        float vf = 1.0f;
                                        if (extractVec3(pv, v3)) {
                                            res.mulRgb[0] *= v3[0];
                                            res.mulRgb[1] *= v3[1];
                                            res.mulRgb[2] *= v3[2];
                                            res.hasMulRgb = true;
                                        } else if (extractFloat(pv, vf)) {
                                            res.mulScalar *= vf;
                                            res.hasMulScalar = true;
                                        }
                                    }
                                }
                                if (has1) { cur = it1->second.node; curOut = it1->second.outName; continue; }
                                if (has2) { cur = it2->second.node; curOut = it2->second.outName; continue; }
                                break;
                            }
                            if (ident.find("ND_mix") != std::string::npos) {
                                auto itFg = upstreamLinkOf.find({cur, "fg"});
                                auto itBg = upstreamLinkOf.find({cur, "bg"});
                                if (itFg != upstreamLinkOf.end()) { cur = itFg->second.node; curOut = itFg->second.outName; continue; }
                                if (itBg != upstreamLinkOf.end()) { cur = itBg->second.node; curOut = itBg->second.outName; continue; }
                                break;
                            }
                            if (ident.find("ND_convert") != std::string::npos ||
                                ident.find("ND_swizzle") != std::string::npos ||
                                ident.find("ND_range") != std::string::npos ||
                                ident.find("ND_remap") != std::string::npos ||
                                ident.find("ND_luminance") != std::string::npos) {
                                auto it = upstreamLinkOf.find({cur, "in"});
                                if (it == upstreamLinkOf.end()) break;
                                cur = it->second.node;
                                curOut = it->second.outName;
                                continue;
                            }
                            break;
                        }
                        return res;
                    };

                    auto isUtilityNodeIdent = [](const std::string& ident) -> bool {
                        return ident.find("UsdUVTexture") != std::string::npos ||
                               ident.find("UsdTransform2d") != std::string::npos ||
                               ident.find("UsdPrimvarReader") != std::string::npos ||
                               ident.find("ND_image") != std::string::npos ||
                               ident.find("ND_tiledimage") != std::string::npos ||
                               ident.find("ND_place2d") != std::string::npos ||
                               ident.find("ND_texcoord") != std::string::npos ||
                               ident.find("ND_geompropvalue") != std::string::npos ||
                               ident.find("ND_normalmap") != std::string::npos ||
                               ident.find("ND_separate") != std::string::npos ||
                               ident.find("ND_extract") != std::string::npos ||
                               ident.find("ND_multiply") != std::string::npos ||
                               ident.find("ND_mix") != std::string::npos ||
                               ident.find("ND_convert") != std::string::npos ||
                               ident.find("ND_swizzle") != std::string::npos ||
                               ident.find("ND_range") != std::string::npos ||
                               ident.find("ND_remap") != std::string::npos ||
                               ident.find("ND_luminance") != std::string::npos;
                    };

                    // Follow surface-shader input connections (both direct UsdUVTexture and multi-hop MaterialX chains)
                    for (const HdMaterialRelationship& rel : net.relationships) {
                        auto dstIt = nodeByPath.find(rel.outputId);
                        if (dstIt != nodeByPath.end() && dstIt->second &&
                            isUtilityNodeIdent(dstIt->second->identifier.GetString())) {
                            continue;
                        }
                        const ResolvedTexChain chain = traceUpstreamTex(rel.inputId, rel.inputName.GetString());
                        if (!chain.found) continue;
                        const std::string outName = rel.outputName.GetString();
                        int slot = -1;
                        int uvSlot = -1;
                        if (outName == "diffuseColor" || outName == "base_color" || outName == "albedo") {
                            albedoTexPath = chain.filePath;
                            if (chain.hasMulRgb) {
                                diffuseTint[0] *= chain.mulRgb[0];
                                diffuseTint[1] *= chain.mulRgb[1];
                                diffuseTint[2] *= chain.mulRgb[2];
                                hasDiffuseTint = true;
                            }
                            if (chain.hasMulScalar) {
                                albedoBrightness *= chain.mulScalar;
                            }
                            slot = 0;
                            uvSlot = 0;
                        } else if (outName == "normal" || outName == "normalmap" || outName == "geometry_normal") {
                            normalTexPath = chain.filePath;
                            bumpFactor *= chain.normalScale;
                            slot = 1;
                            uvSlot = 1;
                        } else if (outName == "roughness" || outName == "reflection_roughness" ||
                                   outName == "specular_roughness") {
                            roughnessTexPath = chain.filePath;
                            roughChannel = (chain.channel >= 0) ? chain.channel : channelFromOutputName(rel.inputName.GetString(), 1);
                            if (chain.hasMulScalar) roughTexInfluence *= chain.mulScalar;
                            slot = 2;
                            uvSlot = 2;
                        } else if (outName == "metallic" || outName == "metalness" || outName == "base_metalness") {
                            metallicTexPath = chain.filePath;
                            metalChannel = (chain.channel >= 0) ? chain.channel : channelFromOutputName(rel.inputName.GetString(), 2);
                            if (chain.hasMulScalar) metalTexInfluence *= chain.mulScalar;
                            slot = 3;
                            uvSlot = 3;
                        } else if (outName == "opacity" || outName == "geometry_opacity") {
                            opacityTexPath = chain.filePath;
                            slot = 4;
                            uvSlot = 4;
                        } else if (outName == "emissiveColor" || outName == "emissive_color" || outName == "emission_color") {
                            emissiveTexPath = chain.filePath;
                            if (chain.hasMulRgb) {
                                mat.emissiveStrength[0] = chain.mulRgb[0];
                                mat.emissiveStrength[1] = chain.mulRgb[1];
                                mat.emissiveStrength[2] = chain.mulRgb[2];
                                if (mat.emissiveStrength[3] <= 0.0f) mat.emissiveStrength[3] = 1.0f;
                            }
                            if (chain.hasMulScalar) {
                                mat.emissiveStrength[3] = std::max(mat.emissiveStrength[3], 1.0f) * chain.mulScalar;
                            }
                            uvSlot = 5;
                        } else if (outName == "occlusion" || outName == "ambientOcclusion" || outName == "ao") {
                            aoTexPath = chain.filePath;
                            aoChannel = (chain.channel >= 0) ? chain.channel : channelFromOutputName(rel.inputName.GetString(), 0);
                            uvSlot = 6;
                        }
                        if (slot >= 0 || uvSlot >= 0) {
                            Affine2 xf{};
                            uint32_t uvs = 0u;
                            resolveUvForTexNode(chain.texNode, xf, uvs);
                            if (slot >= 0) {
                                slotXforms[slot] = xf;
                                slotUseOmni[slot] = false;
                            }
                            if (uvSlot >= 0) {
                                slotUvSet[uvSlot] = uvs;
                            }
                        }
                    }

                    // Parse scalar/vector params and direct OmniPBR/OmniGlass/OmniSurface SdfAssetPath textures
                    for (const HdMaterialNode& node : net.nodes) {
                        const std::string ident = node.identifier.GetString();
                        if (isUtilityNodeIdent(ident)) {
                            continue;
                        }
                        if (ident.find("OmniGlass") != std::string::npos ||
                            ident.find("Glass") != std::string::npos ||
                            ident.find("Acrylic") != std::string::npos) {
                            isGlassShader = true;
                            isOmniShader = true;
                            mat.roughnessIorTrans[0] = 0.02f;
                            mat.roughnessIorTrans[1] = 1.52f;
                            mat.roughnessIorTrans[2] = 1.0f;
                        }
                        if (ident.find("OmniPBR") != std::string::npos ||
                            ident.find("OmniSurface") != std::string::npos) {
                            isOmniShader = true;
                        }

                        std::string mdlSourceUri;
                        for (const auto& [pName, pVal] : node.parameters) {
                            const std::string k = pName.GetString();
                            if (k == "info:mdl:sourceAsset" || k == "mdl:sourceAsset" || k == "sourceAsset") {
                                const std::string cand = extractAssetPathString(pVal);
                                if (!cand.empty()) {
                                    mdlSourceUri = cand;
                                    break;
                                }
                            }
                        }
                        if (mdlSourceUri.empty()) {
                            if (SdrShaderNodeConstPtr sdrNode =
                                    SdrRegistry::GetInstance().GetShaderNodeByIdentifier(node.identifier)) {
                                const std::string implUri = sdrNode->GetResolvedImplementationURI();
                                const std::string defUri = sdrNode->GetResolvedDefinitionURI();
                                if (implUri.find(".mdl") != std::string::npos) mdlSourceUri = implUri;
                                else if (defUri.find(".mdl") != std::string::npos) mdlSourceUri = defUri;
                            }
                        }
                        if (mdlSourceUri.empty() && ident.find(".mdl") != std::string::npos) {
                            mdlSourceUri = ident;
                        }
                        if (!mdlSourceUri.empty()) {
                            param->mdlMaterialsSynced.fetch_add(1u, std::memory_order_relaxed);
                            applyMdlDefaults(param->getMdlDefaults(mdlSourceUri));
                        }

                        for (const auto& [pName, pVal] : node.parameters) {
                            applyShaderParam(pName.GetString(), pVal, mdlSourceUri);
                        }
                    }
                }
            }

            // Direct OpenUSD UsdShadeMaterial `outputs:mdl:surface` resolution via UsdUtilsStageCache:
            // Isaac Sim's omni.hydra.pxr drops `outputs:mdl:surface` to empty VtValue when Hydra asks for
            // renderContext="mdl", so we keep Hydra on universal/mtlx/glslfx and read authored MDL shaders
            // (with OpenUSD-resolved S3/local/USDZ SdfAssetPaths and .mdl preset defaults) straight from
            // the live UsdStage!
            {
                static const TfToken kMdlRenderContext("mdl");
                const auto cachedStages = UsdUtilsStageCache::Get().GetAllStages();
                for (const UsdStageRefPtr& stage : cachedStages) {
                    if (!stage) continue;
                    const UsdPrim matPrim = stage->GetPrimAtPath(id);
                    if (!matPrim || !matPrim.IsA<UsdShadeMaterial>()) continue;
                    const UsdShadeMaterial shadeMat(matPrim);
                    const UsdShadeShader mdlShader = shadeMat.ComputeSurfaceSource(kMdlRenderContext);
                    if (!mdlShader) break;

                    param->mdlMaterialsSynced.fetch_add(1u, std::memory_order_relaxed);
                    SdfAssetPath srcAsset;
                    mdlShader.GetSourceAsset(&srcAsset, kMdlRenderContext);
                    TfToken subId;
                    mdlShader.GetSourceAssetSubIdentifier(&subId, kMdlRenderContext);
                    const std::string subIdStr = subId.GetString();
                    std::string mdlSourceUri = srcAsset.GetResolvedPath().empty()
                        ? normalizeAssetUri(srcAsset.GetAssetPath())
                        : normalizeAssetUri(srcAsset.GetResolvedPath());

                    if (subIdStr.find("OmniGlass") != std::string::npos ||
                        subIdStr.find("Glass") != std::string::npos ||
                        subIdStr.find("Acrylic") != std::string::npos ||
                        mdlSourceUri.find("OmniGlass") != std::string::npos ||
                        mdlSourceUri.find("Clear_Glass") != std::string::npos ||
                        mdlSourceUri.find("Plastic_Acrylic") != std::string::npos) {
                        isGlassShader = true;
                        isOmniShader = true;
                        mat.roughnessIorTrans[0] = 0.02f;
                        mat.roughnessIorTrans[1] = 1.52f;
                        mat.roughnessIorTrans[2] = 1.0f;
                    }
                    if (subIdStr.find("OmniPBR") != std::string::npos ||
                        subIdStr.find("OmniSurface") != std::string::npos ||
                        mdlSourceUri.find("OmniPBR") != std::string::npos ||
                        mdlSourceUri.find("OmniSurface") != std::string::npos) {
                        isOmniShader = true;
                    }

                    // Apply .mdl file default textures & parameters BEFORE USD-authored input overrides
                    if (!mdlSourceUri.empty() && mdlSourceUri.find(".mdl") != std::string::npos) {
                        applyMdlDefaults(param->getMdlDefaults(mdlSourceUri));
                    }

                    // Walk every UsdShadeInput (following Material interface connections automatically!)
                    for (const UsdShadeInput& inp : mdlShader.GetInputs()) {
                        VtValue v;
                        const auto producers = inp.GetValueProducingAttributes(/*shaderOutputsOnly=*/false);
                        bool gotVal = false;
                        for (const UsdAttribute& attr : producers) {
                            if (attr.Get(&v) && !v.IsEmpty()) {
                                gotVal = true;
                                break;
                            }
                        }
                        if (!gotVal) {
                            if (!inp.Get(&v) || v.IsEmpty()) continue;
                        }
                        applyShaderParam(inp.GetBaseName().GetString(), v, mdlSourceUri);
                    }
                    break;
                }
            }

            // Route OmniPBR ORM_texture (R=AO, G=Roughness, B=Metallic) when enabled
            if (!ormTexPath.empty() && (!hasOrmEnable || ormEnable)) {
                if (aoTexPath.empty()) {
                    aoTexPath = ormTexPath;
                    aoChannel = 0;
                }
                if (roughnessTexPath.empty()) {
                    roughnessTexPath = ormTexPath;
                    slotUseOmni[2] = true;
                    roughChannel = 1;
                }
                if (metallicTexPath.empty()) {
                    metallicTexPath = ormTexPath;
                    slotUseOmni[3] = true;
                    metalChannel = 2;
                }
            }

            if (hasRoughMin || hasRoughMax) {
                mat.roughnessIorTrans[0] = std::clamp(0.5f * (roughMinVal + roughMaxVal), 0.02f, 1.0f);
            }

            // Gate OmniPBR / OmniSurface emission by enable_emission & emission_weight.
            // In NVIDIA OmniPBR, enable_emission defaults to false unless explicitly enabled!
            const bool suppressOmniEmission =
                (hasEnableEmission && !enableEmission) ||
                (isOmniShader && !hasEnableEmission && !hasEmissionWeight);
            if (suppressOmniEmission) {
                mat.emissiveStrength[0] = 0.0f;
                mat.emissiveStrength[1] = 0.0f;
                mat.emissiveStrength[2] = 0.0f;
                mat.emissiveStrength[3] = 0.0f;
                emissiveTexPath.clear();
            } else if (hasEmissionWeight) {
                const float w = std::max(0.0f, emissionWeight);
                mat.emissiveStrength[3] *= w;
                if (w <= 0.0f) {
                    mat.emissiveStrength[0] = 0.0f;
                    mat.emissiveStrength[1] = 0.0f;
                    mat.emissiveStrength[2] = 0.0f;
                    emissiveTexPath.clear();
                }
            } else if (!emissiveTexPath.empty() && mat.emissiveStrength[3] <= 0.0f) {
                mat.emissiveStrength[0] = 1.0f;
                mat.emissiveStrength[1] = 1.0f;
                mat.emissiveStrength[2] = 1.0f;
                mat.emissiveStrength[3] = 1.0f;
            }
            mat.extraParams[0] = std::clamp(aoStrength, 0.0f, 1.0f);
            mat.extraParams[1] = 1.0f;
            mat.extraParams[2] = static_cast<float>(std::clamp(aoChannel, 0, 3));

            // Pack normal bump factor, tangent flips, thinWalled, per-slot UV set bits (bits 7..13), and project_uvw (bits 14..15)
            mat.glassTintPad[3] = std::max(0.0f, bumpFactor);
            if (flipTangentU) mat.opacityFlags |= 16u;
            if (flipTangentV) mat.opacityFlags |= 32u;
            if (thinWalled) mat.opacityFlags |= 64u;
            for (int s = 0; s < 7; ++s) {
                if (slotUvSet[s] != 0u) mat.opacityFlags |= (128u << static_cast<uint32_t>(s));
            }
            if (projectUvw) {
                mat.opacityFlags |= 16384u;
                if (worldOrObject) mat.opacityFlags |= 32768u;
            }

            // Resolve UV transforms for OmniPBR slots & pack all 5 slots + aux scalars into GpuMaterialData::uvXform
            if (omniXformSet) {
                const Affine2 omniA = makeSrtAffine2(omniScale[0], omniScale[1], omniRotateDeg, omniTranslate[0], omniTranslate[1]);
                for (int s = 0; s < 5; ++s) {
                    if (slotUseOmni[s]) {
                        slotXforms[s] = omniA;
                    }
                }
            }
            for (int s = 0; s < 5; ++s) {
                float* dst = mat.uvXform + s * 8;
                dst[0] = slotXforms[s].a;
                dst[1] = slotXforms[s].b;
                dst[2] = slotXforms[s].tx;
                dst[3] = 0.0f;
                dst[4] = slotXforms[s].c;
                dst[5] = slotXforms[s].d;
                dst[6] = slotXforms[s].ty;
                dst[7] = 0.0f;
            }
            mat.uvXform[0 * 8 + 3] = albedoBrightness;
            mat.uvXform[0 * 8 + 7] = albedoAdd;
            mat.uvXform[1 * 8 + 3] = std::clamp(albedoDesaturation, 0.0f, 1.0f);
            mat.uvXform[2 * 8 + 3] = std::clamp(roughTexInfluence, 0.0f, 1.0f);
            mat.uvXform[2 * 8 + 7] = static_cast<float>(std::clamp(roughChannel, 0, 3));
            mat.uvXform[3 * 8 + 3] = std::clamp(metalTexInfluence, 0.0f, 1.0f);
            mat.uvXform[3 * 8 + 7] = static_cast<float>(std::clamp(metalChannel, 0, 3));
            mat.uvXform[4 * 8 + 3] = std::clamp(sssRadius, 0.002f, 5.0f);
            mat.uvXform[4 * 8 + 7] = std::clamp(sssAnisotropy, -0.85f, 0.85f);

            // Pack MaterialX base weight + advanced BSDF lobes (Clearcoat, Anisotropy, SSS, Sheen)
            if (baseWeight != 1.0f) {
                const float bw = std::clamp(baseWeight, 0.0f, 1.0f);
                mat.albedoMetallic[0] *= bw;
                mat.albedoMetallic[1] *= bw;
                mat.albedoMetallic[2] *= bw;
            }
            if (hasEnableCoat && !enableCoat) {
                mat.roughnessIorTrans[3] = 0.0f;
            }
            mat.coatParams[0] = std::clamp(coatColor[0], 0.0f, 1.0f);
            mat.coatParams[1] = std::clamp(coatColor[1], 0.0f, 1.0f);
            mat.coatParams[2] = std::clamp(coatColor[2], 0.0f, 1.0f);
            mat.coatParams[3] = std::clamp(coatRoughness, 0.01f, 1.0f);

            mat.anisoParams[0] = std::clamp(anisotropy, -0.98f, 0.98f);
            mat.anisoParams[1] = anisoRotationRad;
            mat.anisoParams[2] = std::clamp(coatIor, 1.05f, 2.5f);
            mat.anisoParams[3] = std::clamp(sheenWeight, 0.0f, 1.0f);

            if (hasEnableSss && !enableSss) {
                sssWeight = 0.0f;
            }
            const float clampedSssW = std::clamp(sssWeight, 0.0f, 1.0f);
            if (!hasSssColor) {
                sssColor[0] = mat.albedoMetallic[0];
                sssColor[1] = mat.albedoMetallic[1];
                sssColor[2] = mat.albedoMetallic[2];
            }
            mat.sssColorWeight[0] = std::clamp(sssColor[0], 0.0f, 1.0f);
            mat.sssColorWeight[1] = std::clamp(sssColor[1], 0.0f, 1.0f);
            mat.sssColorWeight[2] = std::clamp(sssColor[2], 0.0f, 1.0f);
            mat.sssColorWeight[3] = clampedSssW;

            mat.sheenColorRough[0] = std::clamp(sheenColor[0], 0.0f, 1.0f);
            mat.sheenColorRough[1] = std::clamp(sheenColor[1], 0.0f, 1.0f);
            mat.sheenColorRough[2] = std::clamp(sheenColor[2], 0.0f, 1.0f);
            mat.sheenColorRough[3] = std::clamp(sheenRoughness, 0.05f, 1.0f);

            // Resolve alpha cutout vs dielectric glass semantics:
            //  - Cutout when OmniPBR enable_opacity, UsdPreviewSurface opacityThreshold > 0, or opacity texture bound
            //  - Dielectric glass when explicit transmission/OmniGlass OR UsdPreviewSurface opacity < 0.5 without cutout
            //  - Slight opacity (e.g. rubber tyre opacity=0.85 with threshold=0) stays opaque instead of turning into glass!
            bool isCutout = false;
            if (omniEnableOpacity) {
                isCutout = true;
                mat.opacityFlags |= 1u | ((omniMonoMode & 3u) << 1u);
                mat.opacityThreshold = (omniOpacityThreshold > 0.0f) ? omniOpacityThreshold : 0.5f;
                if (!omniEnableOpacityTex) {
                    opacityTexPath.clear();
                    mat.opacityConst = omniOpacityConst;
                }
            } else if (hasOmniEnableOpacity && !omniEnableOpacity) {
                // Explicitly disabled on OmniPBR (even if .mdl defines a default opacity_texture)
                opacityTexPath.clear();
            } else if (previewOpacityThreshold > 0.0f || !opacityTexPath.empty()) {
                isCutout = true;
                // UsdPreviewSurface opacity texture reads alpha channel (.a, mode 0)
                mat.opacityFlags |= 1u;
                mat.opacityThreshold = (previewOpacityThreshold > 0.0f) ? previewOpacityThreshold : 0.5f;
            } else if (!hasExplicitTransmission && !isGlassShader && hasScalarOpacity && scalarOpacity < 0.5f) {
                mat.roughnessIorTrans[2] = std::clamp(1.0f - scalarOpacity, 0.0f, 1.0f);
                mat.glassTintPad[0] = mat.albedoMetallic[0];
                mat.glassTintPad[1] = mat.albedoMetallic[1];
                mat.glassTintPad[2] = mat.albedoMetallic[2];
            }
            if (isCutout) {
                mat.roughnessIorTrans[2] = 0.0f;
            }

            // Load & register textures outside param->mutex so Hydra TBB threads fetch/decode in parallel!
            if (!albedoTexPath.empty()) {
                mat.texIds[0] = param->registerTexture(
                    albedoTexPath, /*isSrgb=*/!isLinearHdrExtension(albedoTexPath), /*flipVertical=*/true);
                // In OmniPBR, diffuse_texture replaces diffuse_color_constant (constant is fallback only).
                if (mat.texIds[0] != -1 && (!authoredDiffuse || diffuseFromOmniConstant)) {
                    mat.albedoMetallic[0] = 1.0f;
                    mat.albedoMetallic[1] = 1.0f;
                    mat.albedoMetallic[2] = 1.0f;
                }
            }
            if (hasDiffuseTint) {
                mat.albedoMetallic[0] *= diffuseTint[0];
                mat.albedoMetallic[1] *= diffuseTint[1];
                mat.albedoMetallic[2] *= diffuseTint[2];
            }
            if (!normalTexPath.empty()) {
                mat.texIds[1] = param->registerTexture(
                    normalTexPath, /*isSrgb=*/false, /*flipVertical=*/true);
            }
            if (!roughnessTexPath.empty()) {
                mat.texIds[2] = param->registerTexture(
                    roughnessTexPath, /*isSrgb=*/false, /*flipVertical=*/true);
            }
            if (!metallicTexPath.empty()) {
                mat.texIds[3] = param->registerTexture(
                    metallicTexPath, /*isSrgb=*/false, /*flipVertical=*/true);
            }
            if (!opacityTexPath.empty()) {
                mat.opacityTexId = param->registerTexture(
                    opacityTexPath, /*isSrgb=*/false, /*flipVertical=*/true);
                if (mat.opacityTexId == -1 && !omniEnableOpacity && previewOpacityThreshold <= 0.0f) {
                    mat.opacityFlags &= ~1u;
                }
            }
            if (!emissiveTexPath.empty()) {
                mat.extraTexIds[0] = param->registerTexture(
                    emissiveTexPath, /*isSrgb=*/!isLinearHdrExtension(emissiveTexPath), /*flipVertical=*/true);
                if (mat.extraTexIds[0] != -1 &&
                    (mat.emissiveStrength[0] + mat.emissiveStrength[1] + mat.emissiveStrength[2]) <= 1e-4f) {
                    mat.emissiveStrength[0] = 1.0f;
                    mat.emissiveStrength[1] = 1.0f;
                    mat.emissiveStrength[2] = 1.0f;
                    if (mat.emissiveStrength[3] <= 0.0f) mat.emissiveStrength[3] = 1.0f;
                }
            }
            if (!aoTexPath.empty()) {
                mat.extraTexIds[1] = param->registerTexture(
                    aoTexPath, /*isSrgb=*/false, /*flipVertical=*/true);
            }
            if (authoredDiffuse || mat.texIds[0] != -1) {
                mat.opacityFlags |= 8u; // hasAuthoredDiffuse: do not tint by mesh displayColor
            }
            {
                std::lock_guard<std::mutex> lock(param->mutex);
                param->materials[id] = mat;
                param->sceneVersion.fetch_add(1);
            }
        }
        *dirtyBits = Clean;
    }

    void Finalize(HdRenderParam* renderParam) override {
        auto* param = static_cast<HdRadeonRenderParam*>(renderParam);
        if (param) {
            std::lock_guard<std::mutex> lock(param->mutex);
            param->materials.erase(GetId());
            param->maybeReclaimTexturesOnEmptySceneLocked();
            param->sceneVersion.fetch_add(1);
        }
    }
};

// ── HdRadeonLight ────────────────────────────────────────────────────────────
class HdRadeonLight final : public HdLight {
public:
    HdRadeonLight(SdfPath const& id, TfToken const& typeId)
        : HdLight(id), _typeId(typeId) {}
    ~HdRadeonLight() override = default;

    HdDirtyBits GetInitialDirtyBitsMask() const override { return AllDirty; }

    void Sync(
        HdSceneDelegate* sceneDelegate,
        HdRenderParam* renderParam,
        HdDirtyBits* dirtyBits) override {
        auto* param = static_cast<HdRadeonRenderParam*>(renderParam);
        const SdfPath& id = GetId();

        LightRecord lr{};
        lr.typeId = _typeId;
        lr.transform = sceneDelegate->GetTransform(id);
        lr.visible = sceneDelegate->GetVisible(id);

        auto readFloat = [&](TfToken const& tok, float def) -> float {
            VtValue v = sceneDelegate->GetLightParamValue(id, tok);
            if (v.IsHolding<float>()) return v.UncheckedGet<float>();
            if (v.IsHolding<double>()) return float(v.UncheckedGet<double>());
            return def;
        };
        VtValue cVal = sceneDelegate->GetLightParamValue(id, HdLightTokens->color);
        if (cVal.IsHolding<GfVec3f>()) {
            lr.color = cVal.UncheckedGet<GfVec3f>();
        }
        VtValue enCt = sceneDelegate->GetLightParamValue(id, HdLightTokens->enableColorTemperature);
        if (enCt.IsHolding<bool>() && enCt.UncheckedGet<bool>()) {
            const float ct = readFloat(HdLightTokens->colorTemperature, 6500.0f);
            const GfVec3f tint = kelvinToLinearRgb(ct);
            lr.color = GfVec3f(lr.color[0] * tint[0], lr.color[1] * tint[1], lr.color[2] * tint[2]);
        }
        VtValue normVal = sceneDelegate->GetLightParamValue(id, HdLightTokens->normalize);
        if (normVal.IsHolding<bool>()) {
            lr.normalize = normVal.UncheckedGet<bool>();
        }
        lr.intensity = readFloat(HdLightTokens->intensity, 1.0f);
        lr.exposure = readFloat(HdLightTokens->exposure, 0.0f);
        lr.angleDeg = readFloat(HdLightTokens->angle, 0.53f);
        lr.radius = readFloat(HdLightTokens->radius, 0.25f);
        lr.width = readFloat(HdLightTokens->width, 1.0f);
        lr.height = readFloat(HdLightTokens->height, 1.0f);
        lr.length = readFloat(HdLightTokens->length, 1.0f);

        // UsdLuxShapingAPI SpotLight cone angle & softness
        VtValue coneVal = sceneDelegate->GetLightParamValue(id, HdLightTokens->shapingConeAngle);
        if (!coneVal.IsEmpty()) {
            float deg = 180.0f;
            if (coneVal.IsHolding<float>()) deg = coneVal.UncheckedGet<float>();
            else if (coneVal.IsHolding<double>()) deg = float(coneVal.UncheckedGet<double>());
            if (deg > 0.0f && deg < 179.9f) {
                lr.coneHalfAngleRad = std::clamp(deg, 0.5f, 179.5f) * (3.14159265358979323846f / 180.0f);
            }
        }
        lr.coneSoftness = std::clamp(readFloat(HdLightTokens->shapingConeSoftness, 0.0f), 0.0f, 1.0f);
        lr.coneFocus = std::max(readFloat(HdLightTokens->shapingFocus, 0.0f), 0.0f);

        std::string hdriPath;
        if (_typeId == HdPrimTypeTokens->domeLight) {
            VtValue texVal = sceneDelegate->GetLightParamValue(id, HdLightTokens->textureFile);
            hdriPath = extractAssetPathString(texVal);
            VtValue offVal = sceneDelegate->GetLightParamValue(id, HdLightTokens->domeOffset);
            if (offVal.IsHolding<GfMatrix4d>()) {
                lr.domeOffset = offVal.UncheckedGet<GfMatrix4d>();
                lr.hasDomeOffset = true;
            }
        }

        if (!hdriPath.empty()) {
            // Equirectangular HDRI: row 0 = zenith (v=0), so flipVertical = false
            lr.hdriTexId = param->registerTexture(
                hdriPath, /*isSrgb=*/!isLinearHdrExtension(hdriPath), /*flipVertical=*/false);
        }
        {
            std::lock_guard<std::mutex> lock(param->mutex);
            param->lights[id] = lr;
            param->sceneVersion.fetch_add(1);
        }
        *dirtyBits = Clean;
    }

    void Finalize(HdRenderParam* renderParam) override {
        auto* param = static_cast<HdRadeonRenderParam*>(renderParam);
        if (param) {
            std::lock_guard<std::mutex> lock(param->mutex);
            param->lights.erase(GetId());
            param->maybeReclaimTexturesOnEmptySceneLocked();
            param->sceneVersion.fetch_add(1);
        }
    }

private:
    TfToken _typeId;
};

// ── HdRadeonRenderBuffer ─────────────────────────────────────────────────────
class HdRadeonRenderBuffer final : public HdRenderBuffer {
public:
    HdRadeonRenderBuffer(SdfPath const& id, HdRadeonRenderParam* param)
        : HdRenderBuffer(id), _param(param) {}
    ~HdRadeonRenderBuffer() override {
        _releaseGpuResourcesLocked();
    }

    bool Allocate(GfVec3i const& dimensions, HdFormat format, bool multiSampled) override {
        std::lock_guard<std::mutex> lock(_mutex);
        const unsigned int newW = static_cast<unsigned int>(std::max(dimensions[0], 0));
        const unsigned int newH = static_cast<unsigned int>(std::max(dimensions[1], 0));
        const unsigned int newD = static_cast<unsigned int>(std::max(dimensions[2], 1));
        if (newW != _width || newH != _height || newD != _depth || format != _format) {
            _releaseGpuResourcesLocked();
            _buffer.clear();
        }
        _width = newW;
        _height = newH;
        _depth = newD;
        _format = format;
        _multiSampled = multiSampled;
        _cpuValid = false;
        _gpuValid = false;
        _converged.store(false);
        return true;
    }

    unsigned int GetWidth() const override { return _width; }
    unsigned int GetHeight() const override { return _height; }
    unsigned int GetDepth() const override { return _depth; }
    HdFormat GetFormat() const override { return _format; }
    bool IsMultiSampled() const override { return _multiSampled; }

    VtValue GetResource(bool /*multiSampled*/) const override {
        std::lock_guard<std::mutex> lock(_mutex);
        if (_gpuValid && _gpuTex) {
            return VtValue(_gpuTex);
        }
        return VtValue();
    }

    bool CanUseZeroCopy() const {
        return _param && _param->hgi && _param->zeroCopyEnabled.load() &&
               _width > 0 && _height > 0 && _depth == 1 &&
               (_format == HdFormatFloat16Vec4 || _format == HdFormatFloat32);
    }

    // Zero-copy Vulkan DEVICE_LOCAL VkBuffer -> GL_EXT_memory_object_fd PBO -> HgiGL GPU texture.
    // Runs 100% GPU-to-GPU in VRAM (~0.04 ms @ 720p), bypassing CPU readback & glTexSubImage2D!
    bool SyncFromExternalBuffer(radeon_pt::PathTracerEngine& engine, bool isDepth) {
        std::lock_guard<std::mutex> lock(_mutex);
        if (!CanUseZeroCopy() || !engine.extMemFdSupported()) return false;
        if (isDepth && _format != HdFormatFloat32) return false;
        if (!isDepth && _format != HdFormatFloat16Vec4) return false;

        auto& gl = GlExternalInterop::instance();
        if (!gl.ensureLoaded() || !gl.hasCurrentContext()) return false;

        if (!_ensureGpuTextureLocked(isDepth)) return false;

        const uint64_t gen = engine.renderTargetGeneration();
        if (_extPbo == 0 || _extMemObj == 0 || _importedGen != gen || _importedIsDepth != isDepth) {
            _releaseExternalImportLocked();

            int fd = -1;
            uint64_t allocSize = 0;
            uint64_t dataSize = 0;
            const bool exported = isDepth
                ? engine.exportDepthBufferFd(fd, allocSize, dataSize)
                : engine.exportColorBufferFd(fd, allocSize, dataSize);
            if (!exported || fd < 0 || allocSize == 0 || dataSize == 0) {
                if (fd >= 0) ::close(fd);
                return false;
            }

            // Drain any pre-existing GL errors before checking import errors
            while (gl.glGetError() != GlExternalInterop::kGL_NO_ERROR) {}

            GlExternalInterop::GLuint memObj = 0;
            gl.glCreateMemoryObjectsEXT(1, &memObj);
            if (memObj == 0) {
                ::close(fd);
                return false;
            }
            if (gl.glMemoryObjectParameterivEXT) {
                GlExternalInterop::GLint dedicated = static_cast<GlExternalInterop::GLint>(GlExternalInterop::kGL_TRUE);
                gl.glMemoryObjectParameterivEXT(memObj, GlExternalInterop::kGL_DEDICATED_MEMORY_OBJECT_EXT, &dedicated);
            }
            gl.glImportMemoryFdEXT(memObj, allocSize, GlExternalInterop::kGL_HANDLE_TYPE_OPAQUE_FD_EXT, fd);
            if (gl.glGetError() != GlExternalInterop::kGL_NO_ERROR) {
                ::close(fd);
                gl.glDeleteMemoryObjectsEXT(1, &memObj);
                return false;
            }
            // Note: on success, OpenGL owns fd; do NOT close(fd).

            GlExternalInterop::GLint prevPbo = 0;
            gl.glGetIntegerv(GlExternalInterop::kGL_PIXEL_UNPACK_BUFFER_BINDING, &prevPbo);

            GlExternalInterop::GLuint pbo = 0;
            gl.glGenBuffers(1, &pbo);
            gl.glBindBuffer(GlExternalInterop::kGL_PIXEL_UNPACK_BUFFER, pbo);
            gl.glBufferStorageMemEXT(
                GlExternalInterop::kGL_PIXEL_UNPACK_BUFFER,
                static_cast<GlExternalInterop::GLsizeiptr>(dataSize),
                memObj,
                0);
            const auto bufErr = gl.glGetError();
            gl.glBindBuffer(GlExternalInterop::kGL_PIXEL_UNPACK_BUFFER, static_cast<GlExternalInterop::GLuint>(prevPbo));

            if (pbo == 0 || bufErr != GlExternalInterop::kGL_NO_ERROR) {
                if (pbo) gl.glDeleteBuffers(1, &pbo);
                gl.glDeleteMemoryObjectsEXT(1, &memObj);
                return false;
            }

            _extMemObj = memObj;
            _extPbo = pbo;
            _importedGen = gen;
            _importedIsDepth = isDepth;
        }

        const auto texId = static_cast<GlExternalInterop::GLuint>(_gpuTex->GetRawResource());
        if (texId == 0) return false;

        GlExternalInterop::GLint prevTex = 0;
        GlExternalInterop::GLint prevPbo = 0;
        GlExternalInterop::GLint prevRowLen = 0;
        GlExternalInterop::GLint prevAlign = 4;
        gl.glGetIntegerv(GlExternalInterop::kGL_TEXTURE_BINDING_2D, &prevTex);
        gl.glGetIntegerv(GlExternalInterop::kGL_PIXEL_UNPACK_BUFFER_BINDING, &prevPbo);
        gl.glGetIntegerv(GlExternalInterop::kGL_UNPACK_ROW_LENGTH, &prevRowLen);
        gl.glGetIntegerv(GlExternalInterop::kGL_UNPACK_ALIGNMENT, &prevAlign);

        gl.glBindTexture(GlExternalInterop::kGL_TEXTURE_2D, texId);
        GlExternalInterop::GLenum pixFmt = GlExternalInterop::kGL_RGBA;
        GlExternalInterop::GLenum pixType = GlExternalInterop::kGL_HALF_FLOAT;
        if (isDepth) {
            GlExternalInterop::GLint internalFmt = 0;
            gl.glGetTexLevelParameteriv(
                GlExternalInterop::kGL_TEXTURE_2D, 0, GlExternalInterop::kGL_TEXTURE_INTERNAL_FORMAT, &internalFmt);
            pixFmt = GlExternalInterop::isDepthInternalFormat(internalFmt)
                ? GlExternalInterop::kGL_DEPTH_COMPONENT
                : GlExternalInterop::kGL_RED;
            pixType = GlExternalInterop::kGL_FLOAT;
        }

        gl.glBindBuffer(GlExternalInterop::kGL_PIXEL_UNPACK_BUFFER, _extPbo);
        gl.glPixelStorei(GlExternalInterop::kGL_UNPACK_ROW_LENGTH, 0);
        gl.glPixelStorei(GlExternalInterop::kGL_UNPACK_ALIGNMENT, 4);
        gl.glTexSubImage2D(
            GlExternalInterop::kGL_TEXTURE_2D,
            0, 0, 0,
            static_cast<GlExternalInterop::GLsizei>(_width),
            static_cast<GlExternalInterop::GLsizei>(_height),
            pixFmt,
            pixType,
            nullptr);

        gl.glPixelStorei(GlExternalInterop::kGL_UNPACK_ROW_LENGTH, prevRowLen);
        gl.glPixelStorei(GlExternalInterop::kGL_UNPACK_ALIGNMENT, prevAlign);
        gl.glBindBuffer(GlExternalInterop::kGL_PIXEL_UNPACK_BUFFER, static_cast<GlExternalInterop::GLuint>(prevPbo));
        gl.glBindTexture(GlExternalInterop::kGL_TEXTURE_2D, static_cast<GlExternalInterop::GLuint>(prevTex));

        if (gl.glGetError() != GlExternalInterop::kGL_NO_ERROR) {
            _gpuValid = false;
            return false;
        }

        _gpuValid = true;
        _cpuValid = false;
        if (!_param->zeroCopyLogged.exchange(true)) {
            std::cerr << "[HdRadeonPathTracer] Zero-copy Vulkan<->OpenGL HgiGL interop active ("
                      << _width << "x" << _height << ")\n";
        }
        return true;
    }

    // Upload CPU-denoised (OIDN) Float16Vec4 directly into the live HgiGL texture so GetResource() stays active
    bool UploadHalfRgba4ToGpu(const uint16_t* halfRgba4, uint32_t w, uint32_t h) {
        std::lock_guard<std::mutex> lock(_mutex);
        if (!CanUseZeroCopy() || _format != HdFormatFloat16Vec4 || w != _width || h != _height || !halfRgba4) {
            return false;
        }
        auto& gl = GlExternalInterop::instance();
        if (!gl.ensureLoaded() || !gl.hasCurrentContext()) return false;
        if (!_ensureGpuTextureLocked(/*isDepth=*/false)) return false;

        const auto texId = static_cast<GlExternalInterop::GLuint>(_gpuTex->GetRawResource());
        if (texId == 0) return false;

        GlExternalInterop::GLint prevTex = 0;
        GlExternalInterop::GLint prevPbo = 0;
        GlExternalInterop::GLint prevRowLen = 0;
        GlExternalInterop::GLint prevAlign = 4;
        gl.glGetIntegerv(GlExternalInterop::kGL_TEXTURE_BINDING_2D, &prevTex);
        gl.glGetIntegerv(GlExternalInterop::kGL_PIXEL_UNPACK_BUFFER_BINDING, &prevPbo);
        gl.glGetIntegerv(GlExternalInterop::kGL_UNPACK_ROW_LENGTH, &prevRowLen);
        gl.glGetIntegerv(GlExternalInterop::kGL_UNPACK_ALIGNMENT, &prevAlign);

        gl.glBindBuffer(GlExternalInterop::kGL_PIXEL_UNPACK_BUFFER, 0);
        gl.glBindTexture(GlExternalInterop::kGL_TEXTURE_2D, texId);
        gl.glPixelStorei(GlExternalInterop::kGL_UNPACK_ROW_LENGTH, 0);
        gl.glPixelStorei(GlExternalInterop::kGL_UNPACK_ALIGNMENT, 4);
        gl.glTexSubImage2D(
            GlExternalInterop::kGL_TEXTURE_2D,
            0, 0, 0,
            static_cast<GlExternalInterop::GLsizei>(_width),
            static_cast<GlExternalInterop::GLsizei>(_height),
            GlExternalInterop::kGL_RGBA,
            GlExternalInterop::kGL_HALF_FLOAT,
            halfRgba4);

        gl.glPixelStorei(GlExternalInterop::kGL_UNPACK_ROW_LENGTH, prevRowLen);
        gl.glPixelStorei(GlExternalInterop::kGL_UNPACK_ALIGNMENT, prevAlign);
        gl.glBindBuffer(GlExternalInterop::kGL_PIXEL_UNPACK_BUFFER, static_cast<GlExternalInterop::GLuint>(prevPbo));
        gl.glBindTexture(GlExternalInterop::kGL_TEXTURE_2D, static_cast<GlExternalInterop::GLuint>(prevTex));

        if (gl.glGetError() != GlExternalInterop::kGL_NO_ERROR) {
            _gpuValid = false;
            return false;
        }
        _gpuValid = true;
        _cpuValid = false;
        return true;
    }

    void* Map() override {
        std::lock_guard<std::mutex> lock(_mutex);
        _mappers.fetch_add(1);
        if (!_ensureCpuBufferLocked()) return nullptr;
        if (_gpuValid && !_cpuValid && _gpuTex) {
            _readbackGpuToCpuLocked();
        }
        return _buffer.data();
    }
    void Unmap() override {
        _mappers.fetch_sub(1);
    }
    bool IsMapped() const override {
        return _mappers.load() > 0;
    }
    void Resolve() override {}
    bool IsConverged() const override { return _converged.load(); }

    void SetConverged(bool c) { _converged.store(c); }

    void* RawDataForFormat(HdFormat expectedFmt, uint32_t w, uint32_t h) {
        std::lock_guard<std::mutex> lock(_mutex);
        if (w != _width || h != _height || _format != expectedFmt) return nullptr;
        if (!_ensureCpuBufferLocked()) return nullptr;
        _gpuValid = false;
        _cpuValid = true;
        return _buffer.data();
    }

    void MarkCpuValid() {
        std::lock_guard<std::mutex> lock(_mutex);
        _cpuValid = true;
    }

    void WriteHalfRgba4(const uint16_t* halfRgba4, uint32_t w, uint32_t h) {
        std::lock_guard<std::mutex> lock(_mutex);
        if (w != _width || h != _height || !halfRgba4) return;
        if (!_ensureCpuBufferLocked()) return;
        const size_t n = size_t(w) * size_t(h);
        if (_format == HdFormatFloat16Vec4) {
            std::memcpy(_buffer.data(), halfRgba4, n * 4u * sizeof(uint16_t));
            _gpuValid = false;
            _cpuValid = true;
        }
    }

    void WriteVec4(const float* vec4Data, uint32_t w, uint32_t h) {
        std::lock_guard<std::mutex> lock(_mutex);
        if (w != _width || h != _height || !vec4Data) return;
        if (!_ensureCpuBufferLocked()) return;
        const size_t n = size_t(w) * size_t(h);
        if (_format == HdFormatFloat32Vec4) {
            std::memcpy(_buffer.data(), vec4Data, n * 4u * sizeof(float));
        } else if (_format == HdFormatFloat32Vec3) {
            auto* dst = reinterpret_cast<float*>(_buffer.data());
            for (size_t i = 0; i < n; ++i) {
                dst[i * 3 + 0] = vec4Data[i * 4 + 0];
                dst[i * 3 + 1] = vec4Data[i * 4 + 1];
                dst[i * 3 + 2] = vec4Data[i * 4 + 2];
            }
        } else if (_format == HdFormatFloat16Vec4) {
            auto* dst = reinterpret_cast<GfHalf*>(_buffer.data());
            for (size_t i = 0; i < n * 4u; ++i) dst[i] = GfHalf(vec4Data[i]);
        }
        _gpuValid = false;
        _cpuValid = true;
    }

    void WriteInt32(const int32_t* ids, uint32_t w, uint32_t h) {
        std::lock_guard<std::mutex> lock(_mutex);
        if (w != _width || h != _height || !ids) return;
        if (!_ensureCpuBufferLocked()) return;
        if (_format == HdFormatInt32) {
            std::memcpy(_buffer.data(), ids, size_t(w) * size_t(h) * sizeof(int32_t));
            _gpuValid = false;
            _cpuValid = true;
        }
    }

    void WriteLinearRgba4(const float* linearRgba4, uint32_t w, uint32_t h) {
        std::lock_guard<std::mutex> lock(_mutex);
        if (w != _width || h != _height || !linearRgba4) return;
        if (!_ensureCpuBufferLocked()) return;
        const size_t n = size_t(w) * size_t(h);
        if (_format == HdFormatFloat16Vec4) {
            auto* dst = reinterpret_cast<GfHalf*>(_buffer.data());
            for (size_t i = 0; i < n * 4u; ++i) {
                dst[i] = GfHalf(linearRgba4[i]);
            }
        } else if (_format == HdFormatFloat32Vec4) {
            std::memcpy(_buffer.data(), linearRgba4, n * 4u * sizeof(float));
        } else if (_format == HdFormatUNorm8Vec4) {
            auto linToSrgbByte = [](float c) -> uint8_t {
                c = std::clamp(c, 0.0f, 1.0f);
                const float s = (c <= 0.0031308f) ? (c * 12.92f) : (1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f);
                return static_cast<uint8_t>(std::clamp(s * 255.0f + 0.5f, 0.0f, 255.0f));
            };
            for (size_t i = 0; i < n; ++i) {
                _buffer[i * 4 + 0] = linToSrgbByte(linearRgba4[i * 4 + 0]);
                _buffer[i * 4 + 1] = linToSrgbByte(linearRgba4[i * 4 + 1]);
                _buffer[i * 4 + 2] = linToSrgbByte(linearRgba4[i * 4 + 2]);
                _buffer[i * 4 + 3] = 255u;
            }
        }
        _gpuValid = false;
        _cpuValid = true;
    }

    void WriteRgba8(const uint8_t* rgba, uint32_t w, uint32_t h) {
        std::lock_guard<std::mutex> lock(_mutex);
        if (w != _width || h != _height || !rgba) return;
        if (!_ensureCpuBufferLocked()) return;
        const size_t n = size_t(w) * size_t(h);
        if (_format == HdFormatUNorm8Vec4) {
            std::memcpy(_buffer.data(), rgba, n * 4);
        } else if (_format == HdFormatFloat32Vec4) {
            auto* dst = reinterpret_cast<float*>(_buffer.data());
            for (size_t i = 0; i < n; ++i) {
                dst[i * 4 + 0] = srgbByteToLinear(rgba[i * 4 + 0]);
                dst[i * 4 + 1] = srgbByteToLinear(rgba[i * 4 + 1]);
                dst[i * 4 + 2] = srgbByteToLinear(rgba[i * 4 + 2]);
                dst[i * 4 + 3] = float(rgba[i * 4 + 3]) / 255.0f;
            }
        } else if (_format == HdFormatFloat16Vec4) {
            auto* dst = reinterpret_cast<GfHalf*>(_buffer.data());
            for (size_t i = 0; i < n; ++i) {
                dst[i * 4 + 0] = GfHalf(srgbByteToLinear(rgba[i * 4 + 0]));
                dst[i * 4 + 1] = GfHalf(srgbByteToLinear(rgba[i * 4 + 1]));
                dst[i * 4 + 2] = GfHalf(srgbByteToLinear(rgba[i * 4 + 2]));
                dst[i * 4 + 3] = GfHalf(float(rgba[i * 4 + 3]) / 255.0f);
            }
        }
        _gpuValid = false;
        _cpuValid = true;
    }

    void WriteDepth(const float* depth, uint32_t w, uint32_t h) {
        std::lock_guard<std::mutex> lock(_mutex);
        if (w != _width || h != _height || !depth) return;
        if (!_ensureCpuBufferLocked()) return;
        if (_format == HdFormatFloat32) {
            std::memcpy(_buffer.data(), depth, size_t(w) * size_t(h) * sizeof(float));
            _gpuValid = false;
            _cpuValid = true;
        }
    }

protected:
    void _Deallocate() override {
        std::lock_guard<std::mutex> lock(_mutex);
        _releaseGpuResourcesLocked();
        _buffer.clear();
        _width = _height = _depth = 0;
        _format = HdFormatInvalid;
        _cpuValid = false;
        _gpuValid = false;
        _converged.store(false);
    }

private:
    bool _ensureCpuBufferLocked() {
        const size_t bytes = size_t(_width) * size_t(_height) * size_t(_depth) * HdDataSizeOfFormat(_format);
        if (bytes == 0) return false;
        if (_buffer.size() != bytes) {
            _buffer.assign(bytes, 0);
        }
        return true;
    }

    bool _ensureGpuTextureLocked(bool isDepth) {
        if (_gpuTex) return true;
        if (!_param || !_param->hgi || _width == 0 || _height == 0) return false;
        HgiTextureDesc desc;
        desc.debugName = GetId().GetString();
        desc.type = HgiTextureType2D;
        desc.dimensions = GfVec3i(int(_width), int(_height), 1);
        desc.layerCount = 1;
        desc.mipLevels = 1;
        desc.sampleCount = HgiSampleCount1;
        if (isDepth) {
            desc.format = HgiFormatFloat32;
            desc.usage = HgiTextureUsageBitsShaderRead | HgiTextureUsageBitsDepthTarget;
        } else {
            desc.format = HgiFormatFloat16Vec4;
            desc.usage = HgiTextureUsageBitsShaderRead | HgiTextureUsageBitsColorTarget;
        }
        _gpuTex = _param->hgi->CreateTexture(desc);
        _gpuIsDepth = isDepth;
        return bool(_gpuTex);
    }

    void _releaseExternalImportLocked() {
        auto& gl = GlExternalInterop::instance();
        if (gl.hasCurrentContext()) {
            if (_extPbo) gl.glDeleteBuffers(1, &_extPbo);
            if (_extMemObj) gl.glDeleteMemoryObjectsEXT(1, &_extMemObj);
        }
        _extPbo = 0;
        _extMemObj = 0;
        _importedGen = 0;
    }

    void _releaseGpuResourcesLocked() {
        _releaseExternalImportLocked();
        if (_gpuTex && _param && _param->hgi) {
            _param->hgi->DestroyTexture(&_gpuTex);
        }
        _gpuTex = HgiTextureHandle();
        _gpuValid = false;
    }

    void _readbackGpuToCpuLocked() {
        auto& gl = GlExternalInterop::instance();
        if (!gl.hasCurrentContext() || !_gpuTex || _buffer.empty()) return;
        const auto texId = static_cast<GlExternalInterop::GLuint>(_gpuTex->GetRawResource());
        if (texId == 0) return;

        GlExternalInterop::GLint prevTex = 0;
        GlExternalInterop::GLint prevPackPbo = 0;
        GlExternalInterop::GLint prevPackRow = 0;
        GlExternalInterop::GLint prevPackAlign = 4;
        gl.glGetIntegerv(GlExternalInterop::kGL_TEXTURE_BINDING_2D, &prevTex);
        gl.glGetIntegerv(GlExternalInterop::kGL_PIXEL_PACK_BUFFER_BINDING, &prevPackPbo);
        gl.glGetIntegerv(GlExternalInterop::kGL_PACK_ROW_LENGTH, &prevPackRow);
        gl.glGetIntegerv(GlExternalInterop::kGL_PACK_ALIGNMENT, &prevPackAlign);

        gl.glBindBuffer(GlExternalInterop::kGL_PIXEL_PACK_BUFFER, 0);
        gl.glBindTexture(GlExternalInterop::kGL_TEXTURE_2D, texId);
        gl.glPixelStorei(GlExternalInterop::kGL_PACK_ROW_LENGTH, 0);
        gl.glPixelStorei(GlExternalInterop::kGL_PACK_ALIGNMENT, 4);

        GlExternalInterop::GLenum pixFmt = GlExternalInterop::kGL_RGBA;
        GlExternalInterop::GLenum pixType = GlExternalInterop::kGL_HALF_FLOAT;
        if (_gpuIsDepth) {
            GlExternalInterop::GLint internalFmt = 0;
            gl.glGetTexLevelParameteriv(
                GlExternalInterop::kGL_TEXTURE_2D, 0, GlExternalInterop::kGL_TEXTURE_INTERNAL_FORMAT, &internalFmt);
            pixFmt = GlExternalInterop::isDepthInternalFormat(internalFmt)
                ? GlExternalInterop::kGL_DEPTH_COMPONENT
                : GlExternalInterop::kGL_RED;
            pixType = GlExternalInterop::kGL_FLOAT;
        }
        gl.glGetTexImage(GlExternalInterop::kGL_TEXTURE_2D, 0, pixFmt, pixType, _buffer.data());

        gl.glPixelStorei(GlExternalInterop::kGL_PACK_ROW_LENGTH, prevPackRow);
        gl.glPixelStorei(GlExternalInterop::kGL_PACK_ALIGNMENT, prevPackAlign);
        gl.glBindBuffer(GlExternalInterop::kGL_PIXEL_PACK_BUFFER, static_cast<GlExternalInterop::GLuint>(prevPackPbo));
        gl.glBindTexture(GlExternalInterop::kGL_TEXTURE_2D, static_cast<GlExternalInterop::GLuint>(prevTex));
        _cpuValid = true;
    }

    HdRadeonRenderParam* _param = nullptr;
    mutable std::mutex _mutex;
    std::vector<uint8_t> _buffer;
    unsigned int _width = 0;
    unsigned int _height = 0;
    unsigned int _depth = 0;
    HdFormat _format = HdFormatInvalid;
    bool _multiSampled = false;
    bool _cpuValid = false;
    bool _gpuValid = false;
    bool _gpuIsDepth = false;
    HgiTextureHandle _gpuTex;
    GlExternalInterop::GLuint _extMemObj = 0;
    GlExternalInterop::GLuint _extPbo = 0;
    uint64_t _importedGen = 0;
    bool _importedIsDepth = false;
    std::atomic<int> _mappers{0};
    std::atomic<bool> _converged{false};
};

// ── HdRadeonRenderPass ───────────────────────────────────────────────────────
class HdRadeonRenderPass final : public HdRenderPass {
public:
    HdRadeonRenderPass(
        HdRenderIndex* index,
        HdRprimCollection const& collection,
        HdRadeonRenderParam* param)
        : HdRenderPass(index, collection), _param(param) {}
    ~HdRadeonRenderPass() override = default;

    bool IsConverged() const override { return _converged; }

protected:
    void _Execute(
        HdRenderPassStateSharedPtr const& renderPassState,
        TfTokenVector const& /*renderTags*/) override {
        if (!renderPassState || !_param) return;

        const HdRenderPassAovBindingVector& bindings = renderPassState->GetAovBindings();
        HdRadeonRenderBuffer* colorBuf = nullptr;
        HdRadeonRenderBuffer* depthBuf = nullptr;
        HdRadeonRenderBuffer* cameraDepthBuf = nullptr;
        HdRadeonRenderBuffer* normalBuf = nullptr;
        HdRadeonRenderBuffer* albedoBuf = nullptr;
        HdRadeonRenderBuffer* primIdBuf = nullptr;
        HdRadeonRenderBuffer* instanceIdBuf = nullptr;
        for (const auto& b : bindings) {
            if (!b.renderBuffer) continue;
            auto* rb = dynamic_cast<HdRadeonRenderBuffer*>(b.renderBuffer);
            if (!rb) continue;
            if (b.aovName == HdAovTokens->color) {
                colorBuf = rb;
            } else if (b.aovName == HdAovTokens->depth) {
                depthBuf = rb;
            } else if (b.aovName == HdAovTokens->cameraDepth) {
                cameraDepthBuf = rb;
            } else if (b.aovName == HdAovTokens->normal || b.aovName == HdAovTokens->Neye) {
                normalBuf = rb;
            } else if (b.aovName == HdAovTokens->primId) {
                primIdBuf = rb;
            } else if (b.aovName == HdAovTokens->instanceId) {
                instanceIdBuf = rb;
            } else if (b.aovName == TfToken("albedo")) {
                albedoBuf = rb;
            }
        }
        HdRadeonRenderBuffer* primaryBuf = colorBuf
            ? colorBuf
            : (depthBuf ? depthBuf
            : (cameraDepthBuf ? cameraDepthBuf
            : (normalBuf ? normalBuf
            : (albedoBuf ? albedoBuf
            : (primIdBuf ? primIdBuf : instanceIdBuf)))));
        if (!primaryBuf) return;

        auto markAllConverged = [&](bool c) {
            if (colorBuf) colorBuf->SetConverged(c);
            if (depthBuf) depthBuf->SetConverged(c);
            if (cameraDepthBuf) cameraDepthBuf->SetConverged(c);
            if (normalBuf) normalBuf->SetConverged(c);
            if (albedoBuf) albedoBuf->SetConverged(c);
            if (primIdBuf) primIdBuf->SetConverged(c);
            if (instanceIdBuf) instanceIdBuf->SetConverged(c);
        };

        const uint32_t width = primaryBuf->GetWidth();
        const uint32_t height = primaryBuf->GetHeight();
        if (width == 0 || height == 0) return;

        std::lock_guard<std::mutex> lock(_param->mutex);
        auto* engine = _param->getOrCreateEngineLocked();
        if (!engine) {
            markAllConverged(true);
            _converged = true;
            return;
        }

        _param->syncSceneToGpuLocked();

        const GfMatrix4d worldToView = renderPassState->GetWorldToViewMatrix();
        const GfMatrix4d proj = renderPassState->GetProjectionMatrix();
        const GfMatrix4d viewToWorld = worldToView.GetInverse();
        const GfMatrix4d invProj = proj.GetInverse();
        const GfMatrix4d viewProj = worldToView * proj;

        const HdCamera* hdCam = renderPassState->GetCamera();
        const bool isOrtho = (hdCam && hdCam->GetProjection() == HdCamera::Orthographic) ||
                             (std::abs(proj[3][3] - 1.0) < 1e-4 && std::abs(proj[2][3]) < 1e-4);
        float apertureRadius = 0.0f;
        float focusDistance = 1.0f;
        float orthoPixelWidth = 0.0f;
        if (isOrtho) {
            orthoPixelWidth = static_cast<float>(2.0 / (std::max(std::abs(proj[0][0]), 1e-6) * double(width)));
        } else if (hdCam) {
            const float fStop = hdCam->GetFStop();
            const float focalLen = hdCam->GetFocalLength();
            const float fDist = hdCam->GetFocusDistance();
            if (fStop > 1e-4f && focalLen > 1e-5f && fDist > 1e-3f) {
                focusDistance = fDist;
                apertureRadius = std::clamp(0.5f * focalLen / fStop, 0.0f, 0.5f * fDist);
            }
        }

        // Read OpenCV lens distortion (OmniLensDistortionOpenCvFisheyeAPI / OpenCvPinholeAPI)
        // and clippingRange from the active USD Camera prim via UsdUtilsStageCache.
        radeon_pt::CameraDistortion camDist{};
        float nearClip = 0.001f;
        float farClip = 1e5f;
        if (hdCam) {
            const GfRange1f clipR = hdCam->GetClippingRange();
            if (!clipR.IsEmpty()) {
                if (std::isfinite(clipR.GetMin()) && clipR.GetMin() > 1e-5f) nearClip = clipR.GetMin();
                if (std::isfinite(clipR.GetMax()) && clipR.GetMax() > nearClip + 1e-3f) farClip = std::min(clipR.GetMax(), 1e5f);
            }
            if (!isOrtho) {
                const SdfPath camId = hdCam->GetId();
                if (!camId.IsEmpty()) {
                    const auto cachedStages = UsdUtilsStageCache::Get().GetAllStages();
                    for (const UsdStageRefPtr& stage : cachedStages) {
                        if (!stage) continue;
                        const UsdPrim camPrim = stage->GetPrimAtPath(camId);
                        if (!camPrim) continue;
                        std::string modelStr;
                        if (UsdAttribute mAttr = camPrim.GetAttribute(TfToken("omni:lensdistortion:model"))) {
                            VtValue mv;
                            if (mAttr.Get(&mv)) {
                                if (mv.IsHolding<std::string>()) modelStr = mv.UncheckedGet<std::string>();
                                else if (mv.IsHolding<TfToken>()) modelStr = mv.UncheckedGet<TfToken>().GetString();
                            }
                        }
                        if (modelStr == "opencvPinhole" || modelStr == "opencvFisheye") {
                            const std::string pfx = (modelStr == "opencvFisheye")
                                ? "omni:lensdistortion:opencvFisheye:"
                                : "omni:lensdistortion:opencvPinhole:";
                            auto readCamFloat = [&](const char* suffix, float defVal) -> float {
                                UsdAttribute a = camPrim.GetAttribute(TfToken(pfx + suffix));
                                if (!a) return defVal;
                                VtValue v;
                                if (!a.Get(&v)) return defVal;
                                if (v.IsHolding<float>()) return v.UncheckedGet<float>();
                                if (v.IsHolding<double>()) return float(v.UncheckedGet<double>());
                                if (v.IsHolding<int>()) return float(v.UncheckedGet<int>());
                                return defVal;
                            };
                            camDist.model = (modelStr == "opencvFisheye") ? 2 : 1;
                            camDist.fx = readCamFloat("fx", 0.0f);
                            camDist.fy = readCamFloat("fy", 0.0f);
                            camDist.cx = readCamFloat("cx", float(width) * 0.5f);
                            camDist.cy = readCamFloat("cy", float(height) * 0.5f);
                            camDist.k1 = readCamFloat("k1", 0.0f);
                            camDist.k2 = readCamFloat("k2", 0.0f);
                            camDist.k3 = readCamFloat("k3", 0.0f);
                            camDist.k4 = readCamFloat("k4", 0.0f);
                            if (camDist.model == 1) {
                                camDist.k5 = readCamFloat("k5", 0.0f);
                                camDist.k6 = readCamFloat("k6", 0.0f);
                                camDist.p1 = readCamFloat("p1", 0.0f);
                                camDist.p2 = readCamFloat("p2", 0.0f);
                            }
                            camDist.srcWidth = readCamFloat("nominalWidth", 0.0f);
                            camDist.srcHeight = readCamFloat("nominalHeight", 0.0f);
                            if (UsdAttribute szAttr = camPrim.GetAttribute(TfToken(pfx + "imageSize"))) {
                                VtValue szV;
                                if (szAttr.Get(&szV)) {
                                    if (szV.IsHolding<GfVec2i>()) {
                                        const GfVec2i sz = szV.UncheckedGet<GfVec2i>();
                                        if (sz[0] > 0 && sz[1] > 0) {
                                            camDist.srcWidth = float(sz[0]);
                                            camDist.srcHeight = float(sz[1]);
                                        }
                                    } else if (szV.IsHolding<GfVec2f>()) {
                                        const GfVec2f sz = szV.UncheckedGet<GfVec2f>();
                                        if (sz[0] > 0.0f && sz[1] > 0.0f) {
                                            camDist.srcWidth = sz[0];
                                            camDist.srcHeight = sz[1];
                                        }
                                    }
                                }
                            }
                            if (camDist.fx <= 1e-4f || camDist.fy <= 1e-4f) {
                                camDist.model = 0;
                            }
                        }
                        break;
                    }
                }
            }
        }
        engine->setCameraDistortion(camDist);
        engine->setCameraClipRange(nearClip, farClip);

        float invView16[16], invProj16[16], viewProj16[16];
        gfMatrix4dToGlslMat4(viewToWorld, invView16);
        gfMatrix4dToGlslMat4(invProj, invProj16);
        gfMatrix4dToGlslMat4(viewProj, viewProj16);

        // Compare float matrices with 1e-5f tolerance so double-precision LSB recompute jitter
        // that disappears after float conversion never triggers false progressive resets.
        auto mat4Close = [](const GfMatrix4d& a, const GfMatrix4d& b) {
            const double* pa = a.GetArray();
            const double* pb = b.GetArray();
            for (int i = 0; i < 16; ++i) {
                if (std::abs(float(pa[i]) - float(pb[i])) > 1e-5f) return false;
            }
            return true;
        };
        if (!mat4Close(worldToView, _lastWorldToView) || !mat4Close(proj, _lastProj) ||
            width != _lastWidth || height != _lastHeight ||
            isOrtho != _lastIsOrtho ||
            std::abs(apertureRadius - _lastApertureRadius) > 1e-6f ||
            std::abs(focusDistance - _lastFocusDistance) > 1e-4f) {
            const bool invalidateHist = (isOrtho != _lastIsOrtho) || (apertureRadius > 1e-6f);
            engine->resetAccumulation(invalidateHist);
            _lastWorldToView = worldToView;
            _lastProj = proj;
            _lastWidth = width;
            _lastHeight = height;
            _lastIsOrtho = isOrtho;
            _lastApertureRadius = apertureRadius;
            _lastFocusDistance = focusDistance;
            _converged = false;
        }

        const int maxSamples = std::max(_param->maxSamples.load(), 1);
        if (static_cast<int>(engine->stats().accumulatedSamples) >= maxSamples) {
            _converged = true;
            markAllConverged(true);
            return;
        }

        const size_t nPix = size_t(width) * size_t(height);
        const bool directHalf = (colorBuf != nullptr) && (colorBuf->GetFormat() == HdFormatFloat16Vec4);

        auto& glInterop = GlExternalInterop::instance();
        const bool glLoaded = glInterop.ensureLoaded();
        const bool glCtx = glLoaded && glInterop.hasCurrentContext();
        const bool glContextReady = engine->extMemFdSupported() && glCtx;
        const bool tryZeroCopyColor = glContextReady && colorBuf && directHalf && colorBuf->CanUseZeroCopy();
        // Depth zero-copy copies directly from trace-resolution depthBuf_; require native scale to avoid dimension mismatch.
        const bool tryZeroCopyDepth = glContextReady && depthBuf && depthBuf->CanUseZeroCopy() && (engine->renderScale() >= 0.999f);
        if (_param->logStats.load() && !_param->zeroCopyLogged.load() && !tryZeroCopyColor) {
            static std::atomic<bool> diagLogged{false};
            if (!diagLogged.exchange(true)) {
                std::cerr << "[HdRadeonPathTracer][ZC-DIAG] hgi=" << (_param->hgi ? "yes" : "null")
                          << " zcEn=" << _param->zeroCopyEnabled.load()
                          << " vkFd=" << engine->extMemFdSupported()
                          << " glLoaded=" << glLoaded
                          << " glCtx=" << glCtx
                          << " directHalf=" << directHalf
                          << " colorFmt=" << (colorBuf ? int(colorBuf->GetFormat()) : -1)
                          << "\n";
            }
        }

        // Zero-intermediate-scratch direct write when CPU readback is used;
        // when zero-copy is active, skip allocating/touching CPU buffers unless OIDN runs.
        uint16_t* directHalfPtr = (colorBuf && directHalf && !tryZeroCopyColor)
            ? static_cast<uint16_t*>(colorBuf->RawDataForFormat(HdFormatFloat16Vec4, width, height))
            : nullptr;
        float* directLinearPtr = (colorBuf && !directHalf)
            ? static_cast<float*>(colorBuf->RawDataForFormat(HdFormatFloat32Vec4, width, height))
            : nullptr;
        float* directDepthPtr = (depthBuf && !tryZeroCopyDepth)
            ? static_cast<float*>(depthBuf->RawDataForFormat(HdFormatFloat32, width, height))
            : nullptr;
        float* directCamDepthPtr = cameraDepthBuf
            ? static_cast<float*>(cameraDepthBuf->RawDataForFormat(HdFormatFloat32, width, height))
            : nullptr;
        float* directNormalPtr = normalBuf
            ? static_cast<float*>(normalBuf->RawDataForFormat(HdFormatFloat32Vec4, width, height))
            : nullptr;
        float* directAlbedoPtr = albedoBuf
            ? static_cast<float*>(albedoBuf->RawDataForFormat(HdFormatFloat32Vec4, width, height))
            : nullptr;
        int32_t* directPrimIdPtr = primIdBuf
            ? static_cast<int32_t*>(primIdBuf->RawDataForFormat(HdFormatInt32, width, height))
            : nullptr;
        int32_t* directInstIdPtr = instanceIdBuf
            ? static_cast<int32_t*>(instanceIdBuf->RawDataForFormat(HdFormatInt32, width, height))
            : nullptr;

        const uint32_t spp = static_cast<uint32_t>(std::max(_param->samplesPerFrame.load(), 1));
        const uint32_t bounces = static_cast<uint32_t>(std::clamp(_param->maxBounces.load(), 1, 10));
        const float exposure = _param->exposure.load();
        const bool enableDenoise = _param->denoiseEnabled.load();
        const bool oidnExpected = engine->willRunOidn(spp, enableDenoise, static_cast<uint32_t>(maxSamples));

        if (colorBuf) {
            if (directHalf && !directHalfPtr && (!tryZeroCopyColor || oidnExpected)) {
                _halfRgbaScratch.resize(nPix * 4u);
            } else if (!directHalf && !directLinearPtr) {
                _linearRgbaScratch.resize(nPix * 4u);
            }
        }
        if (depthBuf && !tryZeroCopyDepth && !directDepthPtr) _depthScratch.resize(nPix);
        if (cameraDepthBuf && !directCamDepthPtr) _linearDepthScratch.resize(nPix);
        if (normalBuf && !directNormalPtr) _normalScratch.resize(nPix * 4u);
        if (albedoBuf && !directAlbedoPtr) _albedoScratch.resize(nPix * 4u);
        if (primIdBuf && !directPrimIdPtr) _primIdScratch.resize(nPix);
        if (instanceIdBuf && !directInstIdPtr) _instanceIdScratch.resize(nPix);

        const int upMode = _param->stageUpAxis.load();
        bool zUp = true;
        if (upMode == 0) {
            zUp = false;
        } else if (upMode == 1) {
            zUp = true;
        } else {
            // Auto-detect stage up-axis: explicit DomeLight_1 Z-offset wins, else camera world-up axis
            if (_param->activeDomeHasZOffset) {
                zUp = true;
            } else {
                const GfVec3d camUp = viewToWorld.TransformDir(GfVec3d(0.0, 1.0, 0.0));
                zUp = !(std::abs(camUp[1]) > std::abs(camUp[2]) + 0.15);
            }
        }

        // Hydra HdRenderBuffer uses bottom-left (OpenGL) origin -> flipY = true.
        // Interactive frames skip CPU readback completely and sync via Vulkan<->OpenGL VRAM interop!
        bool oidnRan = false;
        engine->renderPass(
            width, height,
            invView16, invProj16, viewProj16,
            spp, bounces,
            /*flipY=*/true,
            zUp,
            exposure,
            /*outRgba8=*/nullptr,
            (depthBuf && !tryZeroCopyDepth) ? (directDepthPtr ? directDepthPtr : _depthScratch.data()) : nullptr,
            enableDenoise,
            (colorBuf && !directHalf) ? (directLinearPtr ? directLinearPtr : _linearRgbaScratch.data()) : nullptr,
            static_cast<uint32_t>(maxSamples),
            (colorBuf && directHalf && (!tryZeroCopyColor || oidnExpected))
                ? (directHalfPtr ? directHalfPtr : _halfRgbaScratch.data())
                : nullptr,
            normalBuf ? (directNormalPtr ? directNormalPtr : _normalScratch.data()) : nullptr,
            albedoBuf ? (directAlbedoPtr ? directAlbedoPtr : _albedoScratch.data()) : nullptr,
            primIdBuf ? (directPrimIdPtr ? directPrimIdPtr : _primIdScratch.data()) : nullptr,
            instanceIdBuf ? (directInstIdPtr ? directInstIdPtr : _instanceIdScratch.data()) : nullptr,
            cameraDepthBuf ? (directCamDepthPtr ? directCamDepthPtr : _linearDepthScratch.data()) : nullptr,
            isOrtho,
            apertureRadius,
            focusDistance,
            orthoPixelWidth,
            /*skipCpuColorReadback=*/tryZeroCopyColor,
            /*skipCpuDepthReadback=*/tryZeroCopyDepth,
            &oidnRan);

        if (colorBuf) {
            if (tryZeroCopyColor) {
                bool gpuSynced = false;
                if (oidnRan) {
                    gpuSynced = colorBuf->UploadHalfRgba4ToGpu(_halfRgbaScratch.data(), width, height);
                    if (!gpuSynced) {
                        colorBuf->WriteHalfRgba4(_halfRgbaScratch.data(), width, height);
                    }
                } else {
                    gpuSynced = colorBuf->SyncFromExternalBuffer(*engine, /*isDepth=*/false);
                    if (!gpuSynced) {
                        // Driver rejected external memory import: disable zero-copy cleanly for future frames
                        _param->zeroCopyEnabled.store(false);
                    }
                }
            } else if (directHalf && !directHalfPtr) {
                colorBuf->WriteHalfRgba4(_halfRgbaScratch.data(), width, height);
            } else if (!directHalf && !directLinearPtr) {
                colorBuf->WriteLinearRgba4(_linearRgbaScratch.data(), width, height);
            }
        }
        if (depthBuf) {
            if (tryZeroCopyDepth) {
                if (!depthBuf->SyncFromExternalBuffer(*engine, /*isDepth=*/true)) {
                    _param->zeroCopyEnabled.store(false);
                }
            } else if (!directDepthPtr) {
                depthBuf->WriteDepth(_depthScratch.data(), width, height);
            }
        }
        if (cameraDepthBuf && !directCamDepthPtr) cameraDepthBuf->WriteDepth(_linearDepthScratch.data(), width, height);
        if (normalBuf && !directNormalPtr) normalBuf->WriteVec4(_normalScratch.data(), width, height);
        if (albedoBuf && !directAlbedoPtr) albedoBuf->WriteVec4(_albedoScratch.data(), width, height);
        if (primIdBuf && !directPrimIdPtr) primIdBuf->WriteInt32(_primIdScratch.data(), width, height);
        if (instanceIdBuf && !directInstIdPtr) instanceIdBuf->WriteInt32(_instanceIdScratch.data(), width, height);

        if (_param->logStats.load()) {
            const auto& st = engine->stats();
            std::cerr << "[HdRadeonPathTracer][STATS] "
                      << width << "x" << height
                      << " spp=" << st.accumulatedSamples
                      << " ms=" << st.lastRenderMs
                      << " mrays=" << st.mraysPerSec
                      << " blasBuilds=" << st.blasBuilds
                      << " tlasOnlyUpdates=" << st.tlasOnlyUpdates
                      << " textures=" << st.textureCount
                      << " mdlMats=" << _param->mdlMaterialsSynced.load(std::memory_order_relaxed)
                      << " mdlFiles=" << _param->mdlFilesParsed.load(std::memory_order_relaxed)
                      << " hdri=" << (st.hasHdriEnv ? 1 : 0)
                      << " denoiser=" << st.denoiserBackend
                      << "\n";
        }

        _converged = static_cast<int>(engine->stats().accumulatedSamples) >= maxSamples;
        markAllConverged(_converged);
    }

private:
    HdRadeonRenderParam* _param = nullptr;
    GfMatrix4d _lastWorldToView{0.0};
    GfMatrix4d _lastProj{0.0};
    uint32_t _lastWidth = 0;
    uint32_t _lastHeight = 0;
    bool _lastIsOrtho = false;
    float _lastApertureRadius = 0.0f;
    float _lastFocusDistance = 1.0f;
    bool _converged = false;
    std::vector<uint16_t> _halfRgbaScratch;
    std::vector<float> _linearRgbaScratch;
    std::vector<float> _depthScratch;
    std::vector<float> _linearDepthScratch;
    std::vector<float> _normalScratch;
    std::vector<float> _albedoScratch;
    std::vector<int32_t> _primIdScratch;
    std::vector<int32_t> _instanceIdScratch;
};

// ── HdRadeonRenderDelegate ───────────────────────────────────────────────────
class HdRadeonRenderDelegate final : public HdRenderDelegate {
public:
    HdRadeonRenderDelegate() { _init(); }
    explicit HdRadeonRenderDelegate(HdRenderSettingsMap const& settingsMap)
        : HdRenderDelegate(settingsMap) {
        _init();
        for (const auto& [k, v] : settingsMap) {
            SetRenderSetting(k, v);
        }
    }
    ~HdRadeonRenderDelegate() override = default;

    void SetDrivers(HdDriverVector const& drivers) override {
        for (HdDriver* d : drivers) {
            if (!d || d->name != HgiTokens->renderDriver) continue;
            if (d->driver.IsHolding<Hgi*>()) {
                Hgi* hgi = d->driver.UncheckedGet<Hgi*>();
                if (hgi && hgi->GetAPIName() == HgiTokens->OpenGL) {
                    _renderParam->hgi = hgi;
                }
            }
        }
    }

    const TfTokenVector& GetSupportedRprimTypes() const override {
        static const TfTokenVector types{
            HdPrimTypeTokens->mesh,
            HdPrimTypeTokens->basisCurves,
            HdPrimTypeTokens->points,
        };
        return types;
    }

    const TfTokenVector& GetSupportedSprimTypes() const override {
        static const TfTokenVector types{
            HdPrimTypeTokens->camera,
            HdPrimTypeTokens->extComputation,
            HdPrimTypeTokens->material,
            HdPrimTypeTokens->distantLight,
            HdPrimTypeTokens->sphereLight,
            HdPrimTypeTokens->rectLight,
            HdPrimTypeTokens->diskLight,
            HdPrimTypeTokens->cylinderLight,
            TfToken("portalLight"),
            HdPrimTypeTokens->pluginLight,
            HdPrimTypeTokens->domeLight,
            HdPrimTypeTokens->simpleLight,
        };
        return types;
    }

    const TfTokenVector& GetSupportedBprimTypes() const override {
        static const TfTokenVector types{HdPrimTypeTokens->renderBuffer};
        return types;
    }

    HdRenderParam* GetRenderParam() const override { return _renderParam.get(); }
    HdResourceRegistrySharedPtr GetResourceRegistry() const override { return _resourceRegistry; }

    HdRenderSettingDescriptorList GetRenderSettingDescriptors() const override {
        return {
            {"Quality Preset", _settingTokens->qualityPreset, VtValue(std::string("balanced"))},
            {"Samples Per Frame", _settingTokens->samplesPerFrame, VtValue(4)},
            {"Max Samples", _settingTokens->maxSamples, VtValue(128)},
            {"Max Bounces", _settingTokens->maxBounces, VtValue(6)},
            {"Exposure", _settingTokens->exposure, VtValue(1.0f)},
            {"A-Trous Denoiser", _settingTokens->denoise, VtValue(true)},
            {"Stage Up Axis", _settingTokens->stageUpAxis, VtValue(std::string("auto"))},
            {"Render Scale", _settingTokens->renderScale, VtValue(1.0f)},
            {"ReSTIR-GI", _settingTokens->restirGi, VtValue(true)},
            {"Denoiser Mode", _settingTokens->denoiserMode, VtValue(std::string("auto"))},
            {"OIDN Quality", _settingTokens->oidnQuality, VtValue(std::string("balanced"))},
            {"FXAA", _settingTokens->fxaa, VtValue(true)},
        };
    }

    void SetRenderSetting(TfToken const& key, VtValue const& value) override {
        HdRenderDelegate::SetRenderSetting(key, value);
        if (key == _settingTokens->qualityPreset) {
            std::string s;
            if (value.IsHolding<std::string>()) s = value.UncheckedGet<std::string>();
            else if (value.IsHolding<TfToken>()) s = value.UncheckedGet<TfToken>().GetString();
            if (!s.empty()) {
                std::lock_guard<std::mutex> lock(_renderParam->mutex);
                _renderParam->applyQualityPreset(s);
            }
        } else if (key == _settingTokens->samplesPerFrame && value.IsHolding<int>()) {
            _renderParam->samplesPerFrame.store(std::max(value.UncheckedGet<int>(), 1));
        } else if (key == _settingTokens->maxSamples && value.IsHolding<int>()) {
            _renderParam->maxSamples.store(std::max(value.UncheckedGet<int>(), 1));
        } else if (key == _settingTokens->maxBounces && value.IsHolding<int>()) {
            _renderParam->maxBounces.store(std::clamp(value.UncheckedGet<int>(), 1, 10));
        } else if (key == _settingTokens->exposure) {
            if (value.IsHolding<float>()) _renderParam->exposure.store(value.UncheckedGet<float>());
            else if (value.IsHolding<double>()) _renderParam->exposure.store(float(value.UncheckedGet<double>()));
        } else if (key == _settingTokens->denoise) {
            if (value.IsHolding<bool>()) _renderParam->denoiseEnabled.store(value.UncheckedGet<bool>());
            else if (value.IsHolding<int>()) _renderParam->denoiseEnabled.store(value.UncheckedGet<int>() != 0);
        } else if (key == _settingTokens->stageUpAxis) {
            std::string s;
            if (value.IsHolding<std::string>()) s = toLowerCopy(value.UncheckedGet<std::string>());
            else if (value.IsHolding<TfToken>()) s = toLowerCopy(value.UncheckedGet<TfToken>().GetString());
            if (s == "y") _renderParam->stageUpAxis.store(0);
            else if (s == "z") _renderParam->stageUpAxis.store(1);
            else if (s == "auto") _renderParam->stageUpAxis.store(2);
        } else if (key == _settingTokens->renderScale) {
            float sc = 1.0f;
            if (value.IsHolding<float>()) sc = value.UncheckedGet<float>();
            else if (value.IsHolding<double>()) sc = float(value.UncheckedGet<double>());
            if (std::isfinite(sc)) {
                sc = std::clamp(sc, 0.5f, 1.0f);
                _renderParam->renderScale.store(sc);
                std::lock_guard<std::mutex> lock(_renderParam->mutex);
                if (_renderParam->engine) _renderParam->engine->setRenderScale(sc);
            }
        } else if (key == _settingTokens->restirGi) {
            bool en = true;
            if (value.IsHolding<bool>()) en = value.UncheckedGet<bool>();
            else if (value.IsHolding<int>()) en = (value.UncheckedGet<int>() != 0);
            std::lock_guard<std::mutex> lock(_renderParam->mutex);
            _renderParam->hasRestirGiOverride = true;
            _renderParam->restirGiOverride = en;
            if (_renderParam->engine) _renderParam->engine->setRestirGiEnabled(en);
        } else if (key == _settingTokens->denoiserMode) {
            std::string s;
            if (value.IsHolding<std::string>()) s = toLowerCopy(value.UncheckedGet<std::string>());
            else if (value.IsHolding<TfToken>()) s = toLowerCopy(value.UncheckedGet<TfToken>().GetString());
            if (s == "auto" || s == "oidn" || s == "oidn-always" || s == "atrous" || s == "off") {
                std::lock_guard<std::mutex> lock(_renderParam->mutex);
                _renderParam->denoiserModeOverride = s;
                if (_renderParam->engine) _renderParam->engine->setDenoiserMode(s);
            }
        } else if (key == _settingTokens->oidnQuality) {
            std::string s;
            if (value.IsHolding<std::string>()) s = toLowerCopy(value.UncheckedGet<std::string>());
            else if (value.IsHolding<TfToken>()) s = toLowerCopy(value.UncheckedGet<TfToken>().GetString());
            if (s == "fast" || s == "balanced" || s == "high") {
                std::lock_guard<std::mutex> lock(_renderParam->mutex);
                _renderParam->oidnQualityOverride = s;
                if (_renderParam->engine) _renderParam->engine->setOidnQuality(s);
            }
        } else if (key == _settingTokens->fxaa) {
            bool en = true;
            if (value.IsHolding<bool>()) en = value.UncheckedGet<bool>();
            else if (value.IsHolding<int>()) en = (value.UncheckedGet<int>() != 0);
            std::lock_guard<std::mutex> lock(_renderParam->mutex);
            _renderParam->hasFxaaOverride = true;
            _renderParam->fxaaOverride = en;
            if (_renderParam->engine) _renderParam->engine->setFxaaEnabled(en);
        }
    }

    TfTokenVector GetMaterialRenderContexts() const override {
        static const TfTokenVector contexts = {
            TfToken("mtlx"),
            TfToken("glslfx"),
        };
        return contexts;
    }

    VtDictionary GetRenderStats() const override {
        VtDictionary stats;
        std::lock_guard<std::mutex> lock(_renderParam->mutex);
        if (_renderParam->engine) {
            const auto& st = _renderParam->engine->stats();
            stats["renderer"] = VtValue(std::string("Radeon Path Tracer v8.0 (Vulkan VK_KHR_ray_query)"));
            stats["qualityPreset"] = VtValue(_renderParam->qualityPreset);
            stats["device"] = VtValue(st.deviceName);
            stats["accumulatedSamples"] = VtValue(static_cast<int>(st.accumulatedSamples));
            stats["lastRenderMs"] = VtValue(st.lastRenderMs);
            stats["mraysPerSec"] = VtValue(st.mraysPerSec);
            stats["triangleCount"] = VtValue(static_cast<int>(st.triangleCount));
            stats["blasBuilds"] = VtValue(static_cast<int>(st.blasBuilds));
            stats["tlasOnlyUpdates"] = VtValue(static_cast<int>(st.tlasOnlyUpdates));
            stats["blasRefits"] = VtValue(static_cast<int>(st.blasRefits));
            stats["blasUncompactedBytes"] = VtValue(static_cast<int64_t>(st.blasUncompactedBytes));
            stats["blasCompactedBytes"] = VtValue(static_cast<int64_t>(st.blasCompactedBytes));
            stats["renderScale"] = VtValue(st.renderScale);
            stats["isIntegratedGpu"] = VtValue(st.isIntegratedGpu);
            stats["textureCount"] = VtValue(static_cast<int>(st.textureCount));
            stats["mdlMaterialsSynced"] = VtValue(static_cast<int>(_renderParam->mdlMaterialsSynced.load()));
            stats["mdlFilesParsed"] = VtValue(static_cast<int>(_renderParam->mdlFilesParsed.load()));
            stats["hasHdriEnv"] = VtValue(st.hasHdriEnv);
            stats["denoiser"] = VtValue(st.denoiserBackend);
            stats["radianceCacheActive"] = VtValue(st.radianceCacheActive);
            stats["taauActive"] = VtValue(st.taauActive);
            stats["postFxActive"] = VtValue(st.postFxActive);
            stats["wavefrontActive"] = VtValue(st.wavefrontActive);
            stats["restirSpecActive"] = VtValue(st.restirSpecActive);
            stats["neuralWmmaSupported"] = VtValue(st.neuralWmmaSupported);
            stats["neuralDenoiseActive"] = VtValue(st.neuralDenoiseActive);
            stats["zeroCopyInterop"] = VtValue(
                _renderParam->hgi != nullptr && _renderParam->zeroCopyEnabled.load() &&
                _renderParam->engine->extMemFdSupported());
        }
        return stats;
    }

    HdAovDescriptor GetDefaultAovDescriptor(TfToken const& name) const override {
        if (name == HdAovTokens->color) {
            return HdAovDescriptor(HdFormatFloat16Vec4, false, VtValue(GfVec4f(0.0f, 0.0f, 0.0f, 1.0f)));
        }
        if (name == HdAovTokens->depth || name == HdAovTokens->cameraDepth) {
            return HdAovDescriptor(HdFormatFloat32, false, VtValue(1.0f));
        }
        if (name == HdAovTokens->normal || name == HdAovTokens->Neye) {
            return HdAovDescriptor(HdFormatFloat32Vec4, false, VtValue(GfVec4f(0.0f, 0.0f, 0.0f, 0.0f)));
        }
        if (name == TfToken("albedo")) {
            return HdAovDescriptor(HdFormatFloat32Vec4, false, VtValue(GfVec4f(0.0f, 0.0f, 0.0f, 1.0f)));
        }
        if (name == HdAovTokens->primId || name == HdAovTokens->instanceId) {
            return HdAovDescriptor(HdFormatInt32, false, VtValue(-1));
        }
        return HdAovDescriptor();
    }

    HdRenderPassSharedPtr CreateRenderPass(
        HdRenderIndex* index,
        HdRprimCollection const& collection) override {
        return std::make_shared<HdRadeonRenderPass>(index, collection, _renderParam.get());
    }

    HdInstancer* CreateInstancer(HdSceneDelegate* delegate, SdfPath const& id) override {
        return new HdRadeonInstancer(delegate, id);
    }
    void DestroyInstancer(HdInstancer* instancer) override { delete instancer; }

    HdRprim* CreateRprim(TfToken const& typeId, SdfPath const& rprimId) override {
        if (typeId == HdPrimTypeTokens->mesh) {
            return new HdRadeonMesh(rprimId);
        }
        if (typeId == HdPrimTypeTokens->basisCurves) {
            return new HdRadeonBasisCurves(rprimId);
        }
        if (typeId == HdPrimTypeTokens->points) {
            return new HdRadeonPoints(rprimId);
        }
        return nullptr;
    }
    void DestroyRprim(HdRprim* rprim) override { delete rprim; }

    HdSprim* CreateSprim(TfToken const& typeId, SdfPath const& sprimId) override {
        if (typeId == HdPrimTypeTokens->camera) return new HdCamera(sprimId);
        if (typeId == HdPrimTypeTokens->extComputation) return new HdExtComputation(sprimId);
        if (typeId == HdPrimTypeTokens->material) return new HdRadeonMaterial(sprimId);
        if (typeId == HdPrimTypeTokens->distantLight ||
            typeId == HdPrimTypeTokens->sphereLight ||
            typeId == HdPrimTypeTokens->rectLight ||
            typeId == HdPrimTypeTokens->diskLight ||
            typeId == HdPrimTypeTokens->cylinderLight ||
            typeId == TfToken("portalLight") ||
            typeId == HdPrimTypeTokens->pluginLight ||
            typeId == HdPrimTypeTokens->domeLight ||
            typeId == HdPrimTypeTokens->simpleLight) {
            return new HdRadeonLight(sprimId, typeId);
        }
        return nullptr;
    }
    HdSprim* CreateFallbackSprim(TfToken const& typeId) override {
        return CreateSprim(typeId, SdfPath::EmptyPath());
    }
    void DestroySprim(HdSprim* sprim) override { delete sprim; }

    HdBprim* CreateBprim(TfToken const& typeId, SdfPath const& bprimId) override {
        if (typeId == HdPrimTypeTokens->renderBuffer) {
            return new HdRadeonRenderBuffer(bprimId, _renderParam.get());
        }
        return nullptr;
    }
    HdBprim* CreateFallbackBprim(TfToken const& typeId) override {
        return CreateBprim(typeId, SdfPath::EmptyPath());
    }
    void DestroyBprim(HdBprim* bprim) override { delete bprim; }

    void CommitResources(HdChangeTracker* /*tracker*/) override {}

private:
    void _init() {
        _renderParam = std::make_unique<HdRadeonRenderParam>();
        _resourceRegistry = std::make_shared<HdResourceRegistry>();
        const std::string envPreset = isaac_radeon::envChoice(
            "ISAAC_RADEON_PT_QUALITY",
            "",
            {"realtime", "60fps", "upscale", "interactive", "fast", "low", "balanced", "default", "medium", "high", "quality", "production", "cinematic", "ultra", "reference"},
            "PT_HYDRA");
        if (!envPreset.empty()) {
            _renderParam->applyQualityPreset(envPreset);
        }
        _renderParam->renderScale.store(
            isaac_radeon::envFloat("ISAAC_RADEON_PT_RENDER_SCALE", _renderParam->renderScale.load(), 0.5f, 1.0f, "PT_HYDRA"));
        _renderParam->samplesPerFrame.store(
            isaac_radeon::envInt("ISAAC_RADEON_PT_SPP_PER_FRAME", _renderParam->samplesPerFrame.load(), 1, 64, "PT_HYDRA"));
        _renderParam->maxSamples.store(
            isaac_radeon::envInt("ISAAC_RADEON_PT_MAX_SAMPLES", _renderParam->maxSamples.load(), 1, 4096, "PT_HYDRA"));
        _renderParam->maxBounces.store(
            isaac_radeon::envInt("ISAAC_RADEON_PT_MAX_BOUNCES", _renderParam->maxBounces.load(), 1, 10, "PT_HYDRA"));
        _renderParam->denoiseEnabled.store(
            isaac_radeon::envBool("ISAAC_RADEON_PT_DENOISE", _renderParam->denoiseEnabled.load(), "PT_HYDRA"));
        _renderParam->logStats.store(
            isaac_radeon::envBool("ISAAC_RADEON_PT_LOG_STATS", _renderParam->logStats.load(), "PT_HYDRA"));
        _renderParam->zeroCopyEnabled.store(
            isaac_radeon::envBool("ISAAC_RADEON_PT_ZEROCOPY", _renderParam->zeroCopyEnabled.load(), "PT_HYDRA"));
        const std::string envUp = isaac_radeon::envChoice(
            "ISAAC_RADEON_PT_UP_AXIS",
            "",
            {"y", "z", "auto"},
            "PT_HYDRA");
        if (envUp == "y") _renderParam->stageUpAxis.store(0);
        else if (envUp == "z") _renderParam->stageUpAxis.store(1);
        else if (envUp == "auto") _renderParam->stageUpAxis.store(2);
    }

    std::unique_ptr<HdRadeonRenderParam> _renderParam;
    HdResourceRegistrySharedPtr _resourceRegistry;
};

extern "C" __attribute__((visibility("default"))) uint64_t hdRadeonPathTracerAovGeneration(void) {
    std::lock_guard<std::mutex> gLk(gActiveParamMutex);
    auto* param = gActiveRenderParam;
    if (!param) return 0u;
    std::lock_guard<std::mutex> pLk(param->mutex);
    return param->engine ? param->engine->renderTargetGeneration() : 0u;
}

extern "C" __attribute__((visibility("default"))) const char* hdRadeonPathTracerDevicePciBusId(void) {
    static thread_local std::string cachedBdf;
    std::lock_guard<std::mutex> gLk(gActiveParamMutex);
    auto* param = gActiveRenderParam;
    if (!param) return "";
    std::lock_guard<std::mutex> pLk(param->mutex);
    cachedBdf = param->engine ? param->engine->devicePciBusId() : std::string();
    return cachedBdf.c_str();
}

extern "C" __attribute__((visibility("default"))) int hdRadeonPathTracerExportAovFd(
    const char* aovName,
    int* outFd,
    uint64_t* outAllocSize,
    uint64_t* outDataSize,
    uint32_t* outWidth,
    uint32_t* outHeight) {
    if (!aovName || !outFd || !outAllocSize || !outDataSize) return 0;
    *outFd = -1;
    *outAllocSize = 0;
    *outDataSize = 0;
    if (outWidth) *outWidth = 0;
    if (outHeight) *outHeight = 0;

    std::lock_guard<std::mutex> gLk(gActiveParamMutex);
    auto* param = gActiveRenderParam;
    if (!param) return 0;
    std::lock_guard<std::mutex> pLk(param->mutex);
    if (!param->engine || !param->engine->extMemFdSupported()) return 0;

    int fd = -1;
    uint64_t allocSize = 0;
    uint64_t dataSize = 0;
    const std::string aovStr(aovName);
    if (!param->engine->exportAovBufferFd(aovStr, fd, allocSize, dataSize)) {
        return 0;
    }
    *outFd = fd;
    *outAllocSize = allocSize;
    *outDataSize = dataSize;
    if (outWidth) *outWidth = param->engine->aovWidth(aovStr);
    if (outHeight) *outHeight = param->engine->aovHeight(aovStr);
    return 1;
}

} // namespace

// ── HdRadeonRendererPlugin (OpenUSD Plugin Entrypoint) ───────────────────────
class HdRadeonRendererPlugin final : public HdRendererPlugin {
public:
    HdRadeonRendererPlugin() = default;
    ~HdRadeonRendererPlugin() override = default;

    bool IsSupported(
        HdRendererCreateArgs const& /*args*/,
        std::string* reasonWhyNot = nullptr) const override {
        if (reasonWhyNot) reasonWhyNot->clear();
        return true;
    }

    bool IsSupported(bool /*gpuEnabled*/ = true) const override {
        return true;
    }

    HdRenderDelegate* CreateRenderDelegate() override {
        return new HdRadeonRenderDelegate();
    }

    HdRenderDelegate* CreateRenderDelegate(HdRenderSettingsMap const& settingsMap) override {
        return new HdRadeonRenderDelegate(settingsMap);
    }

    void DeleteRenderDelegate(HdRenderDelegate* renderDelegate) override {
        delete renderDelegate;
    }
};

TF_REGISTRY_FUNCTION(TfType) {
    HdRendererPluginRegistry::Define<HdRadeonRendererPlugin>();
}

PXR_NAMESPACE_CLOSE_SCOPE
