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
#include "pxr/base/gf/rotation.h"
#include "pxr/base/gf/vec2f.h"
#include "pxr/base/gf/vec3f.h"
#include "pxr/base/gf/vec3i.h"
#include "pxr/base/gf/vec4f.h"
#include "pxr/base/tf/registryManager.h"
#include "pxr/base/tf/staticTokens.h"
#include "pxr/base/tf/type.h"
#include "pxr/base/vt/array.h"
#include "pxr/base/vt/value.h"
#include "pxr/imaging/hd/aov.h"
#include "pxr/imaging/hd/camera.h"
#include "pxr/imaging/hd/instancer.h"
#include "pxr/imaging/hd/light.h"
#include "pxr/imaging/hd/material.h"
#include "pxr/imaging/hd/mesh.h"
#include "pxr/imaging/hd/meshUtil.h"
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
#include "pxr/imaging/hio/image.h"
#include "pxr/imaging/hio/types.h"
#include "pxr/usd/sdf/assetPath.h"

#include <dlfcn.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

PXR_NAMESPACE_OPEN_SCOPE

namespace {

TF_DEFINE_PRIVATE_TOKENS(
    _settingTokens,
    (samplesPerFrame)
    (maxSamples)
    (maxBounces)
    (exposure)
    (denoise)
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
    const std::vector<uint32_t>& indices) {
    uint64_t h = 14695981039346656037ull;
    h = fnv1aUpdate(h, primId.data(), primId.size());
    const uint64_t counts[4] = {
        positions.size(), normals.size(), uvs.size(), indices.size()
    };
    h = fnv1aUpdate(h, counts, sizeof(counts));
    if (!positions.empty()) h = fnv1aUpdate(h, positions.data(), positions.size() * sizeof(float));
    if (!normals.empty()) h = fnv1aUpdate(h, normals.data(), normals.size() * sizeof(float));
    if (!uvs.empty()) h = fnv1aUpdate(h, uvs.data(), uvs.size() * sizeof(float));
    if (!indices.empty()) h = fnv1aUpdate(h, indices.data(), indices.size() * sizeof(uint32_t));
    return (h == 0ull) ? 1ull : h;
}

inline std::string toLowerCopy(std::string s) {
    for (char& c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

inline bool isLinearHdrExtension(const std::string& path) {
    const std::string ext = toLowerCopy(std::filesystem::path(path).extension().string());
    return ext == ".hdr" || ext == ".exr" || ext == ".pic" || ext == ".pfm";
}

inline std::string extractAssetPathString(const VtValue& v) {
    if (v.IsHolding<SdfAssetPath>()) {
        const auto& ap = v.UncheckedGet<SdfAssetPath>();
        if (!ap.GetResolvedPath().empty()) return ap.GetResolvedPath();
        return ap.GetAssetPath();
    }
    if (v.IsHolding<std::string>()) {
        return v.UncheckedGet<std::string>();
    }
    return {};
}

bool loadTextureHio(
    const std::string& path,
    bool isSrgb,
    bool flipVertical,
    radeon_pt::TextureInput& outTex) {
    if (path.empty() || !std::filesystem::exists(path)) {
        return false;
    }

    HioImageSharedPtr img = HioImage::OpenForReading(
        path,
        /*subimage=*/0,
        /*mip=*/0,
        HioImage::SourceColorSpace::Raw,
        /*suppressErrors=*/true);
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
    std::vector<float> positions;
    std::vector<float> normals;
    std::vector<float> uvs;
    std::vector<uint32_t> indices;
    std::vector<GfMatrix4d> transforms;
    SdfPath materialId;
    GfVec3f displayColor{0.72f, 0.72f, 0.72f};
    bool hasDisplayColor = false;
    bool visible = true;
};

struct LightRecord {
    TfToken typeId;
    GfMatrix4d transform{1.0};
    GfVec3f color{1.0f, 1.0f, 1.0f};
    float intensity = 1.0f;
    float exposure = 0.0f;
    float angleDeg = 0.53f;
    float radius = 0.25f;
    float width = 1.0f;
    float height = 1.0f;
    int32_t hdriTexId = -1;
    bool visible = true;
};

// ── Shared Scene Param & Lazy Vulkan Engine ──────────────────────────────────
class HdRadeonRenderParam final : public HdRenderParam {
public:
    HdRadeonRenderParam() = default;
    ~HdRadeonRenderParam() override = default;

    std::mutex mutex;
    std::map<SdfPath, MeshRecord> meshes;
    std::map<SdfPath, radeon_pt::GpuMaterialData> materials;
    std::map<SdfPath, LightRecord> lights;

    std::vector<radeon_pt::TextureInput> textures;
    std::map<std::string, int32_t> textureCache;
    bool texturesDirty = false;
    int32_t uploadedHdriTexId = -1;

    std::atomic<uint64_t> sceneVersion{1};
    uint64_t uploadedVersion = 0;

    std::unique_ptr<radeon_pt::PathTracerEngine> engine;
    std::string initError;
    bool initAttempted = false;

    std::atomic<int> samplesPerFrame{2};
    std::atomic<int> maxSamples{128};
    std::atomic<int> maxBounces{6};
    std::atomic<float> exposure{1.0f};
    std::atomic<bool> denoiseEnabled{true};
    std::atomic<bool> logStats{false};

    int32_t registerTextureLocked(const std::string& rawPath, bool isSrgb, bool flipVertical) {
        if (rawPath.empty()) return -1;
        const std::string key = rawPath + "|" + (isSrgb ? "1" : "0") + "|" + (flipVertical ? "1" : "0");
        auto it = textureCache.find(key);
        if (it != textureCache.end()) {
            return it->second;
        }
        radeon_pt::TextureInput tex;
        if (!loadTextureHio(rawPath, isSrgb, flipVertical, tex)) {
            textureCache[key] = -1;
            return -1;
        }
        const int32_t id = static_cast<int32_t>(textures.size());
        std::cerr << "[HdRadeonPathTracer] Loaded texture #" << id << ": " << rawPath
                  << " (" << tex.width << "x" << tex.height
                  << (isSrgb ? ", sRGB" : ", Linear") << ")\n";
        textures.push_back(std::move(tex));
        textureCache[key] = id;
        texturesDirty = true;
        return id;
    }

    radeon_pt::PathTracerEngine* getOrCreateEngineLocked() {
        if (!initAttempted) {
            initAttempted = true;
            try {
                const std::string spv = resolveSpirvFile("ISAAC_RADEON_PATHTRACER_SPV", "radeon-pathtracer.comp.spv");
                const std::string denoiseSpv = resolveSpirvFile("ISAAC_RADEON_PATHTRACER_DENOISE_SPV", "radeon-pathtracer-denoise.comp.spv");
                engine = std::make_unique<radeon_pt::PathTracerEngine>(spv, denoiseSpv);
                std::cerr << "[HdRadeonPathTracer] Vulkan Ray-Query v2 initialized on: "
                          << engine->deviceName()
                          << " (SPV: " << spv
                          << ", Denoise: " << (denoiseSpv.empty() ? "off" : denoiseSpv) << ")\n";
            } catch (const std::exception& e) {
                initError = e.what();
                std::cerr << "[HdRadeonPathTracer] Vulkan init failed: " << initError << "\n";
            }
        }
        return engine.get();
    }

    void syncSceneToGpuLocked() {
        const uint64_t curVer = sceneVersion.load();
        if (curVer == uploadedVersion && !texturesDirty) return;
        if (!engine) return;

        // Resolve active HDRI DomeLight texture ID
        int32_t activeHdriTexId = -1;
        for (const auto& [path, lr] : lights) {
            if (!lr.visible) continue;
            if (lr.typeId == HdPrimTypeTokens->domeLight && lr.hdriTexId >= 0) {
                activeHdriTexId = lr.hdriTexId;
                break;
            }
        }

        if (texturesDirty || activeHdriTexId != uploadedHdriTexId) {
            engine->uploadTextures(textures, activeHdriTexId);
            texturesDirty = false;
            uploadedHdriTexId = activeHdriTexId;
        }

        if (curVer == uploadedVersion) return;

        std::vector<radeon_pt::GpuMaterialData> gpuMats;
        std::map<SdfPath, uint32_t> matIndex;
        // Material 0 = default neutral PBR
        gpuMats.push_back(radeon_pt::GpuMaterialData{});
        for (const auto& [path, mat] : materials) {
            matIndex[path] = static_cast<uint32_t>(gpuMats.size());
            gpuMats.push_back(mat);
        }

        std::vector<radeon_pt::MeshInput> gpuMeshes;
        for (const auto& [path, rec] : meshes) {
            if (!rec.visible || rec.positions.empty() || rec.indices.empty()) continue;

            uint32_t mId = 0;
            auto mit = matIndex.find(rec.materialId);
            if (mit != matIndex.end()) {
                mId = mit->second;
            } else if (rec.hasDisplayColor) {
                radeon_pt::GpuMaterialData dispMat{};
                dispMat.albedoMetallic[0] = rec.displayColor[0];
                dispMat.albedoMetallic[1] = rec.displayColor[1];
                dispMat.albedoMetallic[2] = rec.displayColor[2];
                dispMat.albedoMetallic[3] = 0.0f;
                dispMat.roughnessIorTrans[0] = 0.50f;
                mId = static_cast<uint32_t>(gpuMats.size());
                gpuMats.push_back(dispMat);
            }

            const auto& xforms = rec.transforms.empty()
                ? std::vector<GfMatrix4d>{GfMatrix4d(1.0)}
                : rec.transforms;
            for (const GfMatrix4d& xf : xforms) {
                radeon_pt::MeshInput mi;
                mi.geometryKey = rec.geometryKey;
                mi.positions = rec.positions;
                mi.normals = rec.normals;
                mi.uvs = rec.uvs;
                mi.indices = rec.indices;
                mi.materialId = mId;
                gfMatrix4dToRowMajor3x4(xf, mi.transform);
                gpuMeshes.push_back(std::move(mi));
            }
        }

        std::vector<radeon_pt::GpuLightData> gpuLights;
        std::array<float, 3> domeTint = {0.75f, 0.82f, 0.92f};

        for (const auto& [path, lr] : lights) {
            if (!lr.visible) continue;
            const float expScale = std::pow(2.0f, std::clamp(lr.exposure, -10.0f, 12.0f));
            const float power = lr.intensity * expScale;
            if (lr.typeId == HdPrimTypeTokens->domeLight) {
                float domeScale = 1.0f;
                if (lr.hdriTexId >= 0) {
                    domeScale = (power > 50.0f) ? std::clamp(power / 1000.0f, 0.1f, 6.0f)
                                                : std::clamp(power, 0.1f, 6.0f);
                } else {
                    domeScale = std::clamp(power * 0.002f + (power < 20.0f ? power * 0.55f : 0.0f), 0.1f, 3.0f);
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
            if (rightX.GetLengthSq() > 1e-12) rightX.Normalize();
            GfVec3d upY = lr.transform.TransformDir(GfVec3d(0.0, 1.0, 0.0));
            if (upY.GetLengthSq() > 1e-12) upY.Normalize();

            if (lr.typeId == HdPrimTypeTokens->distantLight) {
                gl.posDirType[0] = float(dirZ[0]);
                gl.posDirType[1] = float(dirZ[1]);
                gl.posDirType[2] = float(dirZ[2]);
                gl.posDirType[3] = 0.0f;
                const float normI = (power > 50.0f) ? (power / 800.0f) : power;
                gl.colorIntensity[3] = std::clamp(normI, 0.2f, 12.0f);
                const float halfRad = std::clamp(lr.angleDeg, 0.25f, 15.0f) * 0.5f * (3.14159265f / 180.0f);
                gl.sizeParams[0] = std::sin(halfRad);
            } else if (lr.typeId == HdPrimTypeTokens->sphereLight || lr.typeId == HdPrimTypeTokens->simpleLight) {
                gl.posDirType[0] = float(pos[0]);
                gl.posDirType[1] = float(pos[1]);
                gl.posDirType[2] = float(pos[2]);
                gl.posDirType[3] = 1.0f;
                const float normI = (power > 200.0f) ? (power / 1000.0f) : power;
                gl.colorIntensity[3] = std::clamp(normI, 0.1f, 80.0f);
                gl.sizeParams[0] = std::max(lr.radius, 0.05f);
            } else if (lr.typeId == HdPrimTypeTokens->rectLight) {
                gl.posDirType[0] = float(pos[0]);
                gl.posDirType[1] = float(pos[1]);
                gl.posDirType[2] = float(pos[2]);
                gl.posDirType[3] = 2.0f;
                const float normI = (power > 200.0f) ? (power / 1000.0f) : power;
                gl.colorIntensity[3] = std::clamp(normI, 0.1f, 80.0f);
                gl.sizeParams[0] = std::max(lr.width, 0.05f);
                gl.sizeParams[1] = std::max(lr.height, 0.05f);
                gl.rightVec[0] = float(rightX[0]); gl.rightVec[1] = float(rightX[1]); gl.rightVec[2] = float(rightX[2]);
                gl.upVec[0] = float(upY[0]); gl.upVec[1] = float(upY[1]); gl.upVec[2] = float(upY[2]);
            } else if (lr.typeId == HdPrimTypeTokens->diskLight) {
                gl.posDirType[0] = float(pos[0]);
                gl.posDirType[1] = float(pos[1]);
                gl.posDirType[2] = float(pos[2]);
                gl.posDirType[3] = 3.0f;
                const float normI = (power > 200.0f) ? (power / 1000.0f) : power;
                gl.colorIntensity[3] = std::clamp(normI, 0.1f, 80.0f);
                gl.sizeParams[0] = std::max(lr.radius, 0.05f);
                gl.rightVec[0] = float(rightX[0]); gl.rightVec[1] = float(rightX[1]); gl.rightVec[2] = float(rightX[2]);
                gl.upVec[0] = float(upY[0]); gl.upVec[1] = float(upY[1]); gl.upVec[2] = float(upY[2]);
            } else {
                continue;
            }
            gpuLights.push_back(gl);
        }

        engine->uploadScene(gpuMeshes, gpuMats, gpuLights, domeTint);
        uploadedVersion = curVer;
    }
};

// ── HdRadeonInstancer (supports USD PointInstancers) ─────────────────────────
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

    VtMatrix4dArray ComputeInstanceTransforms(SdfPath const& prototypeId) {
        HdSceneDelegate* delegate = GetDelegate();
        const SdfPath& id = GetId();
        VtIntArray instanceIndices = delegate->GetInstanceIndices(id, prototypeId);

        GfMatrix4d instancerXform = delegate->GetInstancerTransform(id);
        VtMatrix4dArray transforms(instanceIndices.size(), instancerXform);

        for (size_t i = 0; i < instanceIndices.size(); ++i) {
            const int idx = instanceIndices[i];
            GfMatrix4d m(1.0);
            if (idx >= 0 && static_cast<size_t>(idx) < _instanceXforms.size()) {
                m = _instanceXforms[idx] * m;
            }
            if (idx >= 0 && static_cast<size_t>(idx) < _scales.size()) {
                GfMatrix4d s(1.0);
                s.SetScale(GfVec3d(_scales[idx]));
                m = s * m;
            }
            if (idx >= 0 && static_cast<size_t>(idx) < _rotations.size()) {
                GfVec4f q = _rotations[idx];
                GfMatrix4d r(1.0);
                r.SetRotate(GfRotation(GfQuaternion(q[0], GfVec3d(q[1], q[2], q[3]))));
                m = r * m;
            }
            if (idx >= 0 && static_cast<size_t>(idx) < _translations.size()) {
                GfMatrix4d t(1.0);
                t.SetTranslate(GfVec3d(_translations[idx]));
                m = m * t;
            }
            transforms[i] = m * instancerXform;
        }
        return transforms;
    }

private:
    void _SyncPrimvars(HdSceneDelegate* delegate, HdDirtyBits* dirtyBits) {
        const SdfPath& id = GetId();
        HdPrimvarDescriptorVector primvars = delegate->GetPrimvarDescriptors(id, HdInterpolationInstance);
        for (const auto& pv : primvars) {
            if (!HdChangeTracker::IsPrimvarDirty(*dirtyBits, id, pv.name)) continue;
            VtValue val = delegate->Get(id, pv.name);
            if (pv.name == HdInstancerTokens->instanceTranslations && val.IsHolding<VtVec3fArray>()) {
                _translations = val.UncheckedGet<VtVec3fArray>();
            } else if (pv.name == HdInstancerTokens->instanceRotations && val.IsHolding<VtVec4fArray>()) {
                _rotations = val.UncheckedGet<VtVec4fArray>();
            } else if (pv.name == HdInstancerTokens->instanceScales && val.IsHolding<VtVec3fArray>()) {
                _scales = val.UncheckedGet<VtVec3fArray>();
            } else if (pv.name == HdInstancerTokens->instanceTransforms && val.IsHolding<VtMatrix4dArray>()) {
                _instanceXforms = val.UncheckedGet<VtMatrix4dArray>();
            }
        }
    }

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
            | HdChangeTracker::DirtyPrimvar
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

        if (*dirtyBits & HdChangeTracker::DirtyVisibility) {
            _UpdateVisibility(sceneDelegate, dirtyBits);
            _record.visible = IsVisible();
        }
        if (*dirtyBits & HdChangeTracker::DirtyMaterialId) {
            SetMaterialId(sceneDelegate->GetMaterialId(id));
            _record.materialId = GetMaterialId();
        }
        if (*dirtyBits & HdChangeTracker::DirtyTransform) {
            _localTransform = sceneDelegate->GetTransform(id);
        }

        bool geomDirty = false;
        if (*dirtyBits & HdChangeTracker::DirtyTopology) {
            _topology = GetMeshTopology(sceneDelegate);
            HdMeshUtil util(&_topology, id);
            VtVec3iArray triIndices;
            VtIntArray primParams;
            util.ComputeTriangleIndices(&triIndices, &primParams);
            _rawTriIndices = triIndices;
            geomDirty = true;
        }
        if (*dirtyBits & HdChangeTracker::DirtyPoints) {
            VtValue val = GetPoints(sceneDelegate);
            if (val.IsHolding<VtVec3fArray>()) {
                _rawPoints = val.UncheckedGet<VtVec3fArray>();
                geomDirty = true;
            }
        }
        if (*dirtyBits & HdChangeTracker::DirtyPrimvar) {
            // Normals (vertex or face-varying)
            VtValue nVal = GetNormals(sceneDelegate);
            if (nVal.IsHolding<VtVec3fArray>()) {
                _rawNormals = nVal.UncheckedGet<VtVec3fArray>();
                geomDirty = true;
            }

            // UV coordinates: check st, uv, primvars:st, map1
            static const std::array<TfToken, 4> uvCandidates = {
                TfToken("st"), TfToken("uv"), TfToken("primvars:st"), TfToken("map1")
            };
            for (const TfToken& uvTok : uvCandidates) {
                VtValue uvVal = GetPrimvar(sceneDelegate, uvTok);
                if (uvVal.IsHolding<VtVec2fArray>()) {
                    const auto& arr = uvVal.UncheckedGet<VtVec2fArray>();
                    if (!arr.empty()) {
                        _rawUvs = arr;
                        geomDirty = true;
                        break;
                    }
                }
            }

            // displayColor primvar fallback
            VtValue cVal = GetPrimvar(sceneDelegate, HdTokens->displayColor);
            if (cVal.IsHolding<VtVec3fArray>()) {
                const auto& cs = cVal.UncheckedGet<VtVec3fArray>();
                if (!cs.empty()) {
                    _record.displayColor = cs[0];
                    _record.hasDisplayColor = true;
                }
            } else if (cVal.IsHolding<GfVec3f>()) {
                _record.displayColor = cVal.UncheckedGet<GfVec3f>();
                _record.hasDisplayColor = true;
            }
        }

        // Rebuild resolved mesh buffers & geometryKey ONLY when geometry actually changed!
        // Transform-only / animation frames leave geometryKey untouched -> zero BLAS rebuild!
        if (geomDirty || _record.geometryKey == 0) {
            _rebuildResolvedGeometry(id);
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

        {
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
            param->sceneVersion.fetch_add(1);
        }
    }

protected:
    HdDirtyBits _PropagateDirtyBits(HdDirtyBits bits) const override { return bits; }
    void _InitRepr(TfToken const& /*reprToken*/, HdDirtyBits* /*dirtyBits*/) override {}

private:
    void _rebuildResolvedGeometry(const SdfPath& id) {
        _record.positions.clear();
        _record.normals.clear();
        _record.uvs.clear();
        _record.indices.clear();

        const size_t numPts = _rawPoints.size();
        const size_t numTris = _rawTriIndices.size();
        if (numPts < 3 || numTris == 0) {
            _record.geometryKey = 0;
            return;
        }

        const size_t fviCount = _topology.GetFaceVertexIndices().size();
        const bool uvIsVertex = (!_rawUvs.empty() && _rawUvs.size() == numPts);
        const bool uvIsFaceVarying = (!_rawUvs.empty() && !uvIsVertex && fviCount > 0 && _rawUvs.size() == fviCount);
        const bool normIsVertex = (!_rawNormals.empty() && _rawNormals.size() == numPts);
        const bool normIsFaceVarying = (!_rawNormals.empty() && !normIsVertex && fviCount > 0 && _rawNormals.size() == fviCount);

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

        if (hasTriUvs || hasTriNorms) {
            // Unroll triangles to preserve exact face-varying UVs and/or normals (e.g. USD Cubes)
            _record.positions.reserve(numTris * 9);
            _record.indices.reserve(numTris * 3);
            if (hasTriUvs || uvIsVertex) _record.uvs.reserve(numTris * 6);
            if (hasTriNorms || normIsVertex) _record.normals.reserve(numTris * 9);

            for (size_t t = 0; t < numTris; ++t) {
                const GfVec3i& tri = _rawTriIndices[t];
                for (int k = 0; k < 3; ++k) {
                    const uint32_t vi = static_cast<uint32_t>(std::clamp(tri[k], 0, int(numPts) - 1));
                    const GfVec3f& p = _rawPoints[vi];
                    _record.positions.push_back(p[0]);
                    _record.positions.push_back(p[1]);
                    _record.positions.push_back(p[2]);

                    if (hasTriUvs) {
                        const GfVec2f& uv = triUvs[t * 3 + k];
                        _record.uvs.push_back(uv[0]);
                        _record.uvs.push_back(uv[1]);
                    } else if (uvIsVertex) {
                        const GfVec2f& uv = _rawUvs[vi];
                        _record.uvs.push_back(uv[0]);
                        _record.uvs.push_back(uv[1]);
                    }

                    if (hasTriNorms) {
                        const GfVec3f& n = triNorms[t * 3 + k];
                        _record.normals.push_back(n[0]);
                        _record.normals.push_back(n[1]);
                        _record.normals.push_back(n[2]);
                    } else if (normIsVertex) {
                        const GfVec3f& n = _rawNormals[vi];
                        _record.normals.push_back(n[0]);
                        _record.normals.push_back(n[1]);
                        _record.normals.push_back(n[2]);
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
            _record.indices.reserve(numTris * 3);
            for (const GfVec3i& tri : _rawTriIndices) {
                _record.indices.push_back(static_cast<uint32_t>(tri[0]));
                _record.indices.push_back(static_cast<uint32_t>(tri[1]));
                _record.indices.push_back(static_cast<uint32_t>(tri[2]));
            }
        }

        _record.geometryKey = computeGeometryHash(
            id.GetString(), _record.positions, _record.normals, _record.uvs, _record.indices);
    }

    HdMeshTopology _topology;
    VtVec3fArray _rawPoints;
    VtVec3fArray _rawNormals;
    VtVec2fArray _rawUvs;
    VtVec3iArray _rawTriIndices;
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

            VtValue val = sceneDelegate->GetMaterialResource(id);
            if (val.IsHolding<HdMaterialNetworkMap>()) {
                const auto& netMap = val.UncheckedGet<HdMaterialNetworkMap>();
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
                    return false;
                };
                auto extractFloat = [](const VtValue& v, float& dst) -> bool {
                    if (v.IsHolding<float>()) { dst = v.UncheckedGet<float>(); return true; }
                    if (v.IsHolding<double>()) { dst = float(v.UncheckedGet<double>()); return true; }
                    if (v.IsHolding<int>()) { dst = float(v.UncheckedGet<int>()); return true; }
                    return false;
                };

                for (const auto& [term, net] : netMap.map) {
                    (void)term;
                    // Build lookup of UsdUVTexture / file-backed nodes by SdfPath
                    std::map<SdfPath, std::string> nodeFilePaths;
                    for (const HdMaterialNode& node : net.nodes) {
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

                    // Follow UsdUVTexture -> UsdPreviewSurface relationships
                    for (const HdMaterialRelationship& rel : net.relationships) {
                        auto fit = nodeFilePaths.find(rel.inputId);
                        if (fit == nodeFilePaths.end()) continue;
                        const std::string outName = rel.outputName.GetString();
                        if (outName == "diffuseColor" || outName == "base_color" || outName == "albedo") {
                            albedoTexPath = fit->second;
                        } else if (outName == "normal" || outName == "normalmap") {
                            normalTexPath = fit->second;
                        } else if (outName == "roughness" || outName == "reflection_roughness") {
                            roughnessTexPath = fit->second;
                        } else if (outName == "metallic") {
                            metallicTexPath = fit->second;
                        }
                    }

                    // Parse scalar/vector params and direct OmniPBR SdfAssetPath textures
                    for (const HdMaterialNode& node : net.nodes) {
                        const std::string ident = node.identifier.GetString();
                        if (ident.find("UsdUVTexture") != std::string::npos) {
                            continue;
                        }
                        if (ident.find("OmniGlass") != std::string::npos ||
                            ident.find("Glass") != std::string::npos) {
                            mat.roughnessIorTrans[0] = 0.02f;
                            mat.roughnessIorTrans[1] = 1.52f;
                            mat.roughnessIorTrans[2] = 1.0f;
                        }
                        for (const auto& [pName, pVal] : node.parameters) {
                            const std::string k = pName.GetString();
                            if (k == "diffuse_texture" || k == "albedo_texture" || k == "base_color_texture") {
                                const std::string p = extractAssetPathString(pVal);
                                if (!p.empty()) albedoTexPath = p;
                            } else if (k == "normalmap_texture" || k == "normal_texture" || k == "bump_texture") {
                                const std::string p = extractAssetPathString(pVal);
                                if (!p.empty()) normalTexPath = p;
                            } else if (k == "reflectionroughness_texture" || k == "roughness_texture") {
                                const std::string p = extractAssetPathString(pVal);
                                if (!p.empty()) roughnessTexPath = p;
                            } else if (k == "metallic_texture") {
                                const std::string p = extractAssetPathString(pVal);
                                if (!p.empty()) metallicTexPath = p;
                            } else if (k == "diffuseColor" || k == "diffuse_color_constant" ||
                                       k == "base_color" || k == "albedo" || k == "color") {
                                if (extractVec3(pVal, mat.albedoMetallic)) {
                                    authoredDiffuse = true;
                                }
                            } else if (k == "glass_color" || k == "absorption_color") {
                                extractVec3(pVal, mat.glassTintPad);
                                mat.roughnessIorTrans[2] = 1.0f;
                            } else if (k == "metallic" || k == "metallic_constant") {
                                extractFloat(pVal, mat.albedoMetallic[3]);
                            } else if (k == "roughness" || k == "reflection_roughness_constant" ||
                                       k == "frosting_roughness") {
                                extractFloat(pVal, mat.roughnessIorTrans[0]);
                            } else if (k == "ior" || k == "glass_ior") {
                                extractFloat(pVal, mat.roughnessIorTrans[1]);
                            } else if (k == "transmission" || k == "specular_transmission") {
                                extractFloat(pVal, mat.roughnessIorTrans[2]);
                            } else if (k == "opacity") {
                                float op = 1.0f;
                                if (extractFloat(pVal, op) && op < 0.95f) {
                                    mat.roughnessIorTrans[2] = std::clamp(1.0f - op, 0.0f, 1.0f);
                                    mat.glassTintPad[0] = mat.albedoMetallic[0];
                                    mat.glassTintPad[1] = mat.albedoMetallic[1];
                                    mat.glassTintPad[2] = mat.albedoMetallic[2];
                                }
                            } else if (k == "clearcoat" || k == "coat_weight") {
                                extractFloat(pVal, mat.roughnessIorTrans[3]);
                            } else if (k == "emissiveColor" || k == "emissive_color") {
                                if (extractVec3(pVal, mat.emissiveStrength)) {
                                    if (mat.emissiveStrength[3] <= 0.0f &&
                                        (mat.emissiveStrength[0] + mat.emissiveStrength[1] + mat.emissiveStrength[2]) > 1e-4f) {
                                        mat.emissiveStrength[3] = 1.0f;
                                    }
                                }
                            } else if (k == "emissive_intensity") {
                                extractFloat(pVal, mat.emissiveStrength[3]);
                            }
                        }
                    }
                }
            }

            {
                std::lock_guard<std::mutex> lock(param->mutex);
                if (!albedoTexPath.empty()) {
                    mat.texIds[0] = param->registerTextureLocked(
                        albedoTexPath, /*isSrgb=*/!isLinearHdrExtension(albedoTexPath), /*flipVertical=*/true);
                    if (mat.texIds[0] >= 0 && !authoredDiffuse) {
                        mat.albedoMetallic[0] = 1.0f;
                        mat.albedoMetallic[1] = 1.0f;
                        mat.albedoMetallic[2] = 1.0f;
                    }
                }
                if (!normalTexPath.empty()) {
                    mat.texIds[1] = param->registerTextureLocked(
                        normalTexPath, /*isSrgb=*/false, /*flipVertical=*/true);
                }
                if (!roughnessTexPath.empty()) {
                    mat.texIds[2] = param->registerTextureLocked(
                        roughnessTexPath, /*isSrgb=*/false, /*flipVertical=*/true);
                }
                if (!metallicTexPath.empty()) {
                    mat.texIds[3] = param->registerTextureLocked(
                        metallicTexPath, /*isSrgb=*/false, /*flipVertical=*/true);
                }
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
        lr.intensity = readFloat(HdLightTokens->intensity, 1.0f);
        lr.exposure = readFloat(HdLightTokens->exposure, 0.0f);
        lr.angleDeg = readFloat(HdLightTokens->angle, 0.53f);
        lr.radius = readFloat(HdLightTokens->radius, 0.25f);
        lr.width = readFloat(HdLightTokens->width, 1.0f);
        lr.height = readFloat(HdLightTokens->height, 1.0f);

        std::string hdriPath;
        if (_typeId == HdPrimTypeTokens->domeLight) {
            VtValue texVal = sceneDelegate->GetLightParamValue(id, HdLightTokens->textureFile);
            hdriPath = extractAssetPathString(texVal);
        }

        {
            std::lock_guard<std::mutex> lock(param->mutex);
            if (!hdriPath.empty()) {
                // Equirectangular HDRI: row 0 = zenith (v=0), so flipVertical = false
                lr.hdriTexId = param->registerTextureLocked(
                    hdriPath, /*isSrgb=*/!isLinearHdrExtension(hdriPath), /*flipVertical=*/false);
            }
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
            param->sceneVersion.fetch_add(1);
        }
    }

private:
    TfToken _typeId;
};

// ── HdRadeonRenderBuffer ─────────────────────────────────────────────────────
class HdRadeonRenderBuffer final : public HdRenderBuffer {
public:
    explicit HdRadeonRenderBuffer(SdfPath const& id) : HdRenderBuffer(id) {}
    ~HdRadeonRenderBuffer() override = default;

    bool Allocate(GfVec3i const& dimensions, HdFormat format, bool multiSampled) override {
        std::lock_guard<std::mutex> lock(_mutex);
        _width = static_cast<unsigned int>(std::max(dimensions[0], 0));
        _height = static_cast<unsigned int>(std::max(dimensions[1], 0));
        _depth = static_cast<unsigned int>(std::max(dimensions[2], 1));
        _format = format;
        _multiSampled = multiSampled;
        _converged.store(false);
        const size_t bytes = size_t(_width) * size_t(_height) * size_t(_depth) * HdDataSizeOfFormat(_format);
        _buffer.assign(bytes, 0);
        return true;
    }

    unsigned int GetWidth() const override { return _width; }
    unsigned int GetHeight() const override { return _height; }
    unsigned int GetDepth() const override { return _depth; }
    HdFormat GetFormat() const override { return _format; }
    bool IsMultiSampled() const override { return _multiSampled; }

    void* Map() override {
        _mappers.fetch_add(1);
        return _buffer.empty() ? nullptr : _buffer.data();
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

    void WriteLinearRgba4(const float* linearRgba4, uint32_t w, uint32_t h) {
        std::lock_guard<std::mutex> lock(_mutex);
        if (w != _width || h != _height || _buffer.empty() || !linearRgba4) return;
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
    }

    void WriteRgba8(const uint8_t* rgba, uint32_t w, uint32_t h) {
        std::lock_guard<std::mutex> lock(_mutex);
        if (w != _width || h != _height || _buffer.empty() || !rgba) return;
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
    }

    void WriteDepth(const float* depth, uint32_t w, uint32_t h) {
        std::lock_guard<std::mutex> lock(_mutex);
        if (w != _width || h != _height || _buffer.empty() || !depth) return;
        if (_format == HdFormatFloat32) {
            std::memcpy(_buffer.data(), depth, size_t(w) * size_t(h) * sizeof(float));
        }
    }

protected:
    void _Deallocate() override {
        std::lock_guard<std::mutex> lock(_mutex);
        _buffer.clear();
        _width = _height = _depth = 0;
        _format = HdFormatInvalid;
        _converged.store(false);
    }

private:
    std::mutex _mutex;
    std::vector<uint8_t> _buffer;
    unsigned int _width = 0;
    unsigned int _height = 0;
    unsigned int _depth = 0;
    HdFormat _format = HdFormatInvalid;
    bool _multiSampled = false;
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
        for (const auto& b : bindings) {
            if (!b.renderBuffer) continue;
            auto* rb = dynamic_cast<HdRadeonRenderBuffer*>(b.renderBuffer);
            if (!rb) continue;
            if (b.aovName == HdAovTokens->color) {
                colorBuf = rb;
            } else if (b.aovName == HdAovTokens->depth || b.aovName == HdAovTokens->cameraDepth) {
                depthBuf = rb;
            }
        }
        if (!colorBuf) return;

        const uint32_t width = colorBuf->GetWidth();
        const uint32_t height = colorBuf->GetHeight();
        if (width == 0 || height == 0) return;

        std::lock_guard<std::mutex> lock(_param->mutex);
        auto* engine = _param->getOrCreateEngineLocked();
        if (!engine) {
            colorBuf->SetConverged(true);
            _converged = true;
            return;
        }

        _param->syncSceneToGpuLocked();

        const GfMatrix4d worldToView = renderPassState->GetWorldToViewMatrix();
        const GfMatrix4d proj = renderPassState->GetProjectionMatrix();
        const GfMatrix4d viewToWorld = worldToView.GetInverse();
        const GfMatrix4d invProj = proj.GetInverse();
        const GfMatrix4d viewProj = worldToView * proj;

        if (worldToView != _lastWorldToView || proj != _lastProj ||
            width != _lastWidth || height != _lastHeight) {
            engine->resetAccumulation();
            _lastWorldToView = worldToView;
            _lastProj = proj;
            _lastWidth = width;
            _lastHeight = height;
            _converged = false;
        }

        const int maxSamples = std::max(_param->maxSamples.load(), 1);
        if (static_cast<int>(engine->stats().accumulatedSamples) >= maxSamples) {
            _converged = true;
            colorBuf->SetConverged(true);
            if (depthBuf) depthBuf->SetConverged(true);
            return;
        }

        float invView16[16], invProj16[16], viewProj16[16];
        gfMatrix4dToGlslMat4(viewToWorld, invView16);
        gfMatrix4dToGlslMat4(invProj, invProj16);
        gfMatrix4dToGlslMat4(viewProj, viewProj16);

        _linearRgbaScratch.resize(size_t(width) * size_t(height) * 4u);
        if (depthBuf) {
            _depthScratch.resize(size_t(width) * size_t(height));
        }

        const uint32_t spp = static_cast<uint32_t>(std::max(_param->samplesPerFrame.load(), 1));
        const uint32_t bounces = static_cast<uint32_t>(std::clamp(_param->maxBounces.load(), 1, 10));
        const float exposure = _param->exposure.load();
        const bool enableDenoise = _param->denoiseEnabled.load();

        // Hydra HdRenderBuffer uses bottom-left (OpenGL) origin -> flipY = true
        // Output full float32 LINEAR tone-mapped RGBA into Float16Vec4/Float32Vec4
        // so OpenUSD HdxColorCorrectionTask performs exact single linear->sRGB!
        engine->renderPass(
            width, height,
            invView16, invProj16, viewProj16,
            spp, bounces,
            /*flipY=*/true,
            /*zUp=*/true,
            exposure,
            /*outRgba8=*/nullptr,
            depthBuf ? _depthScratch.data() : nullptr,
            enableDenoise,
            _linearRgbaScratch.data(),
            static_cast<uint32_t>(maxSamples));

        colorBuf->WriteLinearRgba4(_linearRgbaScratch.data(), width, height);
        if (depthBuf) {
            depthBuf->WriteDepth(_depthScratch.data(), width, height);
        }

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
                      << " hdri=" << (st.hasHdriEnv ? 1 : 0)
                      << " denoiser=" << st.denoiserBackend
                      << "\n";
        }

        _converged = static_cast<int>(engine->stats().accumulatedSamples) >= maxSamples;
        colorBuf->SetConverged(_converged);
        if (depthBuf) depthBuf->SetConverged(_converged);
    }

private:
    HdRadeonRenderParam* _param = nullptr;
    GfMatrix4d _lastWorldToView{0.0};
    GfMatrix4d _lastProj{0.0};
    uint32_t _lastWidth = 0;
    uint32_t _lastHeight = 0;
    bool _converged = false;
    std::vector<float> _linearRgbaScratch;
    std::vector<float> _depthScratch;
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

    const TfTokenVector& GetSupportedRprimTypes() const override {
        static const TfTokenVector types{HdPrimTypeTokens->mesh};
        return types;
    }

    const TfTokenVector& GetSupportedSprimTypes() const override {
        static const TfTokenVector types{
            HdPrimTypeTokens->camera,
            HdPrimTypeTokens->material,
            HdPrimTypeTokens->distantLight,
            HdPrimTypeTokens->sphereLight,
            HdPrimTypeTokens->rectLight,
            HdPrimTypeTokens->diskLight,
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
            {"Samples Per Frame", _settingTokens->samplesPerFrame, VtValue(2)},
            {"Max Samples", _settingTokens->maxSamples, VtValue(128)},
            {"Max Bounces", _settingTokens->maxBounces, VtValue(6)},
            {"Exposure", _settingTokens->exposure, VtValue(1.0f)},
            {"A-Trous Denoiser", _settingTokens->denoise, VtValue(true)},
        };
    }

    void SetRenderSetting(TfToken const& key, VtValue const& value) override {
        HdRenderDelegate::SetRenderSetting(key, value);
        if (key == _settingTokens->samplesPerFrame && value.IsHolding<int>()) {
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
        }
    }

    VtDictionary GetRenderStats() const override {
        VtDictionary stats;
        std::lock_guard<std::mutex> lock(_renderParam->mutex);
        if (_renderParam->engine) {
            const auto& st = _renderParam->engine->stats();
            stats["renderer"] = VtValue(std::string("Radeon Path Tracer v2 (Vulkan VK_KHR_ray_query)"));
            stats["device"] = VtValue(st.deviceName);
            stats["accumulatedSamples"] = VtValue(static_cast<int>(st.accumulatedSamples));
            stats["lastRenderMs"] = VtValue(st.lastRenderMs);
            stats["mraysPerSec"] = VtValue(st.mraysPerSec);
            stats["triangleCount"] = VtValue(static_cast<int>(st.triangleCount));
            stats["blasBuilds"] = VtValue(static_cast<int>(st.blasBuilds));
            stats["tlasOnlyUpdates"] = VtValue(static_cast<int>(st.tlasOnlyUpdates));
            stats["textureCount"] = VtValue(static_cast<int>(st.textureCount));
            stats["hasHdriEnv"] = VtValue(st.hasHdriEnv);
            stats["denoiser"] = VtValue(st.denoiserBackend);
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
        return nullptr;
    }
    void DestroyRprim(HdRprim* rprim) override { delete rprim; }

    HdSprim* CreateSprim(TfToken const& typeId, SdfPath const& sprimId) override {
        if (typeId == HdPrimTypeTokens->camera) return new HdCamera(sprimId);
        if (typeId == HdPrimTypeTokens->material) return new HdRadeonMaterial(sprimId);
        if (typeId == HdPrimTypeTokens->distantLight ||
            typeId == HdPrimTypeTokens->sphereLight ||
            typeId == HdPrimTypeTokens->rectLight ||
            typeId == HdPrimTypeTokens->diskLight ||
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
            return new HdRadeonRenderBuffer(bprimId);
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
        if (const char* envSpp = std::getenv("ISAAC_RADEON_PT_SPP_PER_FRAME")) {
            _renderParam->samplesPerFrame.store(std::clamp(std::atoi(envSpp), 1, 64));
        }
        if (const char* envMax = std::getenv("ISAAC_RADEON_PT_MAX_SAMPLES")) {
            _renderParam->maxSamples.store(std::clamp(std::atoi(envMax), 1, 4096));
        }
        if (const char* envBounces = std::getenv("ISAAC_RADEON_PT_MAX_BOUNCES")) {
            _renderParam->maxBounces.store(std::clamp(std::atoi(envBounces), 1, 10));
        }
        if (const char* envDenoise = std::getenv("ISAAC_RADEON_PT_DENOISE")) {
            _renderParam->denoiseEnabled.store(std::atoi(envDenoise) != 0);
        }
        if (const char* envLog = std::getenv("ISAAC_RADEON_PT_LOG_STATS")) {
            _renderParam->logStats.store(std::atoi(envLog) != 0);
        }
    }

    std::unique_ptr<HdRadeonRenderParam> _renderParam;
    HdResourceRegistrySharedPtr _resourceRegistry;
};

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
