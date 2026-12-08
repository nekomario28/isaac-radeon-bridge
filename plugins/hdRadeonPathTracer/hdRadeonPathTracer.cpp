// Copyright 2026 isaac-radeon-bridge contributors
// SPDX-License-Identifier: Apache-2.0
//
// OpenUSD Hydra Render Delegate ("Radeon Path Tracer") backed by Vulkan
// VK_KHR_ray_query progressive Monte Carlo Path Tracing on AMD Radeon GPUs.
//
// Integrates directly with Isaac Sim 6.0.1's `omni.hydra.pxr` engine via
// PXR_PLUGINPATH_NAME (`--/pxr/rendermode=HdRadeonRendererPlugin`).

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

#include <dlfcn.h>

#include <algorithm>
#include <array>
#include <atomic>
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
);

std::string resolveSpirvPath() {
    if (const char* env = std::getenv("ISAAC_RADEON_PATHTRACER_SPV")) {
        if (*env && std::filesystem::exists(env)) {
            return std::string(env);
        }
    }
    Dl_info info{};
    if (dladdr(reinterpret_cast<const void*>(&resolveSpirvPath), &info) && info.dli_fname) {
        std::filesystem::path soPath(info.dli_fname);
        std::filesystem::path beside = soPath.parent_path() / "radeon-pathtracer.comp.spv";
        if (std::filesystem::exists(beside)) {
            return beside.string();
        }
        std::filesystem::path shadersDir = soPath.parent_path().parent_path() / "shaders" / "radeon-pathtracer.comp.spv";
        if (std::filesystem::exists(shadersDir)) {
            return shadersDir.string();
        }
    }
    return "radeon-pathtracer.comp.spv";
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
    // Copy raw row-major USD matrix directly to GLSL column-major mat4:
    // GLSL column j gets USD row j, so M_glsl * col == row * M_usd.
    const double* src = m.GetArray();
    for (int i = 0; i < 16; ++i) {
        out[i] = static_cast<float>(src[i]);
    }
}

inline float srgbByteToLinear(uint8_t b) {
    const float c = float(b) / 255.0f;
    return (c <= 0.04045f) ? (c / 12.92f) : std::pow((c + 0.055f) / 1.055f, 2.4f);
}

struct MeshRecord {
    std::vector<float> positions;
    std::vector<float> normals;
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
    std::atomic<uint64_t> sceneVersion{1};
    uint64_t uploadedVersion = 0;

    std::unique_ptr<radeon_pt::PathTracerEngine> engine;
    std::string initError;
    bool initAttempted = false;

    std::atomic<int> samplesPerFrame{2};
    std::atomic<int> maxSamples{128};
    std::atomic<int> maxBounces{6};
    std::atomic<float> exposure{1.0f};

    radeon_pt::PathTracerEngine* getOrCreateEngineLocked() {
        if (!initAttempted) {
            initAttempted = true;
            try {
                const std::string spv = resolveSpirvPath();
                engine = std::make_unique<radeon_pt::PathTracerEngine>(spv);
                std::cerr << "[HdRadeonPathTracer] Vulkan Ray-Query initialized on: "
                          << engine->deviceName() << " (SPV: " << spv << ")\n";
            } catch (const std::exception& e) {
                initError = e.what();
                std::cerr << "[HdRadeonPathTracer] Vulkan init failed: " << initError << "\n";
            }
        }
        return engine.get();
    }

    void syncSceneToGpuLocked() {
        const uint64_t curVer = sceneVersion.load();
        if (curVer == uploadedVersion || !engine) return;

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
                mi.positions = rec.positions;
                mi.normals = rec.normals;
                mi.indices = rec.indices;
                mi.materialId = mId;
                gfMatrix4dToRowMajor3x4(xf, mi.transform);
                gpuMeshes.push_back(std::move(mi));
            }
        }

        std::vector<radeon_pt::GpuLightData> gpuLights;
        std::array<float, 3> domeTint = {0.75f, 0.82f, 0.92f};
        bool hasDome = false;

        for (const auto& [path, lr] : lights) {
            if (!lr.visible) continue;
            const float expScale = std::pow(2.0f, std::clamp(lr.exposure, -10.0f, 12.0f));
            const float power = lr.intensity * expScale;
            if (lr.typeId == HdPrimTypeTokens->domeLight) {
                const float domeScale = std::clamp(power * 0.002f + (power < 20.0f ? power * 0.55f : 0.0f), 0.1f, 3.0f);
                domeTint = {
                    lr.color[0] * domeScale,
                    lr.color[1] * domeScale,
                    lr.color[2] * domeScale,
                };
                hasDome = true;
                continue;
            }

            radeon_pt::GpuLightData gl{};
            gl.colorIntensity[0] = lr.color[0];
            gl.colorIntensity[1] = lr.color[1];
            gl.colorIntensity[2] = lr.color[2];
            gl.sizeParams[3] = 1.0f;

            const GfVec3d pos = lr.transform.ExtractTranslation();
            // USD lights emit along local -Z; direction TO light is +Z transformed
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
                // Isaac Sim distant lights often use 500..3000 lux; normalize gently for path tracing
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
        (void)hasDome;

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
        if (*dirtyBits & HdChangeTracker::DirtyTopology) {
            _topology = GetMeshTopology(sceneDelegate);
            HdMeshUtil util(&_topology, id);
            VtVec3iArray triIndices;
            VtIntArray primParams;
            util.ComputeTriangleIndices(&triIndices, &primParams);
            _record.indices.clear();
            _record.indices.reserve(triIndices.size() * 3);
            for (const GfVec3i& tri : triIndices) {
                _record.indices.push_back(static_cast<uint32_t>(tri[0]));
                _record.indices.push_back(static_cast<uint32_t>(tri[1]));
                _record.indices.push_back(static_cast<uint32_t>(tri[2]));
            }
        }
        if (*dirtyBits & HdChangeTracker::DirtyPoints) {
            VtValue val = GetPoints(sceneDelegate);
            if (val.IsHolding<VtVec3fArray>()) {
                const auto& pts = val.UncheckedGet<VtVec3fArray>();
                _record.positions.clear();
                _record.positions.reserve(pts.size() * 3);
                for (const GfVec3f& p : pts) {
                    _record.positions.push_back(p[0]);
                    _record.positions.push_back(p[1]);
                    _record.positions.push_back(p[2]);
                }
            }
        }
        if (*dirtyBits & HdChangeTracker::DirtyPrimvar) {
            // Optional vertex normals
            VtValue nVal = GetNormals(sceneDelegate);
            if (nVal.IsHolding<VtVec3fArray>()) {
                const auto& ns = nVal.UncheckedGet<VtVec3fArray>();
                if (ns.size() * 3 == _record.positions.size()) {
                    _record.normals.clear();
                    _record.normals.reserve(ns.size() * 3);
                    for (const GfVec3f& n : ns) {
                        _record.normals.push_back(n[0]);
                        _record.normals.push_back(n[1]);
                        _record.normals.push_back(n[2]);
                    }
                } else {
                    _record.normals.clear();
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
    HdMeshTopology _topology;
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
                    for (const HdMaterialNode& node : net.nodes) {
                        const std::string ident = node.identifier.GetString();
                        if (ident.find("OmniGlass") != std::string::npos ||
                            ident.find("Glass") != std::string::npos) {
                            mat.roughnessIorTrans[0] = 0.02f;
                            mat.roughnessIorTrans[1] = 1.52f;
                            mat.roughnessIorTrans[2] = 1.0f;
                        }
                        for (const auto& [pName, pVal] : node.parameters) {
                            const std::string k = pName.GetString();
                            if (k == "diffuseColor" || k == "diffuse_color_constant" ||
                                k == "base_color" || k == "albedo" || k == "color") {
                                extractVec3(pVal, mat.albedoMetallic);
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

        _rgbaScratch.resize(size_t(width) * size_t(height) * 4);
        if (depthBuf) {
            _depthScratch.resize(size_t(width) * size_t(height));
        }

        const uint32_t spp = static_cast<uint32_t>(std::max(_param->samplesPerFrame.load(), 1));
        const uint32_t bounces = static_cast<uint32_t>(std::clamp(_param->maxBounces.load(), 1, 10));
        const float exposure = _param->exposure.load();

        // Hydra HdRenderBuffer uses bottom-left (OpenGL) origin -> flipY = true
        engine->renderPass(
            width, height,
            invView16, invProj16, viewProj16,
            spp, bounces,
            /*flipY=*/true,
            /*zUp=*/true,
            exposure,
            _rgbaScratch.data(),
            depthBuf ? _depthScratch.data() : nullptr);

        colorBuf->WriteRgba8(_rgbaScratch.data(), width, height);
        if (depthBuf) {
            depthBuf->WriteDepth(_depthScratch.data(), width, height);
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
    std::vector<uint8_t> _rgbaScratch;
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
        }
    }

    VtDictionary GetRenderStats() const override {
        VtDictionary stats;
        std::lock_guard<std::mutex> lock(_renderParam->mutex);
        if (_renderParam->engine) {
            const auto& st = _renderParam->engine->stats();
            stats["renderer"] = VtValue(std::string("Radeon Path Tracer (Vulkan VK_KHR_ray_query)"));
            stats["device"] = VtValue(st.deviceName);
            stats["accumulatedSamples"] = VtValue(static_cast<int>(st.accumulatedSamples));
            stats["lastRenderMs"] = VtValue(st.lastRenderMs);
            stats["mraysPerSec"] = VtValue(st.mraysPerSec);
            stats["triangleCount"] = VtValue(static_cast<int>(st.triangleCount));
        }
        return stats;
    }

    HdAovDescriptor GetDefaultAovDescriptor(TfToken const& name) const override {
        if (name == HdAovTokens->color) {
            return HdAovDescriptor(HdFormatUNorm8Vec4, false, VtValue(GfVec4f(0.0f, 0.0f, 0.0f, 1.0f)));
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
