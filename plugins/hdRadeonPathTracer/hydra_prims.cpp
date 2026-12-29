// Copyright 2026 isaac-radeon-bridge contributors
// SPDX-License-Identifier: Apache-2.0
// Hydra geometry, instancer, curve, point, and light prim sync for HdRadeonPathTracer.

#include "hydra_internal.hpp"

PXR_NAMESPACE_OPEN_SCOPE

namespace hd_radeon {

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

            // General UV primvar discovery via Hydra GetPrimvarDescriptors across
            // faceVarying / vertex / varying interpolations (handles st, st0, st_0,
            // uv, uv0, uv_0, map1, UVMap, TEXCOORD_0, or any textureCoordinate-role primvar).
            struct UvDescCandidate {
                TfToken name;
                HdInterpolation interp;
                TfToken role;
            };
            static const std::array<HdInterpolation, 3> uvInterps = {
                HdInterpolationFaceVarying, HdInterpolationVertex, HdInterpolationVarying
            };
            std::vector<UvDescCandidate> uvDescs;
            bool hasAnyPrimvarDescs = false;
            for (HdInterpolation interp : uvInterps) {
                const HdPrimvarDescriptorVector pvs = sceneDelegate->GetPrimvarDescriptors(id, interp);
                if (!pvs.empty()) hasAnyPrimvarDescs = true;
                for (const HdPrimvarDescriptor& pv : pvs) {
                    if (pv.name == HdTokens->points ||
                        pv.name == HdTokens->normals ||
                        pv.name == HdTokens->displayColor ||
                        pv.name == HdTokens->displayOpacity) {
                        continue;
                    }
                    uvDescs.push_back(UvDescCandidate{pv.name, interp, pv.role});
                }
            }

            static const std::array<const char*, 13> kPrimaryUvNames = {
                "st", "st0", "st_0", "uv", "uv0", "uv_0",
                "primvars:st", "primvars:st0", "primvars:st_0",
                "map1", "uvmap", "texcoord0", "texcoord_0"
            };
            static const std::array<const char*, 10> kSecondaryUvNames = {
                "st1", "st_1", "uv1", "uv_1",
                "primvars:st1", "primvars:st_1",
                "map2", "uvmap_1", "texcoord1", "texcoord_1"
            };

            auto rankUvName = [](const TfToken& tok, const auto& names) -> int {
                const std::string low = toLowerCopy(tok.GetString());
                for (size_t i = 0; i < names.size(); ++i) {
                    if (low == names[i]) return static_cast<int>(i);
                }
                return -1;
            };

            auto fetchVec2Primvar = [&](const TfToken& tok, VtVec2fArray& outArr) -> bool {
                VtIntArray indices;
                VtValue val = sceneDelegate->GetIndexedPrimvar(id, tok, &indices);
                if (!val.IsHolding<VtVec2fArray>() || val.UncheckedGet<VtVec2fArray>().empty()) {
                    val = GetPrimvar(sceneDelegate, tok);
                    indices.clear();
                }
                if (!val.IsHolding<VtVec2fArray>()) {
                    return false;
                }
                const auto& src = val.UncheckedGet<VtVec2fArray>();
                if (src.empty()) {
                    return false;
                }
                if (!indices.empty()) {
                    outArr.resize(indices.size());
                    for (size_t i = 0; i < indices.size(); ++i) {
                        const int idx = indices[i];
                        outArr[i] = (idx >= 0 && static_cast<size_t>(idx) < src.size())
                            ? src[static_cast<size_t>(idx)]
                            : GfVec2f(0.0f);
                    }
                } else {
                    outArr = src;
                }
                return !outArr.empty();
            };

            auto pickBestUv = [&](const auto& preferredNames,
                                  const auto& avoidNamesForRoleFallback,
                                  const TfToken& excludeTok,
                                  TfToken& outTok,
                                  HdInterpolation& outInterp,
                                  VtVec2fArray& outArr) -> bool {
                // 1) Highest-ranked preferred name from GetPrimvarDescriptors
                int bestRank = std::numeric_limits<int>::max();
                const UvDescCandidate* bestCand = nullptr;
                for (const UvDescCandidate& cand : uvDescs) {
                    if (!excludeTok.IsEmpty() && cand.name == excludeTok) continue;
                    const int r = rankUvName(cand.name, preferredNames);
                    if (r >= 0 && r < bestRank) {
                        bestRank = r;
                        bestCand = &cand;
                    }
                }
                if (bestCand && fetchVec2Primvar(bestCand->name, outArr)) {
                    outTok = bestCand->name;
                    outInterp = bestCand->interp;
                    return true;
                }

                // 2) Fallback: any primvar explicitly tagged with role=textureCoordinate
                //    (preferring names not reserved for the other slot first).
                for (int pass = 0; pass < 2; ++pass) {
                    for (const UvDescCandidate& cand : uvDescs) {
                        if (!excludeTok.IsEmpty() && cand.name == excludeTok) continue;
                        if (cand.role != HdPrimvarRoleTokens->textureCoordinate) continue;
                        if (pass == 0 && rankUvName(cand.name, avoidNamesForRoleFallback) >= 0) continue;
                        if (fetchVec2Primvar(cand.name, outArr)) {
                            outTok = cand.name;
                            outInterp = cand.interp;
                            return true;
                        }
                    }
                }

                // 3) Legacy fallback for older Hydra delegates with empty GetPrimvarDescriptors
                if (!hasAnyPrimvarDescs) {
                    for (const char* name : preferredNames) {
                        const TfToken tok(name);
                        if (!excludeTok.IsEmpty() && tok == excludeTok) continue;
                        if (fetchVec2Primvar(tok, outArr)) {
                            outTok = tok;
                            outInterp = HdInterpolationCount;
                            return true;
                        }
                    }
                }
                return false;
            };

            TfToken primaryUvTok;
            HdInterpolation primaryUvInterp = HdInterpolationCount;
            VtVec2fArray foundUvArr;
            if (pickBestUv(kPrimaryUvNames, kSecondaryUvNames, TfToken(), primaryUvTok, primaryUvInterp, foundUvArr)) {
                _rawUvs = std::move(foundUvArr);
                _rawUvsInterp = primaryUvInterp;
                geomDirty = true;
            } else if (!_rawUvs.empty()) {
                _rawUvs.clear();
                _rawUvsInterp = HdInterpolationCount;
                geomDirty = true;
            }

            TfToken secondaryUvTok;
            HdInterpolation secondaryUvInterp = HdInterpolationCount;
            VtVec2fArray foundUv1Arr;
            if (pickBestUv(kSecondaryUvNames, kPrimaryUvNames, primaryUvTok, secondaryUvTok, secondaryUvInterp, foundUv1Arr)) {
                _rawUvs1 = std::move(foundUv1Arr);
                _rawUvs1Interp = secondaryUvInterp;
                geomDirty = true;
            } else if (!_rawUvs1.empty()) {
                _rawUvs1.clear();
                _rawUvs1Interp = HdInterpolationCount;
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

        const bool uvMatchesFvi = (fviCount > 0 && _rawUvs.size() == fviCount);
        const bool uvMatchesPts = (_rawUvs.size() == numPts);
        const bool uvIsFaceVarying = !_rawUvs.empty() && (
            (_rawUvsInterp == HdInterpolationFaceVarying && uvMatchesFvi) ||
            (_rawUvsInterp == HdInterpolationCount && !uvMatchesPts && uvMatchesFvi));
        const bool uvIsVertex = !_rawUvs.empty() && !uvIsFaceVarying && uvMatchesPts && (
            _rawUvsInterp == HdInterpolationVertex ||
            _rawUvsInterp == HdInterpolationVarying ||
            _rawUvsInterp == HdInterpolationCount);

        const bool uv1MatchesFvi = (fviCount > 0 && _rawUvs1.size() == fviCount);
        const bool uv1MatchesPts = (_rawUvs1.size() == numPts);
        const bool uv1IsFaceVarying = !_rawUvs1.empty() && (
            (_rawUvs1Interp == HdInterpolationFaceVarying && uv1MatchesFvi) ||
            (_rawUvs1Interp == HdInterpolationCount && !uv1MatchesPts && uv1MatchesFvi));
        const bool uv1IsVertex = !_rawUvs1.empty() && !uv1IsFaceVarying && uv1MatchesPts && (
            _rawUvs1Interp == HdInterpolationVertex ||
            _rawUvs1Interp == HdInterpolationVarying ||
            _rawUvs1Interp == HdInterpolationCount);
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
    HdInterpolation _rawUvsInterp = HdInterpolationCount;
    HdInterpolation _rawUvs1Interp = HdInterpolationCount;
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

HdInstancer* createRadeonInstancer(HdSceneDelegate* delegate, SdfPath const& id) {
    return new HdRadeonInstancer(delegate, id);
}
HdMesh* createRadeonMesh(SdfPath const& id) {
    return new HdRadeonMesh(id);
}
HdBasisCurves* createRadeonBasisCurves(SdfPath const& id) {
    return new HdRadeonBasisCurves(id);
}
HdPoints* createRadeonPoints(SdfPath const& id) {
    return new HdRadeonPoints(id);
}
HdLight* createRadeonLight(SdfPath const& id, TfToken const& typeId) {
    return new HdRadeonLight(id, typeId);
}

} // namespace hd_radeon

PXR_NAMESPACE_CLOSE_SCOPE
