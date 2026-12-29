// Copyright 2026 isaac-radeon-bridge contributors
// SPDX-License-Identifier: Apache-2.0
//
// OpenUSD Hydra Render Delegate ("Radeon Path Tracer v8.0") backed by Vulkan
// VK_KHR_ray_query + VK_KHR_cooperative_matrix Hardware Path Tracing on AMD Radeon GPUs.

#include "hydra_internal.hpp"

PXR_NAMESPACE_OPEN_SCOPE

namespace hd_radeon {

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

std::mutex gActiveParamMutex;
HdRadeonRenderParam* gActiveRenderParam = nullptr;

bool HdRadeonRenderParam::applyQualityPreset(const std::string& rawPreset) {
    const std::string p = toLowerCopy(rawPreset);
    const bool keepRrDefaultScale = !renderScaleExplicit &&
        ((engine && (engine->denoiserMode() == "rr" || engine->denoiserMode() == "wmma-rr" || engine->denoiserMode() == "alu-rr")) ||
         (!denoiserModeOverride.empty() &&
          (denoiserModeOverride == "rr" || denoiserModeOverride == "wmma-rr" || denoiserModeOverride == "alu-rr")));
    if (p == "realtime" || p == "60fps" || p == "upscale") {
        samplesPerFrame.store(2);
        maxSamples.store(32);
        maxBounces.store(4);
        if (!keepRrDefaultScale) {
            renderScale.store(0.67f);
            if (engine) engine->setRenderScale(0.67f);
        }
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

MdlParsedDefaults HdRadeonRenderParam::getMdlDefaults(const std::string& rawMdlUri) {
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

int32_t HdRadeonRenderParam::registerTexture(const std::string& rawInputPath, bool isSrgb, bool flipVertical) {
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

radeon_pt::PathTracerEngine* HdRadeonRenderParam::getOrCreateEngineLocked() {
    if (!initAttempted) {
        initAttempted = true;
        try {
            const std::string spv = resolveSpirvFile("ISAAC_RADEON_PATHTRACER_SPV", "radeon-pathtracer.comp.spv");
            const std::string denoiseSpv = resolveSpirvFile("ISAAC_RADEON_PATHTRACER_DENOISE_SPV", "radeon-pathtracer-denoise.comp.spv");
            const std::string aaSpv = resolveSpirvFile("ISAAC_RADEON_PATHTRACER_AA_SPV", "radeon-pathtracer-aa.comp.spv");
            const std::string restirGiSpv = resolveSpirvFile("ISAAC_RADEON_PATHTRACER_RESTIR_GI_SPV", "radeon-pathtracer-restir-gi.comp.spv");
            engine = std::make_unique<radeon_pt::PathTracerEngine>(spv, denoiseSpv, aaSpv, restirGiSpv);
            if (hasRestirGiOverride) engine->setRestirGiEnabled(restirGiOverride);
            if (!denoiserModeOverride.empty()) engine->setDenoiserMode(denoiserModeOverride);
            const std::string& activeDenoiser = engine->denoiserMode();
            const bool isRrMode = (activeDenoiser == "rr" || activeDenoiser == "wmma-rr" || activeDenoiser == "alu-rr");
            if (renderScaleExplicit || !isRrMode) {
                engine->setRenderScale(renderScale.load());
            } else {
                // Preserve RR's default 0.5x trace scale when QUALITY=realtime didn't explicitly request a scale.
                renderScale.store(engine->renderScale());
            }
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

void HdRadeonRenderParam::maybeReclaimTexturesOnEmptySceneLocked() {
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

void HdRadeonRenderParam::syncSceneToGpuLocked() {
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
                _renderParam->renderScaleExplicit = true;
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
            if (s == "auto" || s == "oidn" || s == "oidn-always" || s == "atrous" ||
                s == "atrous-fast" || s == "neural" || s == "neural-wmma" || s == "neural-alu" ||
                s == "rr" || s == "wmma-rr" || s == "alu-rr" || s == "off") {
                std::lock_guard<std::mutex> lock(_renderParam->mutex);
                _renderParam->denoiserModeOverride = s;
                if (_renderParam->engine) {
                    _renderParam->engine->setDenoiserMode(s);
                    if (!_renderParam->renderScaleExplicit &&
                        (s == "rr" || s == "wmma-rr" || s == "alu-rr")) {
                        _renderParam->renderScale.store(_renderParam->engine->renderScale());
                    }
                }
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
        return createRadeonInstancer(delegate, id);
    }
    void DestroyInstancer(HdInstancer* instancer) override { delete instancer; }

    HdRprim* CreateRprim(TfToken const& typeId, SdfPath const& rprimId) override {
        if (typeId == HdPrimTypeTokens->mesh) {
            return createRadeonMesh(rprimId);
        }
        if (typeId == HdPrimTypeTokens->basisCurves) {
            return createRadeonBasisCurves(rprimId);
        }
        if (typeId == HdPrimTypeTokens->points) {
            return createRadeonPoints(rprimId);
        }
        return nullptr;
    }
    void DestroyRprim(HdRprim* rprim) override { delete rprim; }

    HdSprim* CreateSprim(TfToken const& typeId, SdfPath const& sprimId) override {
        if (typeId == HdPrimTypeTokens->camera) return new HdCamera(sprimId);
        if (typeId == HdPrimTypeTokens->extComputation) return new HdExtComputation(sprimId);
        if (typeId == HdPrimTypeTokens->material) return createRadeonMaterial(sprimId);
        if (typeId == HdPrimTypeTokens->distantLight ||
            typeId == HdPrimTypeTokens->sphereLight ||
            typeId == HdPrimTypeTokens->rectLight ||
            typeId == HdPrimTypeTokens->diskLight ||
            typeId == HdPrimTypeTokens->cylinderLight ||
            typeId == TfToken("portalLight") ||
            typeId == HdPrimTypeTokens->pluginLight ||
            typeId == HdPrimTypeTokens->domeLight ||
            typeId == HdPrimTypeTokens->simpleLight) {
            return createRadeonLight(sprimId, typeId);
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
        const float parsedScale = isaac_radeon::envFloat("ISAAC_RADEON_PT_RENDER_SCALE", -1.0f, 0.5f, 1.0f, "PT_HYDRA");
        if (parsedScale >= 0.0f) {
            _renderParam->renderScaleExplicit = true;
            _renderParam->renderScale.store(parsedScale);
        }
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

} // namespace hd_radeon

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
        return new hd_radeon::HdRadeonRenderDelegate();
    }

    HdRenderDelegate* CreateRenderDelegate(HdRenderSettingsMap const& settingsMap) override {
        return new hd_radeon::HdRadeonRenderDelegate(settingsMap);
    }

    void DeleteRenderDelegate(HdRenderDelegate* renderDelegate) override {
        delete renderDelegate;
    }
};

TF_REGISTRY_FUNCTION(TfType) {
    HdRendererPluginRegistry::Define<HdRadeonRendererPlugin>();
}

PXR_NAMESPACE_CLOSE_SCOPE
