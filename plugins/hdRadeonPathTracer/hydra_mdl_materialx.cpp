// Copyright 2026 isaac-radeon-bridge contributors
// SPDX-License-Identifier: Apache-2.0
// MDL/MaterialX/UsdPreviewSurface extraction and Hio texture loading for HdRadeonPathTracer.

#include "hydra_internal.hpp"

PXR_NAMESPACE_OPEN_SCOPE

namespace hd_radeon {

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

MdlParsedDefaults parseMdlDefaultsFromText(const std::string& rawSrc, const std::string& mdlUri) {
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
                    } else if (k == "AlphaSelection") {
                        if (opacityTexPath.empty()) {
                            opacityTexPath = p;
                            slotUseOmni[4] = true;
                            if (!hasOmniEnableOpacity) {
                                omniEnableOpacity = true;
                                omniEnableOpacityTex = true;
                                omniMonoMode = 1u; // UE4 ::greyscale_texture_lookup
                                if (omniOpacityThreshold <= 0.0f) omniOpacityThreshold = 0.3333f;
                            }
                        }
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
                } else if (k == "AlphaSelection") {
                    const std::string p = resolvePathVal();
                    if (!p.empty()) {
                        opacityTexPath = p;
                        slotUseOmni[4] = true;
                        if (!hasOmniEnableOpacity) {
                            omniEnableOpacity = true;
                            omniEnableOpacityTex = true;
                            omniMonoMode = 1u; // UE4 ::greyscale_texture_lookup
                            if (omniOpacityThreshold <= 0.0f) omniOpacityThreshold = 0.3333f;
                        }
                    }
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
                        if (s == "st1" || s == "st_1" || s == "uv1" || s == "uv_1" ||
                            s == "primvars:st1" || s == "primvars:st_1" || s == "map2" ||
                            s == "uvmap_1" || s == "texcoord1" || s == "texcoord_1" ||
                            s.find("st1") != std::string::npos || s.find("st_1") != std::string::npos ||
                            s.find("uv1") != std::string::npos || s.find("uv_1") != std::string::npos) {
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

HdMaterial* createRadeonMaterial(SdfPath const& id) {
    return new HdRadeonMaterial(id);
}

} // namespace hd_radeon

PXR_NAMESPACE_CLOSE_SCOPE
