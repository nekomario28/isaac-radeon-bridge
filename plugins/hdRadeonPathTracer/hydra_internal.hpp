// Copyright 2026 isaac-radeon-bridge contributors
// SPDX-License-Identifier: Apache-2.0
// Internal shared declarations for modular HdRadeonPathTracer translation units.
#pragma once

#include "hydra_usd_pch.hpp"

PXR_NAMESPACE_OPEN_SCOPE

namespace hd_radeon {

inline std::string resolveSpirvFile(const char* envVar, const char* filename) {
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

MdlParsedDefaults parseMdlDefaultsFromText(const std::string& rawSrc, const std::string& anchorUri);
bool loadTextureHio(const std::string& rawPath, bool isSrgb, bool flipVertical, radeon_pt::TextureInput& outTex);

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
extern std::mutex gActiveParamMutex;
extern HdRadeonRenderParam* gActiveRenderParam;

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
    bool renderScaleExplicit = false;
    std::atomic<bool> denoiseEnabled{true};
    std::atomic<bool> logStats{false};
    std::atomic<int> stageUpAxis{2}; // 0=Y-up, 1=Z-up, 2=auto
    std::string qualityPreset{"balanced"};
    bool activeDomeHasZOffset = false;

    bool applyQualityPreset(const std::string& rawPreset);
    MdlParsedDefaults getMdlDefaults(const std::string& rawMdlUri);
    int32_t registerTexture(const std::string& rawInputPath, bool isSrgb, bool flipVertical);
    radeon_pt::PathTracerEngine* getOrCreateEngineLocked();
    void maybeReclaimTexturesOnEmptySceneLocked();
    void syncSceneToGpuLocked();
};

// Prim & material factories implemented in hydra_mdl_materialx.cpp and hydra_prims.cpp
HdMaterial* createRadeonMaterial(SdfPath const& id);
HdInstancer* createRadeonInstancer(HdSceneDelegate* delegate, SdfPath const& id);
HdMesh* createRadeonMesh(SdfPath const& id);
HdBasisCurves* createRadeonBasisCurves(SdfPath const& id);
HdPoints* createRadeonPoints(SdfPath const& id);
HdLight* createRadeonLight(SdfPath const& id, TfToken const& typeId);

} // namespace hd_radeon

PXR_NAMESPACE_CLOSE_SCOPE
