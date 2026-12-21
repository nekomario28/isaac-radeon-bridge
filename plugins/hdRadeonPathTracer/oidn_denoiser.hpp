// Copyright 2026 isaac-radeon-bridge contributors
// SPDX-License-Identifier: Apache-2.0
//
// Zero-link-dependency runtime loader for Intel Open Image Denoise (OIDN 2.x)
// with native AMD ROCm HIP GPU acceleration (libOpenImageDenoise_device_hip)
// and automatic CPU / Vulkan A-Trous fallback when OIDN is not installed.

#pragma once

#include "radeon_env.hpp"
#include "radeon_trace.h"

#include <dlfcn.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace radeon_pt {

class OidnDenoiser {
public:
    OidnDenoiser() = default;
    ~OidnDenoiser() { cleanup(); }

    OidnDenoiser(const OidnDenoiser&) = delete;
    OidnDenoiser& operator=(const OidnDenoiser&) = delete;

    bool init(bool preferHip = true) {
        if (initAttempted_) return ready_;
        initAttempted_ = true;

        const char* libCandidates[] = {
            "libOpenImageDenoise.so.2",
            "libOpenImageDenoise.so",
            "/usr/lib/libOpenImageDenoise.so.2",
            "/usr/lib64/libOpenImageDenoise.so.2",
            "/usr/lib/x86_64-linux-gnu/libOpenImageDenoise.so.2",
        };
        for (const char* name : libCandidates) {
            lib_ = dlopen(name, RTLD_LAZY | RTLD_LOCAL);
            if (lib_) break;
        }
        if (!lib_) {
            return false;
        }

        auto loadSym = [this](const char* sym) -> void* {
            return dlsym(lib_, sym);
        };

        pNewDevice_ = reinterpret_cast<FnNewDevice>(loadSym("oidnNewDevice"));
        pNewDeviceByID_ = reinterpret_cast<FnNewDeviceByID>(loadSym("oidnNewDeviceByID"));
        pGetNumPhysicalDevices_ = reinterpret_cast<FnGetNumPhysicalDevices>(loadSym("oidnGetNumPhysicalDevices"));
        pGetPhysicalDeviceInt_ = reinterpret_cast<FnGetPhysicalDeviceInt>(loadSym("oidnGetPhysicalDeviceInt"));
        pGetPhysicalDeviceString_ = reinterpret_cast<FnGetPhysicalDeviceString>(loadSym("oidnGetPhysicalDeviceString"));
        pCommitDevice_ = reinterpret_cast<FnCommitDevice>(loadSym("oidnCommitDevice"));
        pReleaseDevice_ = reinterpret_cast<FnReleaseDevice>(loadSym("oidnReleaseDevice"));
        pGetDeviceError_ = reinterpret_cast<FnGetDeviceError>(loadSym("oidnGetDeviceError"));
        pNewBuffer_ = reinterpret_cast<FnNewBuffer>(loadSym("oidnNewBuffer"));
        pWriteBuffer_ = reinterpret_cast<FnWriteBuffer>(loadSym("oidnWriteBuffer"));
        pReadBuffer_ = reinterpret_cast<FnReadBuffer>(loadSym("oidnReadBuffer"));
        pReleaseBuffer_ = reinterpret_cast<FnReleaseBuffer>(loadSym("oidnReleaseBuffer"));
        pNewFilter_ = reinterpret_cast<FnNewFilter>(loadSym("oidnNewFilter"));
        pReleaseFilter_ = reinterpret_cast<FnReleaseFilter>(loadSym("oidnReleaseFilter"));
        pSetFilterImage_ = reinterpret_cast<FnSetFilterImage>(loadSym("oidnSetFilterImage"));
        pSetFilterBool_ = reinterpret_cast<FnSetFilterBool>(loadSym("oidnSetFilterBool"));
        pSetFilterInt_ = reinterpret_cast<FnSetFilterInt>(loadSym("oidnSetFilterInt"));
        pCommitFilter_ = reinterpret_cast<FnCommitFilter>(loadSym("oidnCommitFilter"));
        pExecuteFilter_ = reinterpret_cast<FnExecuteFilter>(loadSym("oidnExecuteFilter"));

        if (!pNewDevice_ || !pCommitDevice_ || !pReleaseDevice_ || !pGetDeviceError_ ||
            !pNewBuffer_ || !pWriteBuffer_ || !pReadBuffer_ || !pReleaseBuffer_ ||
            !pNewFilter_ || !pReleaseFilter_ || !pSetFilterImage_ || !pSetFilterBool_ ||
            !pSetFilterInt_ || !pCommitFilter_ || !pExecuteFilter_) {
            cleanup();
            return false;
        }

        // OIDNDeviceType: DEFAULT=0, CPU=1, SYCL=2, CUDA=3, HIP=4
        auto selfTestDevice = [&](void* dev, float& maxDiffOut) -> bool {
            // Verify the backend does not corrupt a noiseless 64x64 grey field and is
            // deterministic across two consecutive runs (guards against upstream OIDN 2.5.x
            // RDNA3/gfx1101 ck_conv_wmma non-deterministic kernel corruption on ROCm 7).
            maxDiffOut = -1.0f;
            constexpr uint32_t kW = 64u, kH = 64u;
            constexpr size_t kN = size_t(kW) * size_t(kH);
            constexpr size_t kBytes = kN * 3u * sizeof(float);
            std::vector<float> inImg(kN * 3u, 0.5f);
            std::vector<float> outImg1(kN * 3u, 0.0f);
            std::vector<float> outImg2(kN * 3u, 0.0f);
            void* bIn = pNewBuffer_(dev, kBytes);
            void* bOut = pNewBuffer_(dev, kBytes);
            void* flt = pNewFilter_(dev, "RT");
            bool pass = false;
            if (bIn && bOut && flt) {
                pSetFilterImage_(flt, "color", bIn, 3, kW, kH, 0, 0, 0);
                pSetFilterImage_(flt, "output", bOut, 3, kW, kH, 0, 0, 0);
                pSetFilterBool_(flt, "hdr", true);
                pSetFilterInt_(flt, "quality", 6);
                pCommitFilter_(flt);
                pWriteBuffer_(bIn, 0, kBytes, inImg.data());
                pExecuteFilter_(flt);
                const char* errMsg = nullptr;
                if (pGetDeviceError_(dev, &errMsg) == 0) {
                    pReadBuffer_(bOut, 0, kBytes, outImg1.data());
                    pExecuteFilter_(flt);
                    if (pGetDeviceError_(dev, &errMsg) == 0) {
                        pReadBuffer_(bOut, 0, kBytes, outImg2.data());
                        float maxDiff = 0.0f;
                        float maxRunDelta = 0.0f;
                        for (size_t i = 0; i < outImg1.size(); ++i) {
                            if (!std::isfinite(outImg1[i]) || !std::isfinite(outImg2[i])) {
                                maxDiff = 999.0f;
                                break;
                            }
                            const float d1 = std::abs(outImg1[i] - 0.5f);
                            const float d2 = std::abs(outImg2[i] - 0.5f);
                            const float dr = std::abs(outImg1[i] - outImg2[i]);
                            if (d1 > maxDiff) maxDiff = d1;
                            if (d2 > maxDiff) maxDiff = d2;
                            if (dr > maxRunDelta) maxRunDelta = dr;
                        }
                        maxDiffOut = std::max(maxDiff, maxRunDelta);
                        pass = (maxDiff < 0.05f && maxRunDelta < 1e-3f);
                    }
                }
            }
            if (flt) pReleaseFilter_(flt);
            if (bOut) pReleaseBuffer_(bOut);
            if (bIn) pReleaseBuffer_(bIn);
            return pass;
        };

        auto validateAndAdoptDevice = [&](void* dev, const std::string& label, bool runSelfTest) -> bool {
            if (!dev) return false;
            const char* errMsg = nullptr;
            if (pGetDeviceError_(dev, &errMsg) != 0) {
                pReleaseDevice_(dev);
                return false;
            }
            pCommitDevice_(dev);
            if (pGetDeviceError_(dev, &errMsg) != 0) {
                pReleaseDevice_(dev);
                return false;
            }
            if (runSelfTest) {
                float maxDiff = -1.0f;
                if (!selfTestDevice(dev, maxDiff)) {
                    std::cerr << "[HdRadeonPathTracer] OIDN " << label
                              << " failed numerical self-test (maxDiff=" << maxDiff
                              << "); falling back to OIDN CPU\n";
                    if (isaac_radeon_trace_path()) {
                        char escLbl[128], extra[256];
                        isaac_radeon_json_escape(label.c_str(), escLbl, sizeof(escLbl));
                        std::snprintf(
                            extra,
                            sizeof(extra),
                            "\"backend\":\"%s\",\"max_diff\":%.6f,\"fallback\":\"CPU\"",
                            escLbl,
                            static_cast<double>(maxDiff));
                        isaac_radeon_trace_event("OIDN", "hip_selftest_failed", extra);
                    }
                    pReleaseDevice_(dev);
                    return false;
                }
            }
            device_ = dev;
            backendName_ = label;
            return true;
        };

        auto tryDiscreteHipDevice = [&](bool runSelfTest) -> bool {
            if (pGetNumPhysicalDevices_ && pGetPhysicalDeviceInt_ && pNewDeviceByID_) {
                const int nDevs = pGetNumPhysicalDevices_();
                int bestId = -1;
                std::string bestName;
                for (int i = 0; i < nDevs; ++i) {
                    if (pGetPhysicalDeviceInt_(i, "type") != 4) continue;
                    const char* rawName = pGetPhysicalDeviceString_ ? pGetPhysicalDeviceString_(i, "name") : nullptr;
                    const std::string devName = rawName ? std::string(rawName) : std::string("AMD Radeon GPU");
                    const bool isIntegrated = (devName.find("Graphics") != std::string::npos &&
                                               devName.find("RX ") == std::string::npos &&
                                               devName.find("PRO ") == std::string::npos);
                    if (bestId < 0 || !isIntegrated) {
                        bestId = i;
                        bestName = devName;
                        if (!isIntegrated) break;
                    }
                }
                if (bestId >= 0) {
                    void* dev = pNewDeviceByID_(bestId);
                    if (validateAndAdoptDevice(dev, "HIP (" + bestName + ")", runSelfTest)) {
                        return true;
                    }
                    return false;
                }
            }
            return validateAndAdoptDevice(pNewDevice_(4), "HIP (AMD Radeon GPU)", runSelfTest);
        };

        // Default to CPU backend: probing OIDN HIP dlopens libOpenImageDenoise_device_hip.so
        // (linked to system ROCm libamdhip64.so), which can collide with PyTorch's bundled ROCm
        // libhsa-runtime64.so inside Isaac Sim and suffers from upstream OIDN 2.5.x RDNA3/gfx1101
        // ck_conv_wmma non-deterministic corruption (maxDiff 0.45..3.98 on constant 0.5 grey).
        // Users on RDNA2 (ck_conv_dl) or fixed ROCm/OIDN builds can opt in with
        // ISAAC_RADEON_OIDN_BACKEND=auto|hip (guarded by the 2-run determinism self-test).
        const std::string backendPref = isaac_radeon::envChoice(
            "ISAAC_RADEON_OIDN_BACKEND",
            "cpu",
            {"cpu", "auto", "hip", "hip-unsafe"},
            "OIDN");
        const bool wantHip = (backendPref == "hip" || backendPref == "auto" || backendPref == "hip-unsafe");
        const bool forceHipUnsafe = (backendPref == "hip-unsafe");
        const std::string q = isaac_radeon::envChoice(
            "ISAAC_RADEON_OIDN_QUALITY",
            "",
            {"fast", "balanced", "high", "4", "5", "6"},
            "OIDN");
        if (q == "fast" || q == "4") qualityOverride_ = 4;
        else if (q == "balanced" || q == "5") qualityOverride_ = 5;
        else if (q == "high" || q == "6") qualityOverride_ = 6;

        bool ok = false;
        if (preferHip && wantHip) {
            ok = tryDiscreteHipDevice(/*runSelfTest=*/!forceHipUnsafe);
        }
        if (!ok) {
            ok = validateAndAdoptDevice(pNewDevice_(1), "CPU", /*runSelfTest=*/false);
        }
        if (!ok) {
            cleanup();
            return false;
        }

        filter_ = pNewFilter_(device_, "RT");
        if (!filter_) {
            cleanup();
            return false;
        }
        pSetFilterBool_(filter_, "hdr", true);
        // Monte Carlo path-traced G-buffers contain subpixel AA & multi-SPP variance;
        // cleanAux=false prevents OIDN from snapping smooth AA silhouettes to discrete aux edges.
        pSetFilterBool_(filter_, "cleanAux", false);

        ready_ = true;
        std::cerr << "[HdRadeonPathTracer] Intel OIDN 2.x AI Denoiser initialized on: "
                  << backendName_ << "\n";
        if (isaac_radeon_trace_path()) {
            char escBk[128], extra[256];
            isaac_radeon_json_escape(backendName_.c_str(), escBk, sizeof(escBk));
            std::snprintf(
                extra,
                sizeof(extra),
                "\"backend\":\"%s\",\"quality_override\":%d",
                escBk,
                qualityOverride_);
            isaac_radeon_trace_event("OIDN", "init_ok", extra);
        }
        return true;
    }

    bool available() const { return ready_; }
    const std::string& backendName() const { return backendName_; }

    void setQuality(const std::string& q) {
        int nextQ = 0;
        if (q == "fast" || q == "4") nextQ = 4;
        else if (q == "balanced" || q == "5") nextQ = 5;
        else if (q == "high" || q == "6") nextQ = 6;
        else return;
        qualityOverride_ = nextQ;
        if (ready_ && filter_ && pSetFilterInt_ && pCommitFilter_) {
            pSetFilterInt_(filter_, "quality", qualityOverride_);
            pCommitFilter_(filter_);
        }
    }

    // Denoises linear HDR vec4 buffers (16-byte pixel stride, reading xyz as FLOAT3)
    // and writes denoised linear HDR xyz (preserving alpha=1.0) into outRgba4.
    bool denoiseRgba4(
        uint32_t width,
        uint32_t height,
        const float* inColor4,
        const float* inAlbedo4,
        const float* inNormal4,
        float* outColor4,
        bool highQuality) {
        if (!ready_ || !inColor4 || !outColor4 || width == 0 || height == 0) {
            return false;
        }

        const size_t bytes4 = size_t(width) * size_t(height) * 4u * sizeof(float);
        const int targetQuality = (qualityOverride_ > 0) ? qualityOverride_ : (highQuality ? 6 : 4); // HIGH=6, BALANCED=5, FAST=4

        if (width != cachedW_ || height != cachedH_ || targetQuality != cachedQuality_) {
            releaseBuffers();
            colorBuf_ = pNewBuffer_(device_, bytes4);
            albedoBuf_ = pNewBuffer_(device_, bytes4);
            normalBuf_ = pNewBuffer_(device_, bytes4);
            outBuf_ = pNewBuffer_(device_, bytes4);
            if (!colorBuf_ || !albedoBuf_ || !normalBuf_ || !outBuf_) {
                releaseBuffers();
                return false;
            }

            // OIDN_FORMAT_FLOAT3 = 3, stride = 16 bytes (vec4)
            constexpr int kFormatFloat3 = 3;
            const size_t rowStride = size_t(width) * 16u;
            pSetFilterImage_(filter_, "color", colorBuf_, kFormatFloat3, width, height, 0, 16, rowStride);
            if (inAlbedo4) {
                pSetFilterImage_(filter_, "albedo", albedoBuf_, kFormatFloat3, width, height, 0, 16, rowStride);
            }
            if (inNormal4) {
                pSetFilterImage_(filter_, "normal", normalBuf_, kFormatFloat3, width, height, 0, 16, rowStride);
            }
            pSetFilterImage_(filter_, "output", outBuf_, kFormatFloat3, width, height, 0, 16, rowStride);
            pSetFilterInt_(filter_, "quality", targetQuality);
            pCommitFilter_(filter_);

            const char* errMsg = nullptr;
            if (pGetDeviceError_(device_, &errMsg) != 0) {
                std::cerr << "[HdRadeonPathTracer] OIDN commit error: "
                          << (errMsg ? errMsg : "unknown") << "\n";
                releaseBuffers();
                return false;
            }
            cachedW_ = width;
            cachedH_ = height;
            cachedQuality_ = targetQuality;
        }

        pWriteBuffer_(colorBuf_, 0, bytes4, inColor4);
        if (inAlbedo4) pWriteBuffer_(albedoBuf_, 0, bytes4, inAlbedo4);
        if (inNormal4) pWriteBuffer_(normalBuf_, 0, bytes4, inNormal4);

        pExecuteFilter_(filter_);

        const char* errMsg = nullptr;
        if (pGetDeviceError_(device_, &errMsg) != 0) {
            std::cerr << "[HdRadeonPathTracer] OIDN execute error: "
                      << (errMsg ? errMsg : "unknown") << "\n";
            return false;
        }

        pReadBuffer_(outBuf_, 0, bytes4, outColor4);
        return true;
    }

private:
    using FnNewDevice = void* (*)(int);
    using FnNewDeviceByID = void* (*)(int);
    using FnGetNumPhysicalDevices = int (*)();
    using FnGetPhysicalDeviceInt = int (*)(int, const char*);
    using FnGetPhysicalDeviceString = const char* (*)(int, const char*);
    using FnCommitDevice = void (*)(void*);
    using FnReleaseDevice = void (*)(void*);
    using FnGetDeviceError = int (*)(void*, const char**);
    using FnNewBuffer = void* (*)(void*, size_t);
    using FnWriteBuffer = void (*)(void*, size_t, size_t, const void*);
    using FnReadBuffer = void (*)(void*, size_t, size_t, void*);
    using FnReleaseBuffer = void (*)(void*);
    using FnNewFilter = void* (*)(void*, const char*);
    using FnReleaseFilter = void (*)(void*);
    using FnSetFilterImage = void (*)(void*, const char*, void*, int, size_t, size_t, size_t, size_t, size_t);
    using FnSetFilterBool = void (*)(void*, const char*, bool);
    using FnSetFilterInt = void (*)(void*, const char*, int);
    using FnCommitFilter = void (*)(void*);
    using FnExecuteFilter = void (*)(void*);

    void releaseBuffers() {
        if (colorBuf_ && pReleaseBuffer_) { pReleaseBuffer_(colorBuf_); colorBuf_ = nullptr; }
        if (albedoBuf_ && pReleaseBuffer_) { pReleaseBuffer_(albedoBuf_); albedoBuf_ = nullptr; }
        if (normalBuf_ && pReleaseBuffer_) { pReleaseBuffer_(normalBuf_); normalBuf_ = nullptr; }
        if (outBuf_ && pReleaseBuffer_) { pReleaseBuffer_(outBuf_); outBuf_ = nullptr; }
        cachedW_ = cachedH_ = 0;
        cachedQuality_ = -1;
    }

    void cleanup() {
        releaseBuffers();
        if (filter_ && pReleaseFilter_) { pReleaseFilter_(filter_); filter_ = nullptr; }
        if (device_ && pReleaseDevice_) { pReleaseDevice_(device_); device_ = nullptr; }
        if (lib_) { dlclose(lib_); lib_ = nullptr; }
        ready_ = false;
    }

    void* lib_ = nullptr;
    void* device_ = nullptr;
    void* filter_ = nullptr;
    void* colorBuf_ = nullptr;
    void* albedoBuf_ = nullptr;
    void* normalBuf_ = nullptr;
    void* outBuf_ = nullptr;

    uint32_t cachedW_ = 0;
    uint32_t cachedH_ = 0;
    int cachedQuality_ = -1;
    int qualityOverride_ = -1;
    bool initAttempted_ = false;
    bool ready_ = false;
    std::string backendName_;

    FnNewDevice pNewDevice_ = nullptr;
    FnNewDeviceByID pNewDeviceByID_ = nullptr;
    FnGetNumPhysicalDevices pGetNumPhysicalDevices_ = nullptr;
    FnGetPhysicalDeviceInt pGetPhysicalDeviceInt_ = nullptr;
    FnGetPhysicalDeviceString pGetPhysicalDeviceString_ = nullptr;
    FnCommitDevice pCommitDevice_ = nullptr;
    FnReleaseDevice pReleaseDevice_ = nullptr;
    FnGetDeviceError pGetDeviceError_ = nullptr;
    FnNewBuffer pNewBuffer_ = nullptr;
    FnWriteBuffer pWriteBuffer_ = nullptr;
    FnReadBuffer pReadBuffer_ = nullptr;
    FnReleaseBuffer pReleaseBuffer_ = nullptr;
    FnNewFilter pNewFilter_ = nullptr;
    FnReleaseFilter pReleaseFilter_ = nullptr;
    FnSetFilterImage pSetFilterImage_ = nullptr;
    FnSetFilterBool pSetFilterBool_ = nullptr;
    FnSetFilterInt pSetFilterInt_ = nullptr;
    FnCommitFilter pCommitFilter_ = nullptr;
    FnExecuteFilter pExecuteFilter_ = nullptr;
};

} // namespace radeon_pt
