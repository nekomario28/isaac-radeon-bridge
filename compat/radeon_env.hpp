// Copyright 2026 isaac-radeon-bridge contributors
// SPDX-License-Identifier: Apache-2.0
//
// Typed, fail-closed C++ environment variable parsers backed by the unified
// chronological JSONL trace (`compat/radeon_trace.h`). Rejects malformed /
// non-finite values instead of silently coercing via `std::atoi`/`std::atof`.
#pragma once

#include "radeon_trace.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <string>

namespace isaac_radeon {

inline std::string trimLower(const char* raw) {
    if (!raw) return {};
    std::string s(raw);
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    s = s.substr(b, e - b);
    for (char& ch : s) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return s;
}

inline bool envBool(
    const char* name,
    bool fallback,
    const char* traceLayer = "PT_ENV") {
    const char* raw = std::getenv(name);
    if (!raw || !*raw) return fallback;
    const std::string s = trimLower(raw);
    if (s == "1" || s == "true" || s == "yes" || s == "on") return true;
    if (s == "0" || s == "false" || s == "no" || s == "off") return false;
    char escName[96], escRaw[96], extra[320];
    isaac_radeon_json_escape(name, escName, sizeof(escName));
    isaac_radeon_json_escape(raw, escRaw, sizeof(escRaw));
    std::snprintf(
        extra,
        sizeof(extra),
        "\"var\":\"%s\",\"raw\":\"%s\",\"fallback\":%s",
        escName,
        escRaw,
        fallback ? "true" : "false");
    isaac_radeon_trace_event(traceLayer, "env_invalid_bool", extra);
    return fallback;
}

inline int envInt(
    const char* name,
    int fallback,
    int minVal,
    int maxVal,
    const char* traceLayer = "PT_ENV") {
    const char* raw = std::getenv(name);
    if (!raw || !*raw) return fallback;
    char* end = nullptr;
    const long parsed = std::strtol(raw, &end, 10);
    while (end && *end && std::isspace(static_cast<unsigned char>(*end))) ++end;
    if (end == raw || (end && *end != '\0')) {
        char escName[96], escRaw[96], extra[320];
        isaac_radeon_json_escape(name, escName, sizeof(escName));
        isaac_radeon_json_escape(raw, escRaw, sizeof(escRaw));
        std::snprintf(
            extra,
            sizeof(extra),
            "\"var\":\"%s\",\"raw\":\"%s\",\"fallback\":%d",
            escName,
            escRaw,
            fallback);
        isaac_radeon_trace_event(traceLayer, "env_invalid_int", extra);
        return fallback;
    }
    const int clamped = static_cast<int>(std::clamp<long>(parsed, minVal, maxVal));
    if (clamped != parsed) {
        char escName[96], extra[256];
        isaac_radeon_json_escape(name, escName, sizeof(escName));
        std::snprintf(
            extra,
            sizeof(extra),
            "\"var\":\"%s\",\"raw\":%ld,\"effective\":%d",
            escName,
            parsed,
            clamped);
        isaac_radeon_trace_event(traceLayer, "env_clamped_int", extra);
    }
    return clamped;
}

inline float envFloat(
    const char* name,
    float fallback,
    float minVal,
    float maxVal,
    const char* traceLayer = "PT_ENV") {
    const char* raw = std::getenv(name);
    if (!raw || !*raw) return fallback;
    char* end = nullptr;
    const float parsed = std::strtof(raw, &end);
    while (end && *end && std::isspace(static_cast<unsigned char>(*end))) ++end;
    if (end == raw || (end && *end != '\0') || !std::isfinite(parsed)) {
        char escName[96], escRaw[96], extra[320];
        isaac_radeon_json_escape(name, escName, sizeof(escName));
        isaac_radeon_json_escape(raw, escRaw, sizeof(escRaw));
        std::snprintf(
            extra,
            sizeof(extra),
            "\"var\":\"%s\",\"raw\":\"%s\",\"fallback\":%.4f",
            escName,
            escRaw,
            static_cast<double>(fallback));
        isaac_radeon_trace_event(traceLayer, "env_invalid_float", extra);
        return fallback;
    }
    const float clamped = std::clamp(parsed, minVal, maxVal);
    if (clamped != parsed) {
        char escName[96], extra[256];
        isaac_radeon_json_escape(name, escName, sizeof(escName));
        std::snprintf(
            extra,
            sizeof(extra),
            "\"var\":\"%s\",\"raw\":%.4f,\"effective\":%.4f",
            escName,
            static_cast<double>(parsed),
            static_cast<double>(clamped));
        isaac_radeon_trace_event(traceLayer, "env_clamped_float", extra);
    }
    return clamped;
}

inline std::string envChoice(
    const char* name,
    const char* fallback,
    std::initializer_list<const char*> allowed,
    const char* traceLayer = "PT_ENV") {
    const char* raw = std::getenv(name);
    if (!raw || !*raw) return fallback ? std::string(fallback) : std::string();
    const std::string s = trimLower(raw);
    for (const char* opt : allowed) {
        if (opt && s == opt) {
            return s;
        }
    }
    char escName[96], escRaw[96], escFb[64], extra[384];
    isaac_radeon_json_escape(name, escName, sizeof(escName));
    isaac_radeon_json_escape(raw, escRaw, sizeof(escRaw));
    isaac_radeon_json_escape(fallback ? fallback : "", escFb, sizeof(escFb));
    std::snprintf(
        extra,
        sizeof(extra),
        "\"var\":\"%s\",\"raw\":\"%s\",\"fallback\":\"%s\"",
        escName,
        escRaw,
        escFb);
    isaac_radeon_trace_event(traceLayer, "env_invalid_choice", extra);
    return fallback ? std::string(fallback) : std::string();
}

}  // namespace isaac_radeon
