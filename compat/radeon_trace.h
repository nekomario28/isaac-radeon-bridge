/* Copyright 2026 isaac-radeon-bridge contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Shared, zero-dependency, thread-safe chronological JSONL decision trace
 * across C shims, C++ Hydra/Vulkan engines, and Python compatibility layers.
 *
 * Enabled only when ISAAC_RADEON_TRACE_LOG (or legacy alias
 * ISAAC_RADEON_COMPAT_TRACE) is set to a non-empty file path. Zero I/O when
 * unset.
 */
#ifndef ISAAC_RADEON_TRACE_H
#define ISAAC_RADEON_TRACE_H

#include <fcntl.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#ifdef __cplusplus
extern "C" {
#endif

static inline const char* isaac_radeon_trace_path(void) {
    const char* p = getenv("ISAAC_RADEON_TRACE_LOG");
    if (p && p[0]) return p;
    p = getenv("ISAAC_RADEON_COMPAT_TRACE");
    if (p && p[0]) return p;
    return NULL;
}

static inline size_t isaac_radeon_json_escape(const char* src, char* dst, size_t dst_cap) {
    if (!dst || dst_cap == 0) return 0;
    size_t out = 0;
    if (!src) {
        dst[0] = '\0';
        return 0;
    }
    for (const unsigned char* s = (const unsigned char*)src; *s && out + 2 < dst_cap; ++s) {
        unsigned char c = *s;
        if (c == '"' || c == '\\') {
            if (out + 2 >= dst_cap) break;
            dst[out++] = '\\';
            dst[out++] = (char)c;
        } else if (c == '\n') {
            if (out + 2 >= dst_cap) break;
            dst[out++] = '\\';
            dst[out++] = 'n';
        } else if (c == '\r') {
            if (out + 2 >= dst_cap) break;
            dst[out++] = '\\';
            dst[out++] = 'r';
        } else if (c == '\t') {
            if (out + 2 >= dst_cap) break;
            dst[out++] = '\\';
            dst[out++] = 't';
        } else if (c < 0x20) {
            continue;
        } else {
            dst[out++] = (char)c;
        }
    }
    dst[out] = '\0';
    return out;
}

static inline void isaac_radeon_trace_write_raw(const char* json_line, size_t len) {
    const char* path = isaac_radeon_trace_path();
    if (!path || !json_line || len == 0) return;
    int fd = open(path, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
    if (fd < 0) return;
    ssize_t ignored = write(fd, json_line, len);
    (void)ignored;
    close(fd);
}

/* Emit a structured JSONL event with optional pre-formatted trailing JSON
 * fields (e.g. "\"device\":\"...\",\"scale\":0.50") or NULL/"" for none. */
static inline void isaac_radeon_trace_event(
    const char* layer,
    const char* action,
    const char* extra_json_fields) {
    const char* path = isaac_radeon_trace_path();
    if (!path) return;

    struct timespec ts;
    if (clock_gettime(CLOCK_REALTIME, &ts) != 0) {
        ts.tv_sec = 0;
        ts.tv_nsec = 0;
    }
    char esc_layer[64];
    char esc_action[96];
    isaac_radeon_json_escape(layer ? layer : "", esc_layer, sizeof(esc_layer));
    isaac_radeon_json_escape(action ? action : "", esc_action, sizeof(esc_action));

    char buf[1024];
    int n = 0;
    if (extra_json_fields && extra_json_fields[0]) {
        n = snprintf(
            buf,
            sizeof(buf),
            "{\"ts\":%lld.%06ld,\"pid\":%ld,\"layer\":\"%s\",\"action\":\"%s\",%s}\n",
            (long long)ts.tv_sec,
            ts.tv_nsec / 1000L,
            (long)getpid(),
            esc_layer,
            esc_action,
            extra_json_fields);
    } else {
        n = snprintf(
            buf,
            sizeof(buf),
            "{\"ts\":%lld.%06ld,\"pid\":%ld,\"layer\":\"%s\",\"action\":\"%s\"}\n",
            (long long)ts.tv_sec,
            ts.tv_nsec / 1000L,
            (long)getpid(),
            esc_layer,
            esc_action);
    }
    if (n > 0 && (size_t)n < sizeof(buf)) {
        isaac_radeon_trace_write_raw(buf, (size_t)n);
    }
}

#ifdef __cplusplus
}
#endif

#endif /* ISAAC_RADEON_TRACE_H */
