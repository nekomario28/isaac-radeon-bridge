#define _GNU_SOURCE

#include <ctype.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "radeon_trace.h"

typedef struct
{
    char bytes[16];
} hipUUID;

typedef int hipDevice_t;
typedef int hipError_t;

typedef hipError_t (*hip_device_get_uuid_fn)(hipUUID*, hipDevice_t);
typedef hipError_t (*hip_device_get_pci_bus_id_fn)(char*, int, hipDevice_t);
typedef hipError_t (*hip_func_get_attribute_fn)(int*, int, void*);
typedef hipError_t (*hip_error_query_fn)(void);

static void* g_hip_handle;
static hip_device_get_uuid_fn g_real_get_uuid;
static hip_device_get_pci_bus_id_fn g_real_get_pci_bus_id;
static hip_func_get_attribute_fn g_real_func_get_attribute;
static hip_error_query_fn g_real_peek_at_last_error;
static hip_error_query_fn g_real_get_last_error;

static void format_uuid_hex(const unsigned char bytes[16], char out[37])
{
    snprintf(
        out,
        37,
        "%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
        bytes[0],
        bytes[1],
        bytes[2],
        bytes[3],
        bytes[4],
        bytes[5],
        bytes[6],
        bytes[7],
        bytes[8],
        bytes[9],
        bytes[10],
        bytes[11],
        bytes[12],
        bytes[13],
        bytes[14],
        bytes[15]);
}

/*
 * Optional chronological audit trail (unified across C shim, C++ PathTracer,
 * and Python layers). Enabled when ISAAC_RADEON_TRACE_LOG (or legacy alias
 * ISAAC_RADEON_COMPAT_TRACE) is set to a writable path; zero I/O when unset.
 */
static void emit_trace_event(
    const char* action,
    hipDevice_t device,
    hipError_t hip_result,
    const char* pci_bus_id,
    const char* expected_pci,
    const char* real_uuid,
    const char* served_uuid)
{
    const char* trace_path = isaac_radeon_trace_path();
    if (!trace_path || !trace_path[0])
    {
        return;
    }

    char esc_pci[64], esc_exp[64], esc_real[64], esc_srv[64], extra[512];
    isaac_radeon_json_escape(pci_bus_id ? pci_bus_id : "", esc_pci, sizeof(esc_pci));
    isaac_radeon_json_escape(expected_pci ? expected_pci : "", esc_exp, sizeof(esc_exp));
    isaac_radeon_json_escape(real_uuid ? real_uuid : "", esc_real, sizeof(esc_real));
    isaac_radeon_json_escape(served_uuid ? served_uuid : "", esc_srv, sizeof(esc_srv));

    const int len = snprintf(
        extra,
        sizeof(extra),
        "\"fn\":\"hipDeviceGetUuid\",\"device\":%d,\"hip_result\":%d,"
        "\"pci_bus_id\":\"%s\",\"expected_pci\":\"%s\",\"real_uuid\":\"%s\",\"served_uuid\":\"%s\"",
        (int)device,
        (int)hip_result,
        esc_pci,
        esc_exp,
        esc_real,
        esc_srv);
    if (len <= 0 || (size_t)len >= sizeof(extra))
    {
        return;
    }
    isaac_radeon_trace_event("SHIM", action ? action : "", extra);
}

static void* resolve_hip_sym(const char* name)
{
    const char* runtime = getenv("ISAAC_RADEON_HIP_RUNTIME");
    if (runtime && runtime[0])
    {
        if (!g_hip_handle)
        {
            g_hip_handle = dlopen(runtime, RTLD_LAZY | RTLD_LOCAL);
        }
        return g_hip_handle ? dlsym(g_hip_handle, name) : NULL;
    }

    /*
     * Prefer RTLD_NEXT so we always call the exact libamdhip64 already active
     * in the process's global symbol chain (e.g. preloaded host ROCm
     * /opt/rocm/lib/libamdhip64.so.7) rather than accidentally dlopen-ing a
     * second unversioned copy such as PyTorch's bundled torch/lib/libamdhip64.so.
     */
    void* sym = dlsym(RTLD_NEXT, name);
    if (sym)
    {
        return sym;
    }

    if (!g_hip_handle)
    {
        g_hip_handle = dlopen("libamdhip64.so.7", RTLD_LAZY | RTLD_LOCAL | RTLD_NOLOAD);
        if (!g_hip_handle)
        {
            g_hip_handle = dlopen("libamdhip64.so.6", RTLD_LAZY | RTLD_LOCAL | RTLD_NOLOAD);
        }
        if (!g_hip_handle)
        {
            g_hip_handle = dlopen("libamdhip64.so", RTLD_LAZY | RTLD_LOCAL);
        }
    }
    return g_hip_handle ? dlsym(g_hip_handle, name) : NULL;
}

static void resolve_real_hip(void)
{
    if (g_real_get_uuid && g_real_get_pci_bus_id && g_real_func_get_attribute &&
        g_real_peek_at_last_error && g_real_get_last_error)
    {
        return;
    }

    if (!g_real_get_uuid)
    {
        void* sym = resolve_hip_sym("hipDeviceGetUuid");
        memcpy(&g_real_get_uuid, &sym, sizeof(g_real_get_uuid));
    }
    if (!g_real_get_pci_bus_id)
    {
        void* sym = resolve_hip_sym("hipDeviceGetPCIBusId");
        memcpy(&g_real_get_pci_bus_id, &sym, sizeof(g_real_get_pci_bus_id));
    }
    if (!g_real_func_get_attribute)
    {
        void* sym = resolve_hip_sym("hipFuncGetAttribute");
        memcpy(&g_real_func_get_attribute, &sym, sizeof(g_real_func_get_attribute));
    }
    if (!g_real_peek_at_last_error)
    {
        void* sym = resolve_hip_sym("hipPeekAtLastError");
        memcpy(&g_real_peek_at_last_error, &sym, sizeof(g_real_peek_at_last_error));
    }
    if (!g_real_get_last_error)
    {
        void* sym = resolve_hip_sym("hipGetLastError");
        memcpy(&g_real_get_last_error, &sym, sizeof(g_real_get_last_error));
    }
}

static int hex_nibble(char c)
{
    if (c >= '0' && c <= '9')
    {
        return c - '0';
    }
    c = (char)tolower((unsigned char)c);
    if (c >= 'a' && c <= 'f')
    {
        return c - 'a' + 10;
    }
    return -1;
}

static int parse_uuid(const char* text, unsigned char out[16])
{
    unsigned int nibble_count = 0;
    int high = -1;

    if (!text)
    {
        return 0;
    }

    memset(out, 0, 16);
    for (; *text; ++text)
    {
        if (*text == '-')
        {
            continue;
        }
        const int value = hex_nibble(*text);
        if (value < 0 || nibble_count >= 32)
        {
            return 0;
        }
        if ((nibble_count & 1U) == 0)
        {
            high = value;
        }
        else
        {
            out[nibble_count / 2U] = (unsigned char)((high << 4) | value);
        }
        ++nibble_count;
    }
    return nibble_count == 32;
}

/*
 * ZLUDA forwards cuDeviceGetUuid[_v2]() to hipDeviceGetUuid().  RADV and HIP
 * describe the same physical AMD GPU with different UUID schemes, while
 * Omniverse CudaInterop requires the CUDA UUID to equal the Vulkan UUID.
 *
 * This interposer changes only that identity token, and only after the real
 * HIP call succeeds and the real PCI bus id matches the launcher's selected
 * physical device.  It does not synthesize a device or CUDA capability.
 */
hipError_t hipDeviceGetUuid(hipUUID* uuid, hipDevice_t device)
{
    resolve_real_hip();
    if (!g_real_get_uuid)
    {
        emit_trace_event("missing_real_hip", device, 1, "", "", "", "");
        return 1;
    }

    const hipError_t result = g_real_get_uuid(uuid, device);
    if (result != 0)
    {
        emit_trace_event("real_hip_error", device, result, "", "", "", "");
        return result;
    }

    char real_uuid_str[37] = { 0 };
    if (uuid)
    {
        format_uuid_hex((const unsigned char*)uuid->bytes, real_uuid_str);
    }

    const char* expected_pci = getenv("ISAAC_RADEON_ZLUDA_PCI_BUS_ID");
    const char* vulkan_uuid = getenv("ISAAC_RADEON_VULKAN_DEVICE_UUID");
    if (!expected_pci || !expected_pci[0] || !vulkan_uuid || !vulkan_uuid[0] ||
        !g_real_get_pci_bus_id)
    {
        emit_trace_event(
            "passthrough_unconfigured",
            device,
            result,
            "",
            expected_pci ? expected_pci : "",
            real_uuid_str,
            real_uuid_str);
        return result;
    }

    char pci_bus_id[32] = { 0 };
    if (g_real_get_pci_bus_id(pci_bus_id, (int)sizeof(pci_bus_id), device) != 0 ||
        strcmp(pci_bus_id, expected_pci) != 0)
    {
        emit_trace_event(
            "passthrough_pci_mismatch",
            device,
            result,
            pci_bus_id,
            expected_pci,
            real_uuid_str,
            real_uuid_str);
        return result;
    }

    unsigned char parsed_uuid[16];
    if (!parse_uuid(vulkan_uuid, parsed_uuid))
    {
        emit_trace_event(
            "passthrough_invalid_uuid",
            device,
            result,
            pci_bus_id,
            expected_pci,
            real_uuid_str,
            real_uuid_str);
        return result;
    }

    char served_uuid_str[37] = { 0 };
    format_uuid_hex(parsed_uuid, served_uuid_str);
    memcpy(uuid->bytes, parsed_uuid, sizeof(parsed_uuid));
    emit_trace_event(
        "rewritten",
        device,
        result,
        pci_bus_id,
        expected_pci,
        real_uuid_str,
        served_uuid_str);
    return result;
}

/*
 * CUDA 13.4's static cudart (bundled in warp-lang >= 1.18 / Isaac Lab v3.1.0+)
 * queries export table GUID 21318c60-9714-3248-8ca6-41ff7324c8f2 during init
 * and aborts initialization if cuGetExportTable fails.  ZLUDA v7-preview.3
 * (targeting CUDA 13.0) does not define this table yet.
 *
 * Always delegate to ZLUDA's real cuGetExportTable first; only when it fails
 * for this exact GUID, return a zero-slot header-only table (size = sizeof(void*)).
 * Because table[0] reports 0 function slots, cudart takes its standard CUDA 12/13.0
 * code path without invoking any spoofed entrypoints.
 */
typedef int (*cu_get_export_table_fn)(const void**, const void*);
typedef int (*cu_event_record_with_flags_fn)(void*, void*, unsigned int);
typedef int (*cu_stream_wait_event_fn)(void*, void*, unsigned int);
typedef hipError_t (*hip_event_record_fn)(void*, void*);
typedef hipError_t (*hip_stream_get_capture_info_v2_fn)(
    void*, int*, uint64_t*, void**, const void***, size_t*);
typedef hipError_t (*hip_graph_add_event_node_fn)(
    void**, void*, const void* const*, size_t, void*);
typedef hipError_t (*hip_stream_update_capture_deps_fn)(void*, void**, size_t, unsigned int);

static void* g_cuda_handle;
static cu_get_export_table_fn g_real_cu_get_export_table;
static cu_event_record_with_flags_fn g_real_cu_event_record_with_flags;
static cu_stream_wait_event_fn g_real_cu_stream_wait_event;
static hip_event_record_fn g_real_hip_event_record;
static hip_stream_get_capture_info_v2_fn g_real_hip_stream_get_capture_info_v2;
static hip_graph_add_event_node_fn g_real_hip_graph_add_event_record_node;
static hip_graph_add_event_node_fn g_real_hip_graph_add_event_wait_node;
static hip_stream_update_capture_deps_fn g_real_hip_stream_update_capture_deps;

static void* resolve_cuda_sym(const char* name)
{
    const char* cuda_rt = getenv("ISAAC_RADEON_CUDA_RUNTIME");
    if (cuda_rt && cuda_rt[0])
    {
        if (!g_cuda_handle)
        {
            g_cuda_handle = dlopen(cuda_rt, RTLD_LAZY | RTLD_LOCAL);
        }
        return g_cuda_handle ? dlsym(g_cuda_handle, name) : NULL;
    }

    void* sym = dlsym(RTLD_NEXT, name);
    if (sym)
    {
        return sym;
    }

    if (!g_cuda_handle)
    {
        g_cuda_handle = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL | RTLD_NOLOAD);
        if (!g_cuda_handle)
        {
            g_cuda_handle = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
        }
    }
    return g_cuda_handle ? dlsym(g_cuda_handle, name) : NULL;
}

static const void* g_cuda134_empty_export_table[1] = {
    (const void*)sizeof(void*),
};

static const unsigned char kCuda134ExportGuid[16] = {
    0x21, 0x31, 0x8c, 0x60, 0x97, 0x14, 0x32, 0x48,
    0x8c, 0xa6, 0x41, 0xff, 0x73, 0x24, 0xc8, 0xf2,
};

int cuGetExportTable(const void** ppExportTable, const void* pExportTableId)
{
    if (!g_real_cu_get_export_table)
    {
        void* sym = resolve_cuda_sym("cuGetExportTable");
        memcpy(&g_real_cu_get_export_table, &sym, sizeof(g_real_cu_get_export_table));
    }

    const int rc = g_real_cu_get_export_table
        ? g_real_cu_get_export_table(ppExportTable, pExportTableId)
        : 500;
    if (rc == 0)
    {
        return 0;
    }

    const char* disabled = getenv("ISAAC_RADEON_DISABLE_CUDA134_EXPORT_TABLE_FALLBACK");
    if ((!disabled || strcmp(disabled, "1") != 0) &&
        ppExportTable && pExportTableId &&
        memcmp(pExportTableId, kCuda134ExportGuid, sizeof(kCuda134ExportGuid)) == 0)
    {
        *ppExportTable = g_cuda134_empty_export_table;
        isaac_radeon_trace_event("SHIM", "cuda134_export_table_empty_header", "\"guid\":\"21318c60-9714-3248-8ca6-41ff7324c8f2\"");
        return 0;
    }

    return rc;
}

/*
 * External-event CUDA Graph capture support (`CU_EVENT_RECORD_EXTERNAL = 1`,
 * `CU_EVENT_WAIT_EXTERNAL = 1`, used by Isaac Sim 7.0 `ovphysx`/`ovstage`
 * `rl_step_capture.py`):
 *   1. ZLUDA currently rejects `cuEventRecordWithFlags(..., flags != 0)` with
 *      `CUDA_ERROR_INVALID_VALUE` because ROCm 6.4.0 lacked `hipEventRecordWithFlags`.
 *   2. Even on ROCm >= 6.4.2 / 7.x / 10.x, calling `hipEventRecordWithFlags(..., 1)`
 *      and `hipStreamWaitEvent(..., 1)` across forked/joined streams inside a single
 *      capture triggers a use-after-free segfault inside `libamdhip64.so`.
 *
 * Emitting the spec-identical explicit HIP Graph node via
 * `hipStreamGetCaptureInfo_v2` + `hipGraphAddEvent{Record,Wait}Node` +
 * `hipStreamUpdateCaptureDependencies(..., hipStreamSetCaptureDependencies)`
 * works on ROCm 6.4.0 through 10.x with zero UAF.  All other flags delegate
 * untouched to ZLUDA; opt-out via `ISAAC_RADEON_DISABLE_EXT_EVENT_GRAPH_FIX=1`.
 */
static int add_external_event_graph_node(void* stream, void* ev, int is_record)
{
    if (!g_real_hip_stream_get_capture_info_v2)
    {
        void* sym = resolve_hip_sym("hipStreamGetCaptureInfo_v2");
        memcpy(&g_real_hip_stream_get_capture_info_v2, &sym, sizeof(g_real_hip_stream_get_capture_info_v2));
    }
    if (!g_real_hip_graph_add_event_record_node)
    {
        void* sym = resolve_hip_sym("hipGraphAddEventRecordNode");
        memcpy(&g_real_hip_graph_add_event_record_node, &sym, sizeof(g_real_hip_graph_add_event_record_node));
    }
    if (!g_real_hip_graph_add_event_wait_node)
    {
        void* sym = resolve_hip_sym("hipGraphAddEventWaitNode");
        memcpy(&g_real_hip_graph_add_event_wait_node, &sym, sizeof(g_real_hip_graph_add_event_wait_node));
    }
    if (!g_real_hip_stream_update_capture_deps)
    {
        void* sym = resolve_hip_sym("hipStreamUpdateCaptureDependencies");
        memcpy(&g_real_hip_stream_update_capture_deps, &sym, sizeof(g_real_hip_stream_update_capture_deps));
    }

    hip_graph_add_event_node_fn add_fn = is_record
        ? g_real_hip_graph_add_event_record_node
        : g_real_hip_graph_add_event_wait_node;
    if (!g_real_hip_stream_get_capture_info_v2 || !g_real_hip_stream_update_capture_deps || !add_fn)
    {
        return -1;
    }

    int status = 0;
    void* graph = NULL;
    const void** deps = NULL;
    size_t num_deps = 0;
    const hipError_t cap_rc =
        g_real_hip_stream_get_capture_info_v2(stream, &status, NULL, &graph, &deps, &num_deps);
    if (cap_rc != 0 || status != 1 || !graph)
    {
        return -1; /* Stream is not actively capturing */
    }

    void* node = NULL;
    const hipError_t add_rc = add_fn(&node, graph, deps, num_deps, ev);
    if (add_rc != 0)
    {
        return (int)add_rc;
    }
    /* hipStreamSetCaptureDependencies == 1 */
    const hipError_t upd_rc = g_real_hip_stream_update_capture_deps(stream, &node, 1, 1U);
    if (upd_rc == 0)
    {
        isaac_radeon_trace_event(
            "SHIM",
            is_record ? "ext_event_record_graph_node" : "ext_event_wait_graph_node",
            "\"flags\":1");
    }
    return (int)upd_rc;
}

int cuEventRecordWithFlags(void* ev, void* stream, unsigned int flags)
{
    if (!g_real_cu_event_record_with_flags)
    {
        void* sym = resolve_cuda_sym("cuEventRecordWithFlags");
        memcpy(&g_real_cu_event_record_with_flags, &sym, sizeof(g_real_cu_event_record_with_flags));
    }

    const char* disabled = getenv("ISAAC_RADEON_DISABLE_EXT_EVENT_GRAPH_FIX");
    if ((!disabled || strcmp(disabled, "1") != 0) && flags == 1U)
    {
        const int graph_rc = add_external_event_graph_node(stream, ev, 1);
        if (graph_rc >= 0)
        {
            return graph_rc;
        }
        if (!g_real_hip_event_record)
        {
            void* sym = resolve_hip_sym("hipEventRecord");
            memcpy(&g_real_hip_event_record, &sym, sizeof(g_real_hip_event_record));
        }
        if (g_real_hip_event_record)
        {
            return (int)g_real_hip_event_record(ev, stream);
        }
    }

    return g_real_cu_event_record_with_flags
        ? g_real_cu_event_record_with_flags(ev, stream, flags)
        : 1;
}

int cuEventRecordWithFlags_ptsz(void* ev, void* stream, unsigned int flags)
{
    return cuEventRecordWithFlags(ev, stream ? stream : (void*)(uintptr_t)2, flags);
}

int cuStreamWaitEvent(void* stream, void* ev, unsigned int flags)
{
    if (!g_real_cu_stream_wait_event)
    {
        void* sym = resolve_cuda_sym("cuStreamWaitEvent");
        memcpy(&g_real_cu_stream_wait_event, &sym, sizeof(g_real_cu_stream_wait_event));
    }

    const char* disabled = getenv("ISAAC_RADEON_DISABLE_EXT_EVENT_GRAPH_FIX");
    if ((!disabled || strcmp(disabled, "1") != 0) && flags == 1U)
    {
        const int graph_rc = add_external_event_graph_node(stream, ev, 0);
        if (graph_rc >= 0)
        {
            return graph_rc;
        }
        return g_real_cu_stream_wait_event ? g_real_cu_stream_wait_event(stream, ev, 0U) : 1;
    }

    return g_real_cu_stream_wait_event
        ? g_real_cu_stream_wait_event(stream, ev, flags)
        : 1;
}

int cuStreamWaitEvent_ptsz(void* stream, void* ev, unsigned int flags)
{
    return cuStreamWaitEvent(stream ? stream : (void*)(uintptr_t)2, ev, flags);
}

/*
 * ZLUDA translates CUDA Driver API cuFuncGetAttribute() to HIP Runtime API
 * hipFuncGetAttribute().  CUDA 11.8+ / 13.4 static cudart (e.g. CUB inside
 * warp-lang >= 1.18) queries optional cluster attributes (>= 10, which equals
 * HIP_FUNC_ATTRIBUTE_MAX in ROCm).  In HIP, hipFuncGetAttribute() returns
 * hipErrorInvalidValue (1) AND latches thread-local g_lastError = 1, whereas
 * CUDA Driver API cuFuncGetAttribute() is stateless and never poisons runtime
 * lastError.  In hybrid PyTorch-ROCm + Warp-ZLUDA processes sharing the same
 * libamdhip64.so, that leaked sticky error causes the next PyTorch kernel's
 * hipGetLastError() check to fail spuriously with hipErrorInvalidValue.
 *
 * Delegate to real hipFuncGetAttribute() first and return its exact status
 * unchanged (zero spoofed values).  Only if an out-of-range attribute (>= 10)
 * fails with hipErrorInvalidValue (1) AND the thread's HIP last error was
 * hipSuccess (0) before the call, clear the newly-latched sticky error.
 */
hipError_t hipFuncGetAttribute(int* pi, int attr, void* func)
{
    resolve_real_hip();
    if (!g_real_func_get_attribute)
    {
        return 1;
    }

    const hipError_t prev_err = g_real_peek_at_last_error ? g_real_peek_at_last_error() : 0;
    const hipError_t rc = g_real_func_get_attribute(pi, attr, func);
    const char* disabled = getenv("ISAAC_RADEON_DISABLE_HIP_ATTR_ERROR_GUARD");
    if ((!disabled || strcmp(disabled, "1") != 0) &&
        attr >= 10 && rc == 1 && prev_err == 0 && g_real_get_last_error)
    {
        (void)g_real_get_last_error();
        char extra[96];
        snprintf(extra, sizeof(extra), "\"attr\":%d,\"hip_result\":%d", attr, (int)rc);
        isaac_radeon_trace_event("SHIM", "hip_func_attr_cleared_sticky_error", extra);
    }
    return rc;
}
