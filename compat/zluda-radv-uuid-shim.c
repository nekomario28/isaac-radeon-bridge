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

typedef struct
{
    char bytes[16];
} hipUUID;

typedef int hipDevice_t;
typedef int hipError_t;

typedef hipError_t (*hip_device_get_uuid_fn)(hipUUID*, hipDevice_t);
typedef hipError_t (*hip_device_get_pci_bus_id_fn)(char*, int, hipDevice_t);

static void* g_hip_handle;
static hip_device_get_uuid_fn g_real_get_uuid;
static hip_device_get_pci_bus_id_fn g_real_get_pci_bus_id;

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
 * Optional chronological audit trail (inspired by multi-layer Real->Served
 * trace discipline). Enabled only when ISAAC_RADEON_COMPAT_TRACE is set to a
 * writable path; zero I/O when unset.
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
    const char* trace_path = getenv("ISAAC_RADEON_COMPAT_TRACE");
    if (!trace_path || !trace_path[0])
    {
        return;
    }

    struct timespec ts;
    if (clock_gettime(CLOCK_REALTIME, &ts) != 0)
    {
        ts.tv_sec = 0;
        ts.tv_nsec = 0;
    }

    char line[512];
    const int len = snprintf(
        line,
        sizeof(line),
        "{\"layer\":\"SHIM\",\"ts\":%lld.%09ld,\"pid\":%ld,\"fn\":\"hipDeviceGetUuid\","
        "\"device\":%d,\"hip_result\":%d,\"action\":\"%s\",\"pci_bus_id\":\"%s\","
        "\"expected_pci\":\"%s\",\"real_uuid\":\"%s\",\"served_uuid\":\"%s\"}\n",
        (long long)ts.tv_sec,
        ts.tv_nsec,
        (long)getpid(),
        (int)device,
        (int)hip_result,
        action ? action : "",
        pci_bus_id ? pci_bus_id : "",
        expected_pci ? expected_pci : "",
        real_uuid ? real_uuid : "",
        served_uuid ? served_uuid : "");
    if (len <= 0 || (size_t)len >= sizeof(line))
    {
        return;
    }

    const int fd = open(trace_path, O_WRONLY | O_CREAT | O_APPEND, 0644);
    if (fd < 0)
    {
        return;
    }
    const ssize_t written = write(fd, line, (size_t)len);
    (void)written;
    close(fd);
}

static void resolve_real_hip(void)
{
    if (g_real_get_uuid && g_real_get_pci_bus_id)
    {
        return;
    }

    if (!g_hip_handle)
    {
        const char* runtime = getenv("ISAAC_RADEON_HIP_RUNTIME");
        if (!runtime || !runtime[0])
        {
            runtime = "libamdhip64.so";
        }
        g_hip_handle = dlopen(runtime, RTLD_LAZY | RTLD_LOCAL);
    }

    if (g_hip_handle)
    {
        if (!g_real_get_uuid)
        {
            void* sym = dlsym(g_hip_handle, "hipDeviceGetUuid");
            memcpy(&g_real_get_uuid, &sym, sizeof(g_real_get_uuid));
        }
        if (!g_real_get_pci_bus_id)
        {
            void* sym = dlsym(g_hip_handle, "hipDeviceGetPCIBusId");
            memcpy(&g_real_get_pci_bus_id, &sym, sizeof(g_real_get_pci_bus_id));
        }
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
