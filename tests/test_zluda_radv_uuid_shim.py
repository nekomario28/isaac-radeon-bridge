import ctypes
import json
import pathlib
import subprocess


ROOT = pathlib.Path(__file__).resolve().parents[1]


class HipUuid(ctypes.Structure):
    _fields_ = [("bytes", ctypes.c_ubyte * 16)]


def _compile(tmp_path: pathlib.Path, name: str, source: str) -> pathlib.Path:
    src = tmp_path / f"{name}.c"
    out = tmp_path / f"lib{name}.so"
    src.write_text(source)
    subprocess.run(
        ["cc", "-shared", "-fPIC", "-O2", f"-I{ROOT / 'compat'}", str(src), "-o", str(out), "-ldl"],
        check=True,
    )
    return out


def test_uuid_rewrite_is_pci_scoped_and_uses_exact_vulkan_uuid(tmp_path, monkeypatch):
    fake_hip = _compile(
        tmp_path,
        "fakehip",
        r'''
        #include <string.h>
        typedef struct { char bytes[16]; } hipUUID;
        int hipDeviceGetUuid(hipUUID *uuid, int device) {
            (void)device;
            memset(uuid->bytes, 0x5a, 16);
            return 0;
        }
        int hipDeviceGetPCIBusId(char *out, int len, int device) {
            (void)device;
            const char *pci = "0000:03:00.0";
            if (len <= (int)strlen(pci)) return 1;
            strcpy(out, pci);
            return 0;
        }
        ''',
    )
    shim = _compile(
        tmp_path,
        "uuidshim",
        (ROOT / "compat/zluda-radv-uuid-shim.c").read_text(),
    )

    monkeypatch.setenv("ISAAC_RADEON_HIP_RUNTIME", str(fake_hip))
    monkeypatch.setenv("ISAAC_RADEON_ZLUDA_PCI_BUS_ID", "0000:03:00.0")
    monkeypatch.setenv(
        "ISAAC_RADEON_VULKAN_DEVICE_UUID", "00000000-0300-0000-0000-000000000000"
    )

    lib = ctypes.CDLL(str(shim))
    lib.hipDeviceGetUuid.argtypes = [ctypes.POINTER(HipUuid), ctypes.c_int]
    lib.hipDeviceGetUuid.restype = ctypes.c_int

    uuid = HipUuid()
    assert lib.hipDeviceGetUuid(ctypes.byref(uuid), 0) == 0
    assert bytes(uuid.bytes).hex() == "00000000030000000000000000000000"

    monkeypatch.setenv("ISAAC_RADEON_ZLUDA_PCI_BUS_ID", "0000:73:00.0")
    uuid = HipUuid()
    assert lib.hipDeviceGetUuid(ctypes.byref(uuid), 0) == 0
    assert bytes(uuid.bytes) == b"Z" * 16


def test_invalid_uuid_does_not_modify_real_hip_identity(tmp_path, monkeypatch):
    fake_hip = _compile(
        tmp_path,
        "fakehip_invalid",
        r'''
        #include <string.h>
        typedef struct { char bytes[16]; } hipUUID;
        int hipDeviceGetUuid(hipUUID *uuid, int device) {
            (void)device;
            memset(uuid->bytes, 0x33, 16);
            return 0;
        }
        int hipDeviceGetPCIBusId(char *out, int len, int device) {
            (void)device;
            const char *pci = "0000:03:00.0";
            if (len <= (int)strlen(pci)) return 1;
            strcpy(out, pci);
            return 0;
        }
        ''',
    )
    shim = _compile(
        tmp_path,
        "uuidshim_invalid",
        (ROOT / "compat/zluda-radv-uuid-shim.c").read_text(),
    )

    monkeypatch.setenv("ISAAC_RADEON_HIP_RUNTIME", str(fake_hip))
    monkeypatch.setenv("ISAAC_RADEON_ZLUDA_PCI_BUS_ID", "0000:03:00.0")
    monkeypatch.setenv("ISAAC_RADEON_VULKAN_DEVICE_UUID", "not-a-uuid")

    lib = ctypes.CDLL(str(shim))
    lib.hipDeviceGetUuid.argtypes = [ctypes.POINTER(HipUuid), ctypes.c_int]
    lib.hipDeviceGetUuid.restype = ctypes.c_int
    uuid = HipUuid()
    assert lib.hipDeviceGetUuid(ctypes.byref(uuid), 0) == 0
    assert bytes(uuid.bytes) == b"3" * 16


def test_compat_trace_records_real_and_served_uuids(tmp_path, monkeypatch):
    fake_hip = _compile(
        tmp_path,
        "fakehip_trace",
        r'''
        #include <string.h>
        typedef struct { char bytes[16]; } hipUUID;
        int hipDeviceGetUuid(hipUUID *uuid, int device) {
            (void)device;
            memset(uuid->bytes, 0xaa, 16);
            return 0;
        }
        int hipDeviceGetPCIBusId(char *out, int len, int device) {
            (void)device;
            const char *pci = "0000:03:00.0";
            if (len <= (int)strlen(pci)) return 1;
            strcpy(out, pci);
            return 0;
        }
        ''',
    )
    shim = _compile(
        tmp_path,
        "uuidshim_trace",
        (ROOT / "compat/zluda-radv-uuid-shim.c").read_text(),
    )
    trace_file = tmp_path / "compat-trace.jsonl"

    monkeypatch.setenv("ISAAC_RADEON_HIP_RUNTIME", str(fake_hip))
    monkeypatch.setenv("ISAAC_RADEON_ZLUDA_PCI_BUS_ID", "0000:03:00.0")
    monkeypatch.setenv(
        "ISAAC_RADEON_VULKAN_DEVICE_UUID", "00000000-0300-0000-0000-000000000000"
    )
    monkeypatch.setenv("ISAAC_RADEON_COMPAT_TRACE", str(trace_file))

    lib = ctypes.CDLL(str(shim))
    lib.hipDeviceGetUuid.argtypes = [ctypes.POINTER(HipUuid), ctypes.c_int]
    lib.hipDeviceGetUuid.restype = ctypes.c_int

    uuid = HipUuid()
    assert lib.hipDeviceGetUuid(ctypes.byref(uuid), 0) == 0

    monkeypatch.setenv("ISAAC_RADEON_ZLUDA_PCI_BUS_ID", "0000:73:00.0")
    assert lib.hipDeviceGetUuid(ctypes.byref(uuid), 0) == 0

    records = [json.loads(line) for line in trace_file.read_text().splitlines()]
    assert len(records) == 2

    assert records[0]["layer"] == "SHIM"
    assert records[0]["fn"] == "hipDeviceGetUuid"
    assert records[0]["action"] == "rewritten"
    assert records[0]["pci_bus_id"] == "0000:03:00.0"
    assert records[0]["real_uuid"] == "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
    assert records[0]["served_uuid"] == "00000000-0300-0000-0000-000000000000"

    assert records[1]["action"] == "passthrough_pci_mismatch"
    assert records[1]["real_uuid"] == "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
    assert records[1]["served_uuid"] == "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"

    # Also verify canonical ISAAC_RADEON_TRACE_LOG takes precedence over legacy ISAAC_RADEON_COMPAT_TRACE
    unified_trace = tmp_path / "unified-trace.jsonl"
    monkeypatch.setenv("ISAAC_RADEON_TRACE_LOG", str(unified_trace))
    monkeypatch.setenv("ISAAC_RADEON_ZLUDA_PCI_BUS_ID", "0000:03:00.0")
    assert lib.hipDeviceGetUuid(ctypes.byref(uuid), 0) == 0
    unified_records = [json.loads(line) for line in unified_trace.read_text().splitlines()]
    assert len(unified_records) == 1
    assert unified_records[0]["layer"] == "SHIM"
    assert unified_records[0]["action"] == "rewritten"
    assert unified_records[0]["pci_bus_id"] == "0000:03:00.0"


def test_cuda134_export_table_fallback_is_guid_scoped_and_opt_out(tmp_path, monkeypatch):
    fake_cuda = _compile(
        tmp_path,
        "fakecuda_export",
        r'''
        #include <string.h>
        static const void *kRealTable[2] = { (const void*)(2 * sizeof(void*)), (const void*)0x1234 };
        static const unsigned char kRealGuid[16] = {
            0xaa, 0xbb, 0xcc, 0xdd, 0x11, 0x22, 0x33, 0x44,
            0x55, 0x66, 0x77, 0x88, 0x99, 0x00, 0xee, 0xff
        };
        int cuGetExportTable(const void **ppExportTable, const void *pExportTableId) {
            if (pExportTableId && memcmp(pExportTableId, kRealGuid, 16) == 0) {
                *ppExportTable = kRealTable;
                return 0;
            }
            return 500;
        }
        ''',
    )
    shim = _compile(
        tmp_path,
        "uuidshim_export",
        (ROOT / "compat/zluda-radv-uuid-shim.c").read_text(),
    )
    monkeypatch.setenv("ISAAC_RADEON_CUDA_RUNTIME", str(fake_cuda))

    lib = ctypes.CDLL(str(shim))
    lib.cuGetExportTable.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
    lib.cuGetExportTable.restype = ctypes.c_int

    # 1. Real ZLUDA export table succeeds untouched
    real_guid = (ctypes.c_ubyte * 16)(
        0xAA, 0xBB, 0xCC, 0xDD, 0x11, 0x22, 0x33, 0x44,
        0x55, 0x66, 0x77, 0x88, 0x99, 0x00, 0xEE, 0xFF,
    )
    out_ptr = ctypes.c_void_p(0)
    assert lib.cuGetExportTable(ctypes.byref(out_ptr), real_guid) == 0
    assert ctypes.c_size_t.from_address(out_ptr.value).value == 2 * ctypes.sizeof(ctypes.c_void_p)

    # 2. Unknown GUID returns real error (500) without spoofing
    unknown_guid = (ctypes.c_ubyte * 16)(*([0x12] * 16))
    out_ptr = ctypes.c_void_p(0)
    assert lib.cuGetExportTable(ctypes.byref(out_ptr), unknown_guid) == 500
    assert out_ptr.value in (0, None)

    # 3. Exact CUDA 13.4 GUID returns 0-slot header-only table (size == sizeof(void*))
    cuda134_guid = (ctypes.c_ubyte * 16)(
        0x21, 0x31, 0x8C, 0x60, 0x97, 0x14, 0x32, 0x48,
        0x8C, 0xA6, 0x41, 0xFF, 0x73, 0x24, 0xC8, 0xF2,
    )
    out_ptr = ctypes.c_void_p(0)
    assert lib.cuGetExportTable(ctypes.byref(out_ptr), cuda134_guid) == 0
    assert out_ptr.value not in (0, None)
    assert ctypes.c_size_t.from_address(out_ptr.value).value == ctypes.sizeof(ctypes.c_void_p)

    # 4. Opt-out env disables fallback cleanly
    monkeypatch.setenv("ISAAC_RADEON_DISABLE_CUDA134_EXPORT_TABLE_FALLBACK", "1")
    out_ptr = ctypes.c_void_p(0)
    assert lib.cuGetExportTable(ctypes.byref(out_ptr), cuda134_guid) == 500


def test_hip_func_get_attribute_clears_only_leaked_sticky_error(tmp_path, monkeypatch):
    fake_hip = _compile(
        tmp_path,
        "fakehip_attr",
        r'''
        static int g_last_err = 0;
        void fake_set_last_error(int err) { g_last_err = err; }
        int hipPeekAtLastError(void) { return g_last_err; }
        int hipGetLastError(void) { int e = g_last_err; g_last_err = 0; return e; }
        int hipFuncGetAttribute(int *pi, int attr, void *func) {
            (void)func;
            if (attr < 10 && attr >= 0) {
                if (pi) *pi = 1024;
                return 0;
            }
            if (g_last_err == 0) g_last_err = 1; /* hipErrorInvalidValue */
            return 1;
        }
        ''',
    )
    shim = _compile(
        tmp_path,
        "uuidshim_attr",
        (ROOT / "compat/zluda-radv-uuid-shim.c").read_text(),
    )
    monkeypatch.setenv("ISAAC_RADEON_HIP_RUNTIME", str(fake_hip))

    hip = ctypes.CDLL(str(fake_hip))
    shim_lib = ctypes.CDLL(str(shim))
    shim_lib.hipFuncGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_void_p]
    shim_lib.hipFuncGetAttribute.restype = ctypes.c_int

    val = ctypes.c_int(0)
    # 1. Valid attribute (<10) succeeds and leaves error == 0
    assert shim_lib.hipFuncGetAttribute(ctypes.byref(val), 0, None) == 0
    assert val.value == 1024
    assert hip.hipPeekAtLastError() == 0

    # 2. Out-of-range CUDA cluster attribute (>=10) returns 1 faithfully AND clears leaked sticky error
    assert shim_lib.hipFuncGetAttribute(ctypes.byref(val), 16, None) == 1
    assert hip.hipPeekAtLastError() == 0

    # 3. Pre-existing sticky error is NEVER swallowed
    hip.fake_set_last_error(7)
    assert shim_lib.hipFuncGetAttribute(ctypes.byref(val), 16, None) == 1
    assert hip.hipPeekAtLastError() == 7
    assert hip.hipGetLastError() == 7

    # 4. In-range failure (attr < 0) does NOT clear sticky error
    assert shim_lib.hipFuncGetAttribute(ctypes.byref(val), -1, None) == 1
    assert hip.hipPeekAtLastError() == 1
    assert hip.hipGetLastError() == 1

    # 5. Opt-out env preserves raw HIP sticky error
    monkeypatch.setenv("ISAAC_RADEON_DISABLE_HIP_ATTR_ERROR_GUARD", "1")
    assert shim_lib.hipFuncGetAttribute(ctypes.byref(val), 16, None) == 1
    assert hip.hipPeekAtLastError() == 1


def test_external_event_graph_capture_nodes_and_opt_out(tmp_path, monkeypatch):
    fake_hip = _compile(
        tmp_path,
        "fakehip_ext_ev",
        r'''
        #include <stddef.h>
        #include <stdint.h>
        static int g_capturing = 0;
        static int g_rec_nodes = 0;
        static int g_wait_nodes = 0;
        static int g_upd_calls = 0;
        static unsigned int g_last_upd_flags = 999;
        static int g_hip_rec_calls = 0;
        static void* g_fake_graph = (void*)0x1111;
        static const void* g_fake_dep = (const void*)0x2222;
        void fake_set_capturing(int v) { g_capturing = v; }
        int fake_rec_nodes(void) { return g_rec_nodes; }
        int fake_wait_nodes(void) { return g_wait_nodes; }
        int fake_upd_calls(void) { return g_upd_calls; }
        unsigned int fake_last_upd_flags(void) { return g_last_upd_flags; }
        int fake_hip_rec_calls(void) { return g_hip_rec_calls; }

        int hipStreamGetCaptureInfo_v2(void* s, int* st, uint64_t* id, void** g, const void*** deps, size_t* n) {
            (void)s; (void)id;
            if (st) *st = g_capturing;
            if (g) *g = (g_capturing == 1) ? g_fake_graph : NULL;
            if (deps) *deps = (g_capturing == 1) ? &g_fake_dep : NULL;
            if (n) *n = (g_capturing == 1) ? 1 : 0;
            return 0;
        }
        int hipGraphAddEventRecordNode(void** out, void* g, const void* const* deps, size_t n, void* ev) {
            (void)deps; (void)n; (void)ev;
            if (g != g_fake_graph) return 1;
            if (out) *out = (void*)0x3333;
            g_rec_nodes++;
            return 0;
        }
        int hipGraphAddEventWaitNode(void** out, void* g, const void* const* deps, size_t n, void* ev) {
            (void)deps; (void)n; (void)ev;
            if (g != g_fake_graph) return 1;
            if (out) *out = (void*)0x4444;
            g_wait_nodes++;
            return 0;
        }
        int hipStreamUpdateCaptureDependencies(void* s, void** nodes, size_t n, unsigned int flags) {
            (void)s; (void)nodes;
            if (n != 1) return 1;
            g_upd_calls++;
            g_last_upd_flags = flags;
            return 0;
        }
        int hipEventRecord(void* ev, void* s) {
            (void)ev; (void)s;
            g_hip_rec_calls++;
            return 0;
        }
        ''',
    )
    fake_cuda = _compile(
        tmp_path,
        "fakecuda_ext_ev",
        r'''
        static int g_cu_rec_calls = 0;
        static int g_cu_wait_calls = 0;
        static unsigned int g_cu_wait_last_flags = 999;
        int fake_cu_rec_calls(void) { return g_cu_rec_calls; }
        int fake_cu_wait_calls(void) { return g_cu_wait_calls; }
        unsigned int fake_cu_wait_last_flags(void) { return g_cu_wait_last_flags; }
        int cuEventRecordWithFlags(void* ev, void* s, unsigned int flags) {
            (void)ev; (void)s;
            g_cu_rec_calls++;
            return (flags == 0) ? 0 : 1; /* mirrors ZLUDA rejecting flags != 0 */
        }
        int cuStreamWaitEvent(void* s, void* ev, unsigned int flags) {
            (void)s; (void)ev;
            g_cu_wait_calls++;
            g_cu_wait_last_flags = flags;
            return (flags <= 1) ? 0 : 1;
        }
        ''',
    )
    shim = _compile(
        tmp_path,
        "uuidshim_ext_ev",
        (ROOT / "compat/zluda-radv-uuid-shim.c").read_text(),
    )
    monkeypatch.setenv("ISAAC_RADEON_HIP_RUNTIME", str(fake_hip))
    monkeypatch.setenv("ISAAC_RADEON_CUDA_RUNTIME", str(fake_cuda))

    hip = ctypes.CDLL(str(fake_hip))
    cu = ctypes.CDLL(str(fake_cuda))
    lib = ctypes.CDLL(str(shim))
    lib.cuEventRecordWithFlags.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint]
    lib.cuEventRecordWithFlags.restype = ctypes.c_int
    lib.cuStreamWaitEvent.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint]
    lib.cuStreamWaitEvent.restype = ctypes.c_int

    s = ctypes.c_void_p(0xAAAA)
    ev = ctypes.c_void_p(0xBBBB)

    # 1. During active capture, flags=1 creates explicit EventWait / EventRecord graph nodes
    #    with hipStreamSetCaptureDependencies (1) without calling ZLUDA's rejecting path.
    hip.fake_set_capturing(1)
    assert lib.cuStreamWaitEvent(s, ev, 1) == 0
    assert lib.cuEventRecordWithFlags(ev, s, 1) == 0
    assert hip.fake_wait_nodes() == 1
    assert hip.fake_rec_nodes() == 1
    assert hip.fake_upd_calls() == 2
    assert hip.fake_last_upd_flags() == 1
    assert cu.fake_cu_rec_calls() == 0
    assert cu.fake_cu_wait_calls() == 0

    # 2. Outside capture, external flags return CUDA_ERROR_INVALID_VALUE (1),
    #    and invalidated capture returns CUDA_ERROR_STREAM_CAPTURE_INVALIDATED (901),
    #    matching the CUDA Driver API spec.
    hip.fake_set_capturing(0)
    assert lib.cuEventRecordWithFlags(ev, s, 1) == 1
    assert lib.cuStreamWaitEvent(s, ev, 1) == 1
    assert cu.fake_cu_rec_calls() == 0
    assert cu.fake_cu_wait_calls() == 0

    hip.fake_set_capturing(2)
    assert lib.cuEventRecordWithFlags(ev, s, 1) == 901
    assert lib.cuStreamWaitEvent(s, ev, 1) == 901

    # 3. Unknown/invalid flags (>=2) pass straight through unchanged (zero spoofing)
    hip.fake_set_capturing(1)
    assert lib.cuEventRecordWithFlags(ev, s, 99) == 1
    assert lib.cuStreamWaitEvent(s, ev, 99) == 1
    assert cu.fake_cu_rec_calls() == 1
    assert cu.fake_cu_wait_calls() == 1

    # 4. Opt-out env restores raw ZLUDA delegation even for flags=1 during capture
    monkeypatch.setenv("ISAAC_RADEON_DISABLE_EXT_EVENT_GRAPH_FIX", "1")
    assert lib.cuEventRecordWithFlags(ev, s, 1) == 1
    assert cu.fake_cu_rec_calls() == 2


