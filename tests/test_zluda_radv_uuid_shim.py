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

