import importlib.util
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load_module():
    spec = importlib.util.spec_from_file_location(
        "probe_zluda_attributes", ROOT / "scripts/probe-zluda-attributes.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_format_uuid_canonical_hyphenation():
    mod = _load_module()
    raw = bytes.fromhex("00000000030000000000000000000000")
    assert mod.format_uuid(raw) == "00000000-0300-0000-0000-000000000000"


def test_classify_capability_boundary_detects_honest_mempool_and_uuid_match():
    mod = _load_module()
    report = {
        "device_uuid": "00000000-0300-0000-0000-000000000000",
        "expected_uuid": "00000000-0300-0000-0000-000000000000",
        "attributes": {
            "COMPUTE_CAPABILITY_MAJOR": {"id": 75, "rc": 0, "value": 8},
            "COMPUTE_CAPABILITY_MINOR": {"id": 76, "rc": 0, "value": 8},
            "MEMORY_POOLS_SUPPORTED": {"id": 115, "rc": 0, "value": 0},
            "VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED": {"id": 102, "rc": 0, "value": 1},
            "HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED": {"id": 103, "rc": 0, "value": 1},
            "COOPERATIVE_LAUNCH": {"id": 95, "rc": 0, "value": 0},
        },
    }
    summary = mod.classify_capability_boundary(report)
    assert summary == {
        "advertised_sm": 88,
        "mempools_honestly_disabled": True,
        "vmm_supported": True,
        "posix_fd_handle_supported": True,
        "cooperative_launch_supported": False,
        "uuid_matches_expected": True,
    }


def test_classify_capability_boundary_flags_uuid_mismatch():
    mod = _load_module()
    report = {
        "device_uuid": "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa",
        "expected_uuid": "00000000-0300-0000-0000-000000000000",
        "attributes": {},
    }
    summary = mod.classify_capability_boundary(report)
    assert summary["advertised_sm"] is None
    assert summary["uuid_matches_expected"] is False
