import importlib.util
import pathlib
import struct

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load_module():
    spec = importlib.util.spec_from_file_location(
        "inspect_cuda_fatbins", ROOT / "scripts/inspect-cuda-fatbins.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _build_entry(kind: int, sm: int, flags: int, payload: bytes, uncompressed_size: int | None = None) -> bytes:
    header_size = 64
    padded_size = ((len(payload) + 7) // 8) * 8
    padded_payload = payload + b"\x00" * (padded_size - len(payload))
    uncomp = len(payload) if uncompressed_size is None else uncompressed_size
    hdr = bytearray(header_size)
    struct.pack_into("<HHIQ", hdr, 0, kind, 1, header_size, padded_size)
    struct.pack_into("<I", hdr, 28, sm)
    struct.pack_into("<I", hdr, 40, flags)
    struct.pack_into("<Q", hdr, 48, uncomp)
    return bytes(hdr) + padded_payload


def _build_fatbin(entries: list[bytes]) -> bytes:
    payload = b"".join(entries)
    hdr = struct.pack("<IHHQ", 0xBA55ED50, 1, 16, len(payload))
    return hdr + payload


def test_parse_fatbin_selects_highest_ptx_within_max_sm():
    mod = _load_module()
    blob = _build_fatbin(
        [
            _build_entry(2, 75, 0, b"\x7fELFcubin75"),
            _build_entry(1, 75, 0x2000, b".version 7.0\n.target sm_75\n"),
            _build_entry(1, 86, 0x2000, b".version 8.0\n.target sm_86\n"),
            _build_entry(1, 90, 0x8000, b".version 8.5\n.target sm_90\n"),
        ]
    )

    parsed = mod.parse_fatbin_bytes(blob, max_sm=88)
    assert parsed["valid"] is True
    assert parsed["ptx_sms"] == [75, 86, 90]
    assert parsed["cubin_sms"] == [75]
    assert parsed["selected_ptx_sm"] == 86
    assert [e["compression"] for e in parsed["entries"]] == ["none", "lz4", "lz4", "zstd"]

    parsed_strict = mod.parse_fatbin_bytes(blob, max_sm=70)
    assert parsed_strict["valid"] is True
    assert parsed_strict["selected_ptx_sm"] is None


def test_parse_fatbin_rejects_malformed_containers():
    mod = _load_module()
    assert mod.parse_fatbin_bytes(b"short")["valid"] is False
    assert mod.parse_fatbin_bytes(b"\x00" * 32)["valid"] is False

    truncated = struct.pack("<IHHQ", 0xBA55ED50, 1, 16, 128) + b"\x00" * 16
    res = mod.parse_fatbin_bytes(truncated)
    assert res["valid"] is False
    assert res["error"] == "truncated_payload"


def test_inspect_binary_file_scans_multiple_embedded_fatbins(tmp_path):
    mod = _load_module()
    fb1 = _build_fatbin([_build_entry(1, 75, 0, b".target sm_75\n")])
    fb2 = _build_fatbin([_build_entry(2, 86, 0x8000, b"\x7fELF"), _build_entry(1, 90, 0x8000, b".target sm_90\n")])
    target = tmp_path / "sample.bin"
    target.write_bytes(b"HEADER" + fb1 + b"MIDDLE" + fb2 + b"TAIL")

    report = mod.inspect_binary_file(target, max_sm=88)
    assert report["total_modules"] == 2
    assert report["valid_modules"] == 2
    assert report["modules_with_ptx"] == 2
    assert report["modules_with_eligible_ptx"] == 1
    assert report["ptx_sm_histogram"] == {"75": 1, "90": 1}
    assert report["cubin_sm_histogram"] == {"86": 1}
    assert report["compression_histogram"] == {"none": 1, "zstd": 2}
