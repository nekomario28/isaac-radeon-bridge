"""Small dependency-free PNG inspector for LDR viewport smoke tests.

Supports non-interlaced, 8-bit grayscale/RGB/GA/RGBA PNGs. It is intentionally
small: the purpose is to reject stale/blank capture false-positives without
pulling Pillow into the Kit process.
"""
from __future__ import annotations

from pathlib import Path
import binascii
import struct
import zlib

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_CHANNELS = {0: 1, 2: 3, 4: 2, 6: 4}


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa, pb, pc = abs(p-a), abs(p-b), abs(p-c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def _unfilter(raw: bytes, width: int, height: int, bpp: int) -> bytes:
    stride = width * bpp
    expected = height * (stride + 1)
    if len(raw) != expected:
        raise ValueError(f"unexpected decompressed size {len(raw)} != {expected}")
    out = bytearray(height * stride)
    src = 0
    for y in range(height):
        filt = raw[src]
        src += 1
        row = bytearray(raw[src:src+stride])
        src += stride
        prev_off = (y-1) * stride
        for x in range(stride):
            left = row[x-bpp] if x >= bpp else 0
            up = out[prev_off+x] if y else 0
            up_left = out[prev_off+x-bpp] if y and x >= bpp else 0
            if filt == 0:
                pass
            elif filt == 1:
                row[x] = (row[x] + left) & 0xFF
            elif filt == 2:
                row[x] = (row[x] + up) & 0xFF
            elif filt == 3:
                row[x] = (row[x] + ((left + up) >> 1)) & 0xFF
            elif filt == 4:
                row[x] = (row[x] + _paeth(left, up, up_left)) & 0xFF
            else:
                raise ValueError(f"unsupported PNG filter {filt}")
        off = y * stride
        out[off:off+stride] = row
    return bytes(out)


def decode_png(path) -> dict:
    data = Path(path).read_bytes()
    if data[:8] != PNG_SIGNATURE:
        raise ValueError("not a PNG")
    pos = 8
    ihdr = None
    idat = []
    saw_iend = False
    while pos + 12 <= len(data):
        length = struct.unpack(">I", data[pos:pos+4])[0]
        kind = data[pos+4:pos+8]
        payload = data[pos+8:pos+8+length]
        if len(payload) != length or pos + 12 + length > len(data):
            raise ValueError("truncated PNG chunk")
        stored_crc = struct.unpack(">I", data[pos+8+length:pos+12+length])[0]
        actual_crc = binascii.crc32(kind + payload) & 0xFFFFFFFF
        if stored_crc != actual_crc:
            raise ValueError(f"PNG CRC mismatch for {kind!r}")
        pos += 12 + length
        if kind == b"IHDR":
            ihdr = payload
        elif kind == b"IDAT":
            idat.append(payload)
        elif kind == b"IEND":
            saw_iend = True
            break
    if not saw_iend:
        raise ValueError("missing IEND")
    if ihdr is None or len(ihdr) != 13:
        raise ValueError("missing/invalid IHDR")
    width, height, bit_depth, color_type, compression, filtering, interlace = struct.unpack(">IIBBBBB", ihdr)
    if width < 1 or height < 1:
        raise ValueError("invalid dimensions")
    if bit_depth != 8 or color_type not in _CHANNELS:
        raise ValueError(f"unsupported PNG format depth={bit_depth} color={color_type}")
    if compression != 0 or filtering != 0 or interlace != 0:
        raise ValueError("unsupported PNG compression/filter/interlace mode")
    if not idat:
        raise ValueError("missing IDAT")
    channels = _CHANNELS[color_type]
    pixels = _unfilter(zlib.decompress(b"".join(idat)), width, height, channels)

    return {
        "bytes": len(data),
        "width": width,
        "height": height,
        "bit_depth": bit_depth,
        "color_type": color_type,
        "channels": channels,
        "pixels": pixels,
    }


def inspect_png(path) -> dict:
    decoded = decode_png(path)
    width = decoded["width"]
    height = decoded["height"]
    bit_depth = decoded["bit_depth"]
    color_type = decoded["color_type"]
    channels = decoded["channels"]
    pixels = decoded["pixels"]

    # Sample up to ~8192 pixels and ignore alpha for content variance.
    count = width * height
    step = max(1, count // 8192)
    lo, hi = 255, 0
    unique = set()
    sampled = 0
    red_dominant = 0
    for i in range(0, count, step):
        off = i * channels
        if color_type in (0, 4):
            rgb = (pixels[off],) * 3
        else:
            rgb = tuple(pixels[off:off+3])
        unique.add(rgb)
        sampled += 1
        if rgb[0] >= rgb[1] + 20 and rgb[0] >= rgb[2] + 20:
            red_dominant += 1
        lo = min(lo, *rgb)
        hi = max(hi, *rgb)
    return {
        "bytes": decoded["bytes"],
        "width": width,
        "height": height,
        "bit_depth": bit_depth,
        "color_type": color_type,
        "sample_unique_rgb": len(unique),
        "sample_channel_span": hi - lo,
        "sampled_pixels": sampled,
        "sample_red_dominant": red_dominant,
        "sample_red_dominant_ratio": (red_dominant / sampled) if sampled else 0.0,
        "non_uniform": len(unique) > 1 and (hi - lo) >= 4,
    }
