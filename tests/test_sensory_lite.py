import math
import binascii
import struct
import tempfile
import zlib
from pathlib import Path
import unittest

from experiments.sensory_lite.acoustic_lite import free_field_received_db
from experiments.sensory_lite.field_sensor import load_csv, sample_idw
from experiments.sensory_lite.png_lite import inspect_png
from experiments.sensory_lite.raycast_lite import _is_ignored, _normalized, _prefix_tuple, _vec3
from experiments.sensory_lite.sensory_frame import SensoryFrame

class SensoryLiteTests(unittest.TestCase):
    def test_free_field_6db_per_double_distance(self):
        self.assertAlmostEqual(
            free_field_received_db(80.0, 2.0),
            80.0 - 20.0 * math.log10(2.0),
            places=8,
        )

    def test_field_exact_point(self):
        self.assertEqual(sample_idw([(0, 0, 0, 42.0)], (0, 0, 0)), 42.0)

    def test_field_midpoint(self):
        value = sample_idw(
            [(0, 0, 0, 0.0), (2, 0, 0, 10.0)],
            (1, 0, 0),
            k=2,
            power=2,
        )
        self.assertAlmostEqual(value, 5.0)

    def test_invalid_idw_args(self):
        with self.assertRaises(ValueError):
            sample_idw([(0, 0, 0, 1.0)], (1, 0, 0), k=0)
        with self.assertRaises(ValueError):
            sample_idw([(0, 0, 0, 1.0)], (1, 0, 0), power=0)

    @staticmethod
    def _write_rgba_png(path, width, height, pixels):
        def chunk(kind, payload):
            return (struct.pack(">I", len(payload)) + kind + payload +
                    struct.pack(">I", binascii.crc32(kind + payload) & 0xffffffff))
        rows = b"".join(b"\x00" + pixels[y*width*4:(y+1)*width*4] for y in range(height))
        data = (b"\x89PNG\r\n\x1a\n" +
                chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)) +
                chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))
        Path(path).write_bytes(data)

    def test_png_nonuniform_detection(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "x.png"
            pixels = bytes([255,0,0,255, 0,255,0,255, 0,0,255,255, 255,255,255,255])
            self._write_rgba_png(p, 2, 2, pixels)
            info = inspect_png(p)
            self.assertTrue(info["non_uniform"])
            self.assertEqual((info["width"], info["height"]), (2,2))
            self.assertGreaterEqual(info["sample_red_dominant"], 1)

    def test_png_uniform_detection(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "x.png"
            self._write_rgba_png(p, 2, 2, bytes([12,12,12,255] * 4))
            self.assertFalse(inspect_png(p)["non_uniform"])

    def test_png_crc_corruption_is_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "x.png"
            self._write_rgba_png(p, 2, 2, bytes([255,0,0,255] * 4))
            data = bytearray(p.read_bytes())
            # Flip a byte inside IDAT payload without updating its CRC.
            pos = data.find(b"IDAT")
            self.assertGreater(pos, 0)
            data[pos + 4] ^= 0x01
            p.write_bytes(data)
            with self.assertRaises(ValueError):
                inspect_png(p)

    def test_vector_validation_and_ignore_prefix(self):
        self.assertEqual(_vec3([1, 2, 3], "x"), (1.0, 2.0, 3.0))
        with self.assertRaises(ValueError):
            _vec3([1, 2], "x")
        with self.assertRaises(ValueError):
            _normalized([0, 0, 0])
        self.assertTrue(_is_ignored("/World/Robot/link/collider", ["/World/Robot"]))
        self.assertFalse(_is_ignored("/World/Robot2/link", ["/World/Robot"]))

    def test_acoustic_input_validation(self):
        with self.assertRaises(ValueError):
            free_field_received_db(80.0, -1.0)
        with self.assertRaises(ValueError):
            free_field_received_db(float("nan"), 1.0)

    def test_duplicate_exact_field_samples_average(self):
        value = sample_idw(
            [(0, 0, 0, 2.0), (0, 0, 0, 6.0), (1, 0, 0, 100.0)],
            (0, 0, 0),
        )
        self.assertEqual(value, 4.0)

    def test_field_csv_validation(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "field.csv"
            p.write_text("x,y,z,value\n0,0,0,1\n", encoding="utf-8")
            self.assertEqual(load_csv(p), [(0.0, 0.0, 0.0, 1.0)])
            p.write_text("x,y,value\n0,0,1\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_csv(p)

    def test_sensory_frame_contract(self):
        frame = SensoryFrame("range", 1.25, "base_link", [1, 2], units="m")
        self.assertEqual(frame.to_dict()["modality"], "range")
        with self.assertRaises(ValueError):
            SensoryFrame("", 0.0, "base", None)
        with self.assertRaises(ValueError):
            SensoryFrame("imu", float("nan"), "base", None)

    def test_prefix_string_is_not_split_into_characters(self):
        self.assertEqual(_prefix_tuple("/World/Robot"), ("/World/Robot",))

    def test_field_csv_utf8_bom(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "field.csv"
            p.write_text("\ufeffx,y,z,value\n0,0,0,2\n", encoding="utf-8")
            self.assertEqual(load_csv(p), [(0.0, 0.0, 0.0, 2.0)])

    def test_png_requires_iend(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "x.png"
            self._write_rgba_png(p, 1, 1, bytes([255,0,0,255]))
            data=p.read_bytes()
            # Drop complete IEND chunk (12 bytes).
            p.write_bytes(data[:-12])
            with self.assertRaises(ValueError):
                inspect_png(p)

if __name__ == "__main__":
    unittest.main()
