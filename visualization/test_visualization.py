import json
import struct
import tempfile
import unittest
from pathlib import Path

from .analysis import analyze, render

DATA = Path(__file__).resolve().parent / "data"


class AnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = analyze(DATA)

    def test_result_is_finite_json_with_attribution(self):
        text = json.dumps(self.result, allow_nan=False)
        self.assertEqual(self.result["schema"], "sampled-flow-plane-analysis/1")
        self.assertEqual(self.result["units"]["coordinates"], "m")
        self.assertEqual(self.result["units"]["velocity"], "m/s")
        self.assertEqual(self.result["units"]["kinematic_pressure"], "m^2/s^2")
        self.assertEqual(self.result["units"]["cp"], "dimensionless")
        self.assertEqual(self.result["reference"]["free_stream_speed_m_s"], 38.889)
        self.assertEqual(
            self.result["color_scales"],
            {"speed_m_s": [0.0, 65.0], "cp": [-2.0, 1.0]},
        )
        self.assertIn("OHC-1", text)
        self.assertIn("CC BY 4.0", text)
        self.assertIn("10.5281/zenodo.15012221", text)

    def test_polygon_topology_matches_inputs(self):
        c = self.result["planes"]["centreline_y0"]
        h = self.result["planes"]["horizontal_z055"]
        self.assertEqual(
            (c["point_count"], c["polygon_count"], c["polygon_vertex_count"]),
            (140823, 134349, 543445),
        )
        self.assertEqual(
            (h["point_count"], h["polygon_count"], h["polygon_vertex_count"]),
            (155529, 151359, 610548),
        )
        self.assertEqual(c["polygons_with_repeated_vertices"], 1)
        self.assertEqual(h["polygons_with_repeated_vertices"], 0)
        self.assertEqual(sum(c["polygon_size_histogram"].values()), 134349)
        self.assertEqual(sum(h["polygon_size_histogram"].values()), 151359)
        self.assertEqual(c["polygon_size_histogram"]["3"], 4874)
        self.assertEqual(c["polygon_size_histogram"]["4"], 120271)
        self.assertEqual(h["polygon_size_histogram"]["4"], 142227)
        self.assertEqual(self.result["totals"]["plane_count"], 2)
        self.assertEqual(self.result["totals"]["point_count"], 296352)
        self.assertEqual(self.result["totals"]["polygon_count"], 285708)
        self.assertEqual(self.result["totals"]["polygon_vertex_count"], 1153993)

    def test_fixed_scale_clipping_counts(self):
        c = self.result["planes"]["centreline_y0"]
        h = self.result["planes"]["horizontal_z055"]
        self.assertEqual(c["clipping"]["cp"]["outside"], 477)
        self.assertEqual(c["clipping"]["cp"]["above"], 477)
        self.assertEqual(c["clipping"]["cp"]["below"], 0)
        self.assertEqual(c["clipping"]["speed_m_s"]["outside"], 0)
        self.assertEqual(h["clipping"]["cp"]["outside"], 0)
        self.assertEqual(h["clipping"]["speed_m_s"]["outside"], 0)
        self.assertEqual(
            self.result["totals"]["points_outside_scale"],
            {"speed_m_s": 0, "cp": 477},
        )

    def test_field_extrema_and_bounds(self):
        c = self.result["planes"]["centreline_y0"]
        h = self.result["planes"]["horizontal_z055"]
        self.assertAlmostEqual(c["speed_m_s"]["min"], 0.0, places=6)
        self.assertAlmostEqual(c["speed_m_s"]["max"], 54.23299581389409, places=6)
        self.assertAlmostEqual(c["cp"]["min"], -1.662406049789869, places=6)
        self.assertAlmostEqual(c["cp"]["max"], 1.0072431113050573, places=6)
        self.assertAlmostEqual(h["speed_m_s"]["min"], 0.0, places=6)
        self.assertAlmostEqual(h["speed_m_s"]["max"], 48.64019584433922, places=6)
        self.assertAlmostEqual(h["cp"]["min"], -0.6753664921205904, places=6)
        self.assertAlmostEqual(h["cp"]["max"], 0.32435505198275344, places=6)
        self.assertEqual(c["bounds_m"]["x"], [-40.0, 80.0])
        self.assertAlmostEqual(c["bounds_m"]["z"][0], -0.3176000118255615, places=6)
        self.assertAlmostEqual(c["bounds_m"]["z"][1], 19.68239974975586, places=6)
        self.assertEqual(h["bounds_m"]["y"], [-22.0, 22.0])
        self.assertAlmostEqual(h["bounds_m"]["z"][0], 0.5499683022499084, places=6)


class RenderTests(unittest.TestCase):
    def test_render_creates_expected_pngs(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            paths = render(DATA, out)
            self.assertEqual(
                [Path(p).name for p in paths],
                ["plane_centreline_y0.png", "plane_horizontal_z055.png"],
            )
            for path_text in paths:
                path = Path(path_text)
                self.assertTrue(path.is_file())
                self.assertEqual(path.parent, out)
                payload = path.read_bytes()
                self.assertEqual(payload[:8], b"\x89PNG\r\n\x1a\n")
                width, height = struct.unpack(">II", payload[16:24])
                self.assertGreater(width, 1000)
                self.assertGreater(height, 600)

    def test_render_requires_existing_directory(self):
        with tempfile.TemporaryDirectory() as td:
            missing = Path(td) / "missing"
            with self.assertRaises(FileNotFoundError):
                render(DATA, missing)
            self.assertFalse(missing.exists())


if __name__ == "__main__":
    unittest.main()
