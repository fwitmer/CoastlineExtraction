import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "training_pipeline"))

from sam_mask_pairing import resolve_sam_mask_path

class TestResolveSamMaskPath(unittest.TestCase):
    def _touch(self, directory, filename):
        path = os.path.join(directory, filename)
        with open(path, "w", encoding="utf-8"):
            pass
        return path

    def test_matches_mask_clip_variant(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            img_name = "alaska_clip_01-of-10.tif"
            self._touch(tmpdir, img_name)
            expected = self._touch(tmpdir, "alaska_concatenated_ndwi_mask_clip_01-of-10.tif")
            self.assertEqual(resolve_sam_mask_path(tmpdir, img_name), expected)

    def test_falls_back_to_mask_without_clip(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            img_name = "alaska_clip_01-of-10.tif"
            self._touch(tmpdir, img_name)
            expected = self._touch(tmpdir, "alaska_concatenated_ndwi_mask_01-of-10.tif")
            self.assertEqual(resolve_sam_mask_path(tmpdir, img_name), expected)

    def test_prevents_self_pairing_when_clip_token_missing(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            img_name = "alaska_tile_01-of-10.tif"
            self._touch(tmpdir, img_name)
            self.assertIsNone(resolve_sam_mask_path(tmpdir, img_name))

    def test_returns_none_when_no_mask_exists(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            img_name = "alaska_clip_02-of-10.tif"
            self._touch(tmpdir, img_name)
            self.assertIsNone(resolve_sam_mask_path(tmpdir, img_name))


if __name__ == "__main__":
    unittest.main()
