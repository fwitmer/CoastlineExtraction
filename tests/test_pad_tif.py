import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin


class PadTifTest(unittest.TestCase):
    def test_cli_appends_zero_bands_without_user_input(self):
        script = Path(__file__).resolve().parents[1] / "pad_tif.py"
        pixels = np.arange(96, dtype=np.uint16).reshape(4, 4, 6) + 1000
        transform = from_origin(500000, 7300000, 3, 3)
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.tif"
            output = Path(directory) / "padded.tif"
            with rasterio.open(
                source, "w", driver="GTiff", count=4, width=6, height=4,
                dtype=pixels.dtype, crs="EPSG:32603", transform=transform,
            ) as dataset:
                dataset.write(pixels)

            result = subprocess.run(
                [sys.executable, script, source, "2", output],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            with rasterio.open(output) as dataset:
                self.assertEqual(dataset.count, 6)
                self.assertEqual(dataset.dtypes, ("uint16",) * 6)
                self.assertEqual(dataset.crs.to_epsg(), 32603)
                self.assertEqual(dataset.transform, transform)
                data = dataset.read()
                np.testing.assert_array_equal(data[:4], pixels)
                np.testing.assert_array_equal(data[4:], 0)
