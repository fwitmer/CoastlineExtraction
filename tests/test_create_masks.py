import os
import sys

import numpy as np

repo_root = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, repo_root)
sys.path.insert(0, os.path.join(repo_root, "data_preprocessing"))

import load_config

if not hasattr(load_config, "get_georeference_files"):
    load_config.get_georeference_files = lambda *args, **kwargs: []

from create_masks import WINDOW_NODATA_VALUE, _scale_ndwi_window


def test_scale_ndwi_window_excludes_nodata_and_keeps_valid_minus_one():
    raw = np.array(
        [
            [WINDOW_NODATA_VALUE, -1.0],
            [0.0, 1.0],
        ],
        dtype=np.float32,
    )

    scaled, mask_array = _scale_ndwi_window(raw)

    assert scaled.dtype == np.uint8
    assert mask_array.dtype == np.uint8
    np.testing.assert_array_equal(
        mask_array,
        np.array([[0, 1], [1, 1]], dtype=np.uint8),
    )
    np.testing.assert_array_equal(
        scaled,
        np.array([[0, 1], [128, 255]], dtype=np.uint8),
    )
