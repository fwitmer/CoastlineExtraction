import os
import sys
import warnings

import numpy as np

repo_root = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, repo_root)
sys.path.insert(0, os.path.join(repo_root, "data_preprocessing"))

import load_config

if not hasattr(load_config, "get_georeference_files"):
    load_config.get_georeference_files = lambda *args, **kwargs: []

from create_masks import compute_ndwi


def test_compute_ndwi_zero_denominator_no_nan_or_warning():
    green = np.array([[0.0, 100.0], [300.0, 0.0]], dtype=np.float32)
    nir = np.array([[0.0, 100.0], [100.0, 200.0]], dtype=np.float32)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ndwi = compute_ndwi(green, nir)

    assert len(caught) == 0
    assert ndwi.dtype == np.float32
    assert not np.isnan(ndwi).any()
    np.testing.assert_allclose(
        ndwi,
        np.array([[0.0, 0.0], [0.5, -1.0]], dtype=np.float32),
    )
