import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from load_config import (
    get_aligned_data_path,
    get_ground_truth_path,
    get_image_path,
    get_raw_data_path,
    get_shapefile_path,
)

GETTERS = [
    (get_image_path, "image_folder", "image_files"),
    (get_raw_data_path, "raw_data_folder", "raw_data_files"),
    (get_shapefile_path, "shapefile_folder", "shapefiles"),
    (get_ground_truth_path, "ground_truth_folder", "ground_truth_files"),
    (get_aligned_data_path, "aligned_data_folder", "aligned_data_files"),
]


def _sample_config():
    return {
        "image_folder": "img",
        "image_files": ["a.tif", "b.tif"],
        "raw_data_folder": "raw",
        "raw_data_files": ["r.tif"],
        "shapefile_folder": "shp",
        "shapefiles": ["s.shp"],
        "ground_truth_folder": "gt",
        "ground_truth_files": ["g.tif"],
        "aligned_data_folder": "aligned",
        "aligned_data_files": ["al.tif"],
    }


@pytest.mark.parametrize("getter,folder_key,files_key", GETTERS)
def test_getters_valid_and_invalid_indices(getter, folder_key, files_key):
    cfg = _sample_config()
    expected = os.path.join(os.path.dirname(os.path.dirname(__file__)), cfg[folder_key], cfg[files_key][0])
    assert getter(cfg, 0) == expected

    with pytest.raises(IndexError, match=files_key):
        getter(cfg, 99)

    with pytest.raises(IndexError, match=files_key):
        getter(cfg, -1)

    with pytest.raises(IndexError, match=files_key):
        getter(cfg, True)

    cfg[files_key] = []
    with pytest.raises(IndexError, match="empty"):
        getter(cfg, 0)
