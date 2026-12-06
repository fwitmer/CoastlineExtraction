import os
import sys

import numpy as np
import rasterio
from rasterio.transform import from_bounds

repo_root = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, repo_root)
sys.path.insert(0, os.path.join(repo_root, "data_preprocessing"))

import load_config

if not hasattr(load_config, "get_augment_tiles_output_folder"):
    load_config.get_augment_tiles_output_folder = lambda config: os.path.join(
        repo_root, config.get("augment_tiles_output_folder", "processed_data/results_augment_tiles")
    )

from augment_tiles import _is_original_image_tile, augment_tiles


def test_is_original_image_tile_ignores_directory_names():
    for folder in ["D:/my_rotation_data/tiles", "D:/mask_tiles", "D:/tiles_flip"]:
        assert _is_original_image_tile(os.path.join(folder, "scene_01-of-10.tif")) is True
        assert _is_original_image_tile(os.path.join(folder, "scene_concatenated_ndwi_mask_01-of-10.tif")) is False
        assert _is_original_image_tile(os.path.join(folder, "scene_01-of-10_rot90.tif")) is False
        assert _is_original_image_tile(os.path.join(folder, "scene_01-of-10_flip.tif")) is False
        assert _is_original_image_tile(os.path.join(folder, "scene_01-of-10_rot90_flip.tif")) is False


def test_augment_tiles_works_when_directory_name_contains_keywords(tmp_path):
    tiles_dir = tmp_path / "mask_rot_flip_tiles"
    out_dir = tmp_path / "out"
    tiles_dir.mkdir()

    profile = {
        "driver": "GTiff",
        "height": 4,
        "width": 4,
        "count": 1,
        "dtype": "uint8",
        "transform": from_bounds(0, 0, 4, 4, 4, 4),
    }
    img_path = tiles_dir / "scene_01-of-01.tif"
    mask_path = tiles_dir / "scene_concatenated_ndwi_mask_01-of-01.tif"
    with rasterio.open(img_path, "w", **profile) as dst:
        dst.write(np.arange(16, dtype=np.uint8).reshape(1, 4, 4))
    with rasterio.open(mask_path, "w", **profile) as dst:
        dst.write(np.ones((1, 4, 4), dtype=np.uint8))

    augment_tiles(str(tiles_dir), str(out_dir))

    created = sorted(p.name for p in out_dir.glob("*.tif"))
    assert len(created) == 14
    assert "scene_01-of-01_rot90_flip.tif" in created
    assert "scene_concatenated_ndwi_mask_01-of-01_rot90_flip.tif" in created
