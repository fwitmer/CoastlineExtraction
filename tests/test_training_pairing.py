import os
import sys

repo_root = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, repo_root)
sys.path.insert(0, os.path.join(repo_root, "training_pipeline"))

import load_config

for _attr, _default in [
    ("get_augment_tiles_output_folder", lambda *a, **kw: ""),
    ("get_training_config", lambda *a, **kw: {}),
    ("get_model_save_path", lambda *a, **kw: ""),
]:
    if not hasattr(load_config, _attr):
        setattr(load_config, _attr, _default)

from deepwatermap_model import SegmentationDataset4Chan
from pairing_utils import resolve_tile_mask_name
from train_unet import SegmentationDataset

SUFFIXES = ["", "_rot90", "_rot180", "_rot270", "_flip", "_rot90_flip", "_rot180_flip", "_rot270_flip"]


def test_resolve_tile_mask_name_all_augmentations():
    base = "1474782_0369619_2018-06-02_0f51_BGRN_SR_clip_aligned_GeoRegistered"
    for suffix in SUFFIXES:
        img_name = f"{base}_01-of-110{suffix}.tif"
        expected = f"{base}_concatenated_ndwi_mask_01-of-110{suffix}.tif"
        assert resolve_tile_mask_name(img_name) == expected


def test_datasets_pair_all_eight_augmented_variants(tmp_path):
    base = "scene_GeoRegistered"
    for suffix in SUFFIXES:
        (tmp_path / f"{base}_01-of-10{suffix}.tif").touch()
        (tmp_path / f"{base}_concatenated_ndwi_mask_01-of-10{suffix}.tif").touch()

    unet_ds = SegmentationDataset(str(tmp_path))
    dwm_ds = SegmentationDataset4Chan(str(tmp_path))

    assert len(unet_ds) == 8
    assert len(dwm_ds) == 8
