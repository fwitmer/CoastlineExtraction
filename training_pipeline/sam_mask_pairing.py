"""Utilities for resolving SAM image-mask tile pairs without self-pairing."""

import os
from typing import Optional


def resolve_sam_mask_path(data_dir: str, img_name: str) -> Optional[str]:
    """
    Resolve the ground-truth mask path for a SAM image tile.

    Tries the `_concatenated_ndwi_mask_clip_` and `_concatenated_ndwi_mask_`
    substitutions in order, skipping any candidate that equals `img_name`
    (which happens when `_clip_` is absent from the filename).

    Returns the existing mask path if found, otherwise None.
    """
    candidates = (
        img_name.replace("_clip_", "_concatenated_ndwi_mask_clip_"),
        img_name.replace("_clip_", "_concatenated_ndwi_mask_"),
    )
    for mask_name in candidates:
        if mask_name == img_name:
            continue
        candidate_path = os.path.join(data_dir, mask_name)
        if os.path.exists(candidate_path):
            return candidate_path
    return None
