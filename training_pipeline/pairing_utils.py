import re

_TILE_FILENAME_RE = re.compile(r"^(.+)_(\d+-of-\d+)(_.+)?\.tif$")


def resolve_tile_mask_name(img_name: str) -> str | None:
    """Return the expected concatenated NDWI mask filename for a tiled image, or None if unmatched."""
    match = _TILE_FILENAME_RE.match(img_name)
    if not match:
        return None
    base_name, tile_str, suffix = match.group(1), match.group(2), match.group(3) or ""
    return f"{base_name}_concatenated_ndwi_mask_{tile_str}{suffix}.tif"
