"""
This script helps you load file paths from a config file for easy access in your project.

Steps to use:
1. Edit 'config_template.json' (or copy to 'config.json') in this folder. List your TIFF and SHP files.
2. In your script, import:
      from load_config import load_config, get_image_path, get_shapefile_path
3. Load the config:
      config = load_config()
4. Get the full path to a TIFF or SHP file by index:
      image_path = get_image_path(config, 0)        # First TIFF file
      shapefile_path = get_shapefile_path(config, 0) # First SHP file
5. Change the index to select other files.

Example:
    python load_config.py
    # Prints the first image and shapefile path from the config.
"""

import json
import os

# Try loading config.json first, fall back to config_template.json if not present
template_path = os.path.join(os.path.dirname(__file__), 'config_template.json')
config_path_default = os.path.join(os.path.dirname(__file__), 'config.json')
CONFIG_PATH = config_path_default if os.path.exists(config_path_default) else template_path

def load_config(config_path=CONFIG_PATH):
    """Load the configuration JSON file."""
    with open(config_path, 'r') as f:
        return json.load(f)

def _get_indexed_path(config, folder_key, files_key, index=0):
    """Return a configured file path by index with explicit bounds validation."""
    files = config[files_key]
    if not files:
        raise IndexError(f"'{files_key}' is empty; cannot access index {index}.")
    if not isinstance(index, int) or isinstance(index, bool) or index < 0 or index >= len(files):
        raise IndexError(
            f"Index {index} out of range for '{files_key}' (valid range: 0 to {len(files) - 1})."
        )
    return os.path.join(os.path.dirname(__file__), config[folder_key], files[index])


def get_image_path(config, index=0):
    """Get the full path to an image file by index."""
    return _get_indexed_path(config, 'image_folder', 'image_files', index)

def get_raw_data_path(config, index=0):
    """Get the full path to a raw data file by index."""
    return _get_indexed_path(config, 'raw_data_folder', 'raw_data_files', index)

def get_shapefile_path(config, index=0):
    """Get the full path to a shapefile by index."""
    return _get_indexed_path(config, 'shapefile_folder', 'shapefiles', index)

def get_ground_truth_path(config, index=0):
    """Get the full path to a ground truth file by index."""
    return _get_indexed_path(config, 'ground_truth_folder', 'ground_truth_files', index)

def get_aligned_data_path(config, index=0):
    """Get the full path to an aligned data file by index."""
    return _get_indexed_path(config, 'aligned_data_folder', 'aligned_data_files', index)

def get_aligned_data_folder(config):
    """Get the full path to the aligned data folder."""
    return os.path.join(os.path.dirname(__file__), config['aligned_data_folder'])

def get_georeference_output_folder(config):
    """Get the full path to the georeference output folder."""
    return os.path.join(os.path.dirname(__file__), config['georeference_output_folder'])

def get_tile_images_output_folder(config):
    """Get the full path to the tile images output folder."""
    return os.path.join(os.path.dirname(__file__), config['tile_images_output_folder'])

def get_create_mask_output_folder(config):
    """Get the full path to the create mask output folder."""
    return os.path.join(os.path.dirname(__file__), config.get('create_mask_output_folder', 'processed_data/results_create_mask'))


# Example:
if __name__ == "__main__":
    config = load_config()
    print("First image path:", get_image_path(config, 0))
    print("First shapefile path:", get_shapefile_path(config, 0)) 
    print("First aligned data path:", get_aligned_data_path(config, 0))
    print("Aligned data folder:", get_aligned_data_folder(config))
    print("Georeference output folder:", get_georeference_output_folder(config))
    print("Tile images output folder:", get_tile_images_output_folder(config)) 
