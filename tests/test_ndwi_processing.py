import importlib.util
import sys
import types
from pathlib import Path

import cv2
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin


REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _stub_missing_optional_modules():
    """Provide minimal stubs for optional top-level imports missing in test env."""
    if importlib.util.find_spec("arosics") is None and "arosics" not in sys.modules:
        arosics_mod = types.ModuleType("arosics")
        arosics_mod.COREG = object
        sys.modules["arosics"] = arosics_mod

    if importlib.util.find_spec("flopy") is None and "flopy" not in sys.modules:
        flopy_mod = types.ModuleType("flopy")
        flopy_export = types.ModuleType("flopy.export")
        flopy_export_utils = types.ModuleType("flopy.export.utils")
        flopy_export_utils.export_contourf = object
        flopy_export.utils = flopy_export_utils
        flopy_mod.export = flopy_export
        sys.modules["flopy"] = flopy_mod
        sys.modules["flopy.export"] = flopy_export
        sys.modules["flopy.export.utils"] = flopy_export_utils

    if importlib.util.find_spec("gdal") is None and "gdal" not in sys.modules:
        sys.modules["gdal"] = types.ModuleType("gdal")


_stub_missing_optional_modules()
import rastertools as rt  # noqa: E402


def _write_multiband_tif(path, bands, dtype="float32", nodata=None):
    height, width = bands[0].shape
    profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": len(bands),
        "dtype": dtype,
        "crs": "EPSG:32603",
        "transform": from_origin(500000.0, 7000000.0, 3.0, 3.0),
    }
    if nodata is not None:
        profile["nodata"] = nodata
    with rasterio.open(path, "w", **profile) as dst:
        for idx, band in enumerate(bands, start=1):
            dst.write(band.astype(dtype), idx)
    return str(path)


def _write_singleband_tif(path, array, dtype="float32", nodata=np.nan):
    height, width = array.shape
    profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": 1,
        "dtype": dtype,
        "crs": "EPSG:32603",
        "transform": from_origin(500000.0, 7000000.0, 3.0, 3.0),
        "nodata": nodata,
    }
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(array.astype(dtype), 1)
    return str(path)


def test_calculate_ndwi_values_and_metadata(tmp_path):
    shape = (40, 40)
    blue = np.full(shape, 100.0, dtype=np.float32)
    green = np.full(shape, 300.0, dtype=np.float32)
    red = np.full(shape, 100.0, dtype=np.float32)
    nir = np.full(shape, 100.0, dtype=np.float32)

    in_path = _write_multiband_tif(tmp_path / "scene.tif", [blue, green, red, nir])
    out_path = tmp_path / "scene_ndwi.tif"

    result = rt.calculate_ndwi(in_path, outfile=str(out_path), plot=False)
    assert result == str(out_path)

    with rasterio.open(out_path) as src:
        data = src.read(1)
        mask = src.read_masks(1)
        assert src.dtypes == ("float32",)
        assert src.count == 1
        assert np.isnan(src.nodata)
        assert src.crs.to_string() == "EPSG:32603"
        assert (src.width, src.height) == (40, 40)
        assert np.all(mask == 255)
        np.testing.assert_allclose(data, 0.5, atol=1e-5)


def test_calculate_ndwi_preserves_zero_ndwi_as_valid(tmp_path):
    shape = (40, 40)
    blue = np.full(shape, 100.0, dtype=np.float32)
    green = np.full(shape, 200.0, dtype=np.float32)
    red = np.full(shape, 100.0, dtype=np.float32)
    nir = np.full(shape, 200.0, dtype=np.float32)  # green == nir -> NDWI = 0.0

    in_path = _write_multiband_tif(tmp_path / "zero_ndwi.tif", [blue, green, red, nir])
    out_path = tmp_path / "zero_ndwi_out.tif"

    rt.calculate_ndwi(in_path, outfile=str(out_path), plot=False)

    with rasterio.open(out_path) as src:
        data = src.read(1)
        mask = src.read_masks(1)
        assert np.isnan(src.nodata)
        assert np.all(mask == 255)
        assert np.all(np.isfinite(data))
        np.testing.assert_allclose(data, 0.0, atol=1e-6)


def test_calculate_ndwi_zero_denominator_and_nonfinite_inputs(tmp_path):
    shape = (40, 40)
    blue = np.full(shape, 100.0, dtype=np.float32)
    green = np.full(shape, 300.0, dtype=np.float32)
    red = np.full(shape, 100.0, dtype=np.float32)
    nir = np.full(shape, 100.0, dtype=np.float32)

    # Zero denominator block
    green[5:10, 5:10] = 0.0
    nir[5:10, 5:10] = 0.0
    # NaN and Inf pixels
    green[20, 20] = np.nan
    nir[21, 21] = np.inf
    green[22, 22] = -np.inf

    in_path = _write_multiband_tif(tmp_path / "invalid_inputs.tif", [blue, green, red, nir])
    out_path = tmp_path / "invalid_inputs_ndwi.tif"

    rt.calculate_ndwi(in_path, outfile=str(out_path), plot=False)

    expected_invalid = np.zeros(shape, dtype=bool)
    expected_invalid[5:10, 5:10] = True
    expected_invalid[20, 20] = True
    expected_invalid[21, 21] = True
    expected_invalid[22, 22] = True

    with rasterio.open(out_path) as src:
        data = src.read(1)
        mask = src.read_masks(1) > 0
        assert np.array_equal(~mask, expected_invalid)
        assert np.all(np.isnan(data[expected_invalid]))
        assert np.all(np.isfinite(data[~expected_invalid]))
        # Mask-aware smoothing must not expand invalid footprint and keeps valid values accurate
        np.testing.assert_allclose(data[~expected_invalid], 0.5, atol=1e-5)


def test_mask_aware_smoothing_matches_gaussian_on_interior_valid_pixels(tmp_path):
    rng = np.random.default_rng(42)
    shape = (64, 64)
    green = rng.uniform(100.0, 500.0, size=shape).astype(np.float32)
    nir = rng.uniform(100.0, 500.0, size=shape).astype(np.float32)
    blue = np.zeros(shape, dtype=np.float32)
    red = np.zeros(shape, dtype=np.float32)

    raw_ndwi = (green - nir) / (green + nir)
    expected_blur = cv2.GaussianBlur(raw_ndwi, (17, 17), 0)

    # Invalidate a border strip; interior [20:44, 20:44] is >= 8 pixels away from invalid border
    green[:5, :] = np.nan
    in_path = _write_multiband_tif(tmp_path / "interior.tif", [blue, green, red, nir])
    out_path = tmp_path / "interior_ndwi.tif"

    rt.calculate_ndwi(in_path, outfile=str(out_path), plot=False)

    with rasterio.open(out_path) as src:
        data = src.read(1)
        assert np.all(np.isnan(data[:5, :]))
        assert np.all(np.isfinite(data[5:, :]))
        np.testing.assert_allclose(data[20:44, 20:44], expected_blur[20:44, 20:44], atol=1e-6)


def test_get_k_means_excludes_invalid_and_handles_degenerate_inputs():
    arr = np.full((30, 30), -0.6, dtype=np.float32)
    arr[:10, :] = 0.6
    arr[10:15, :] = 0.05
    arr[25:, 25:] = np.nan
    arr[0, 0] = np.inf

    labels = rt.get_k_means(arr, num_means=3, plot=False)
    assert labels.dtype == np.uint8
    assert labels.shape == arr.shape
    assert np.all(labels[25:, 25:] == 255)
    assert labels[0, 0] == 255
    valid_labels = labels[np.isfinite(arr)]
    assert set(np.unique(valid_labels)).issubset({0, 1, 2})
    assert len(np.unique(valid_labels)) == 3

    # All NaN -> all 255 without crashing
    all_nan = np.full((10, 10), np.nan, dtype=np.float32)
    nan_labels = rt.get_k_means(all_nan, num_means=3, plot=False)
    assert np.all(nan_labels == 255)

    # Constant valid values with some NaNs -> single cluster 0, NaNs stay 255
    const_arr = np.full((10, 10), 0.25, dtype=np.float32)
    const_arr[:2, :2] = np.nan
    const_labels = rt.get_k_means(const_arr, num_means=3, plot=False)
    assert np.all(const_labels[:2, :2] == 255)
    assert np.all(const_labels[2:, :] == 0)


def test_ndwi_classify_preserves_float32_excludes_invalid_and_restores_mask(tmp_path):
    shape = (120, 120)
    ndwi = np.full(shape, -0.5, dtype=np.float32)  # land
    # Top-left 100x100 mostly water so first window identifies water_val cleanly
    ndwi[:70, :70] = 0.6
    # Transition / uncertainty band
    ndwi[70:85, :85] = 0.05
    # Invalid pixels: bordering water (tests morphology doesn't bleed into NoData)
    invalid = np.zeros(shape, dtype=bool)
    invalid[10:20, 10:20] = True
    invalid[95:115, 95:115] = True
    ndwi[invalid] = np.nan

    in_path = _write_singleband_tif(tmp_path / "ndwi_input.tif", ndwi, dtype="float32", nodata=np.nan)
    out_path = tmp_path / "ndwi_classified.tif"

    result = rt.ndwi_classify(in_path, outfile=str(out_path), plot=False)
    assert result == str(out_path)

    with rasterio.open(out_path) as src:
        cls = src.read(1)
        mask = src.read_masks(1) > 0
        assert src.dtypes == ("uint8",)
        assert src.nodata == 255
        assert np.array_equal(~mask, invalid)
        assert np.all(cls[invalid] == 255)
        # Valid water interior should be classified as 1, valid land interior as 0
        assert np.all(cls[25:55, 25:55] == 1)
        assert np.all(cls[90:115, 10:60] == 0)


def test_ndwi_classify_otsu_ignores_invalid_extremes(tmp_path):
    shape = (100, 100)
    ndwi = np.full(shape, -0.4, dtype=np.float32)
    ndwi[:60, :60] = 0.5
    ndwi[60:75, :75] = 0.05
    # Put extreme invalid values (masked via raster nodata = -9999.0)
    ndwi[80:95, 80:95] = -9999.0

    in_path = _write_singleband_tif(tmp_path / "ndwi_masked_extremes.tif", ndwi, dtype="float32", nodata=-9999.0)
    out_path = tmp_path / "ndwi_masked_extremes_cls.tif"

    rt.ndwi_classify(in_path, outfile=str(out_path), plot=False)

    with rasterio.open(out_path) as src:
        cls = src.read(1)
        assert np.all(cls[80:95, 80:95] == 255)
        assert np.all(cls[10:40, 10:40] == 1)
        assert np.all(cls[80:95, 10:40] == 0)


def test_ndwi_classify_all_invalid_does_not_crash(tmp_path):
    ndwi = np.full((60, 60), np.nan, dtype=np.float32)
    in_path = _write_singleband_tif(tmp_path / "all_nan.tif", ndwi, dtype="float32", nodata=np.nan)
    out_path = tmp_path / "all_nan_cls.tif"

    rt.ndwi_classify(in_path, outfile=str(out_path), plot=False)

    with rasterio.open(out_path) as src:
        cls = src.read(1)
        assert src.nodata == 255
        assert np.all(cls == 255)


def test_fill_nodata_handles_nan_nodata_and_preserves_zero(tmp_path):
    ndwi = np.full((30, 30), 0.0, dtype=np.float32)
    ndwi[:10, :] = 0.4
    ndwi[12:15, 12:15] = np.nan

    in_path = _write_singleband_tif(tmp_path / "to_fill.tif", ndwi, dtype="float32", nodata=np.nan)
    out_path = rt.fill_nodata(in_path, plot=False)

    with rasterio.open(out_path) as src:
        filled = src.read(1)
        assert np.isnan(src.nodata)
        assert np.all(np.isfinite(filled))
        np.testing.assert_allclose(filled[:10, :], 0.4, atol=1e-5)
        np.testing.assert_allclose(filled[20:, :], 0.0, atol=1e-5)


def test_morph_transform_remains_compatible_with_uint8_arrays():
    arr = np.zeros((30, 30), dtype=np.uint8)
    arr[5:25, 5:25] = 1
    arr[0, 0] = 1  # isolated noise pixel removed by opening
    out = rt.morph_transform(arr, 5, 5)
    assert out.dtype == np.uint8
    assert out[0, 0] == 0
    assert out[15, 15] == 1



def test_ndwi_classify_morphology_does_not_bleed_into_nodata(tmp_path):
    shape = (120, 120)
    ndwi = np.full(shape, -0.5, dtype=np.float32)  # land
    ndwi[:70, :80] = 0.6  # water
    ndwi[70:80, :85] = 0.05  # transition

    # Thin NoData strip inside water + NoData block bordering water/land
    # Without post-morphology mask restoration, 15x15 closing would fill the 4px strip
    invalid = np.zeros(shape, dtype=bool)
    invalid[28:32, 20:60] = True
    invalid[65:75, 75:90] = True
    ndwi[invalid] = np.nan

    in_path = _write_singleband_tif(tmp_path / "morph_nodata.tif", ndwi, dtype="float32", nodata=np.nan)
    out_path = tmp_path / "morph_nodata_cls.tif"

    rt.ndwi_classify(in_path, outfile=str(out_path), plot=False)

    with rasterio.open(out_path) as src:
        cls = src.read(1)
        mask = src.read_masks(1) > 0
        assert np.all(cls[invalid] == 255)
        assert np.array_equal(~mask, invalid)
        # Valid pixels immediately adjacent to the NoData strip remain valid water (1)
        assert np.all(cls[25:28, 25:55] == 1)
        assert np.all(cls[32:35, 25:55] == 1)
        # Representative interior water and land classifications remain correct
        assert np.all(cls[5:20, 5:20] == 1)
        assert np.all(cls[90:115, 10:60] == 0)


def test_ndwi_classify_two_unique_valid_values(tmp_path):
    shape = (120, 120)
    ndwi = np.full(shape, -0.5, dtype=np.float32)
    ndwi[:75, :75] = 0.6
    invalid = np.zeros(shape, dtype=bool)
    invalid[10:20, 10:20] = True
    ndwi[invalid] = np.nan

    in_path = _write_singleband_tif(tmp_path / "two_vals.tif", ndwi, dtype="float32", nodata=np.nan)
    out_path = tmp_path / "two_vals_cls.tif"

    rt.ndwi_classify(in_path, outfile=str(out_path), plot=False)

    with rasterio.open(out_path) as src:
        cls = src.read(1)
        assert np.all(cls[invalid] == 255)
        assert np.all(cls[25:60, 25:60] == 1)
        assert np.all(cls[85:115, 10:60] == 0)


def test_ndwi_classify_one_unique_valid_value(tmp_path):
    shape = (100, 100)
    ndwi = np.full(shape, 0.5, dtype=np.float32)
    invalid = np.zeros(shape, dtype=bool)
    invalid[:15, :15] = True
    ndwi[invalid] = np.nan

    in_path = _write_singleband_tif(tmp_path / "one_val.tif", ndwi, dtype="float32", nodata=np.nan)
    out_path = tmp_path / "one_val_cls.tif"

    rt.ndwi_classify(in_path, outfile=str(out_path), plot=False)

    with rasterio.open(out_path) as src:
        cls = src.read(1)
        assert np.all(cls[invalid] == 255)
        assert np.all(cls[~invalid] == 1)


def test_fill_nodata_single_band_mask_raster(tmp_path):
    ndwi = np.full((30, 30), 0.0, dtype=np.float32)
    ndwi[:10, :] = 0.5
    ndwi[15:18, 15:18] = 0.9  # masked out by single-band mask

    mask_band = np.ones((30, 30), dtype=np.uint8)
    mask_band[15:18, 15:18] = 0

    in_path = _write_singleband_tif(tmp_path / "fill_single_in.tif", ndwi, dtype="float32", nodata=np.nan)
    mask_path = _write_singleband_tif(tmp_path / "single_mask.tif", mask_band, dtype="uint8", nodata=0)

    out_path = rt.fill_nodata(in_path, mask_file=mask_path, plot=False)

    with rasterio.open(out_path) as src:
        filled = src.read(1)
        assert np.isnan(src.nodata)
        assert np.all(np.isfinite(filled))
        np.testing.assert_allclose(filled[15:18, 15:18], 0.0, atol=1e-5)
        np.testing.assert_allclose(filled[22:, :], 0.0, atol=1e-5)


def test_fill_nodata_multiband_mask_raster(tmp_path):
    ndwi = np.full((30, 30), 0.0, dtype=np.float32)
    ndwi[:10, :] = 0.4
    ndwi[15:18, 15:18] = 0.9  # masked out in band 2 only

    b1 = np.ones((30, 30), dtype=np.uint8)
    b2 = np.ones((30, 30), dtype=np.uint8)
    b2[15:18, 15:18] = 0

    in_path = _write_singleband_tif(tmp_path / "fill_multi_in.tif", ndwi, dtype="float32", nodata=np.nan)
    mask_path = _write_multiband_tif(tmp_path / "multi_mask.tif", [b1, b2, b1, b1], dtype="uint8", nodata=0)

    out_path = rt.fill_nodata(in_path, mask_file=mask_path, plot=False)

    with rasterio.open(out_path) as src:
        filled = src.read(1)
        assert np.isnan(src.nodata)
        assert np.all(np.isfinite(filled))
        np.testing.assert_allclose(filled[15:18, 15:18], 0.0, atol=1e-5)


def test_fill_nodata_incompatible_mask_dimensions_raises(tmp_path):
    ndwi = np.full((30, 30), 0.2, dtype=np.float32)
    mask_band = np.ones((20, 20), dtype=np.uint8)

    in_path = _write_singleband_tif(tmp_path / "fill_dim_in.tif", ndwi, dtype="float32", nodata=np.nan)
    mask_path = _write_singleband_tif(tmp_path / "bad_mask.tif", mask_band, dtype="uint8", nodata=0)

    with pytest.raises(ValueError, match="Mask dimensions"):
        rt.fill_nodata(in_path, mask_file=mask_path, plot=False)



def test_ndwi_classify_one_unique_valid_land_value(tmp_path):
    shape = (100, 100)
    ndwi = np.full(shape, -0.5, dtype=np.float32)
    invalid = np.zeros(shape, dtype=bool)
    invalid[:15, :15] = True
    ndwi[invalid] = np.nan

    in_path = _write_singleband_tif(tmp_path / "one_land_val.tif", ndwi, dtype="float32", nodata=np.nan)
    out_path = tmp_path / "one_land_val_cls.tif"

    rt.ndwi_classify(in_path, outfile=str(out_path), plot=False)

    with rasterio.open(out_path) as src:
        cls = src.read(1)
        assert np.all(cls[invalid] == 255)
        assert np.all(cls[~invalid] == 0)


def test_fill_nodata_incompatible_mask_crs_and_transform_raises(tmp_path):
    ndwi = np.full((30, 30), 0.2, dtype=np.float32)
    mask_band = np.ones((30, 30), dtype=np.uint8)
    in_path = _write_singleband_tif(tmp_path / "fill_align_in.tif", ndwi, dtype="float32", nodata=np.nan)

    # Mismatched CRS
    bad_crs_path = tmp_path / "bad_crs_mask.tif"
    with rasterio.open(
        bad_crs_path,
        "w",
        driver="GTiff",
        height=30,
        width=30,
        count=1,
        dtype="uint8",
        crs="EPSG:32604",
        transform=from_origin(500000.0, 7000000.0, 3.0, 3.0),
        nodata=0,
    ) as dst:
        dst.write(mask_band, 1)

    with pytest.raises(ValueError, match="Mask CRS"):
        rt.fill_nodata(in_path, mask_file=str(bad_crs_path), plot=False)

    # Mismatched transform
    bad_transform_path = tmp_path / "bad_transform_mask.tif"
    with rasterio.open(
        bad_transform_path,
        "w",
        driver="GTiff",
        height=30,
        width=30,
        count=1,
        dtype="uint8",
        crs="EPSG:32603",
        transform=from_origin(500100.0, 7000000.0, 3.0, 3.0),
        nodata=0,
    ) as dst:
        dst.write(mask_band, 1)

    with pytest.raises(ValueError, match="Mask transform"):
        rt.fill_nodata(in_path, mask_file=str(bad_transform_path), plot=False)



def test_ndwi_classify_skips_otsu_when_uncertainty_equals_water_val(tmp_path, monkeypatch):
    # 200x200 image where water (0.6) is largest in top-left 100x100 (75x75 = 5625 > 4375),
    # yet globally smallest (5625/39775 ~ 14.1%) compared to transition (0.05, 9000) and land (-0.5, 25150).
    # Thus area_of_uncertainty == water_val.
    shape = (200, 200)
    ndwi = np.full(shape, -0.5, dtype=np.float32)
    ndwi[75:120, :200] = 0.05  # 9000 pixels
    ndwi[:75, :75] = 0.6       # 5625 pixels (global smallest, but top-left largest)
    invalid = np.zeros(shape, dtype=bool)
    invalid[185:200, 185:200] = True
    ndwi[invalid] = np.nan

    in_path = _write_singleband_tif(tmp_path / "same_cluster.tif", ndwi, dtype="float32", nodata=np.nan)
    out_path = tmp_path / "same_cluster_cls.tif"

    otsu_calls = []
    orig_threshold = cv2.threshold

    def spy_threshold(*args, **kwargs):
        otsu_calls.append(args)
        return orig_threshold(*args, **kwargs)

    monkeypatch.setattr(rt.cv2, "threshold", spy_threshold)

    rt.ndwi_classify(in_path, outfile=str(out_path), plot=False)

    assert len(otsu_calls) == 0
    with rasterio.open(out_path) as src:
        cls = src.read(1)
        assert np.all(cls[invalid] == 255)
        assert np.all(cls[:50, :50] == 1)
        assert np.all(cls[140:180, 20:160] == 0)
