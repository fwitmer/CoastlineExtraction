import os
import sys
import types
from unittest.mock import MagicMock

import pytest

repo_root = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, repo_root)
sys.path.insert(0, os.path.join(repo_root, "data_preprocessing"))

if "rasterio" not in sys.modules:
    sys.modules["rasterio"] = types.ModuleType("rasterio")

import load_config

for _fn in ("get_ground_truth_path", "get_aligned_data_folder", "get_georeference_output_folder"):
    if not hasattr(load_config, _fn):
        setattr(load_config, _fn, lambda *args, **kwargs: "")

import georeference as georef_mod


def _make_inputs(tmp_path):
    base = tmp_path / "base.tif"
    target = tmp_path / "target.tif"
    out_dir = tmp_path / "out"
    base.write_bytes(b"base")
    target.write_bytes(b"target")
    return str(base), str(target), str(out_dir)


def test_georeference_raises_import_error_when_arosics_missing(tmp_path, monkeypatch):
    base, target, out_dir = _make_inputs(tmp_path)
    monkeypatch.setattr(georef_mod, "COREG", None)
    monkeypatch.setattr(georef_mod, "_AROSICS_IMPORT_ERROR", ImportError("No module named 'arosics'"))

    with pytest.raises(ImportError, match="arosics is required"):
        georef_mod.georeference(base, target, output_dir=out_dir)

    assert not (tmp_path / "out" / "target_GeoRegistered.tif").exists()


def test_georeference_applies_shift_correction_with_coreg_api(tmp_path, monkeypatch):
    base, target, out_dir = _make_inputs(tmp_path)
    mock_instance = MagicMock()
    mock_instance.x_shift_px = 0.75
    mock_instance.y_shift_px = -0.25

    mock_coreg_cls = MagicMock(return_value=mock_instance)
    monkeypatch.setattr(georef_mod, "COREG", mock_coreg_cls)

    result = georef_mod.georeference(base, target, output_dir=out_dir)

    assert result == os.path.join(out_dir, "target_GeoRegistered.tif")
    assert "grid_res" not in mock_coreg_cls.call_args.kwargs
    mock_instance.calculate_spatial_shifts.assert_called_once()
    mock_instance.correct_shifts.assert_called_once()


def test_georeference_copies_when_shifts_below_threshold(tmp_path, monkeypatch):
    base, target, out_dir = _make_inputs(tmp_path)
    mock_instance = MagicMock()
    mock_instance.x_shift_px = 0.05
    mock_instance.y_shift_px = -0.02

    mock_coreg_cls = MagicMock(return_value=mock_instance)
    monkeypatch.setattr(georef_mod, "COREG", mock_coreg_cls)

    result = georef_mod.georeference(base, target, output_dir=out_dir)

    assert os.path.isfile(result)
    mock_instance.calculate_spatial_shifts.assert_called_once()
    mock_instance.correct_shifts.assert_not_called()


def test_georeference_reads_coreg_info_when_shift_attrs_missing(tmp_path, monkeypatch):
    base, target, out_dir = _make_inputs(tmp_path)
    mock_instance = MagicMock()
    mock_instance.x_shift_px = None
    mock_instance.y_shift_px = None
    mock_instance.coreg_info = {"corrected_shifts_px": {"x": 0.4, "y": 0.0}}

    mock_coreg_cls = MagicMock(return_value=mock_instance)
    monkeypatch.setattr(georef_mod, "COREG", mock_coreg_cls)

    georef_mod.georeference(base, target, output_dir=out_dir)

    mock_instance.correct_shifts.assert_called_once()


def test_georeference_does_not_silently_copy_on_error_when_force_false(tmp_path, monkeypatch):
    base, target, out_dir = _make_inputs(tmp_path)
    mock_instance = MagicMock()
    mock_instance.calculate_spatial_shifts.side_effect = RuntimeError("coreg failed")

    mock_coreg_cls = MagicMock(return_value=mock_instance)
    monkeypatch.setattr(georef_mod, "COREG", mock_coreg_cls)

    with pytest.raises(RuntimeError, match="coreg failed"):
        georef_mod.georeference(base, target, force=False, output_dir=out_dir)

    assert not (tmp_path / "out" / "target_GeoRegistered.tif").exists()


def test_georeference_retries_with_aggressive_params_when_force_true(tmp_path, monkeypatch):
    base, target, out_dir = _make_inputs(tmp_path)
    first_instance = MagicMock()
    first_instance.calculate_spatial_shifts.side_effect = RuntimeError("initial fail")
    retry_instance = MagicMock()

    mock_coreg_cls = MagicMock(side_effect=[first_instance, retry_instance])
    monkeypatch.setattr(georef_mod, "COREG", mock_coreg_cls)

    result = georef_mod.georeference(base, target, force=True, output_dir=out_dir)

    assert result == os.path.join(out_dir, "target_GeoRegistered.tif")
    assert mock_coreg_cls.call_count == 2
    retry_kwargs = mock_coreg_cls.call_args_list[1].kwargs
    assert "grid_res" not in retry_kwargs
    assert retry_kwargs["max_shift"] == 5
    retry_instance.calculate_spatial_shifts.assert_called_once()
    retry_instance.correct_shifts.assert_called_once()
