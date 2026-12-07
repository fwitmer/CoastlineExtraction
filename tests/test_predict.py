import os
import sys
import types
from unittest.mock import MagicMock

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import torch.nn as nn

repo_root = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, repo_root)
sys.path.insert(0, os.path.join(repo_root, "training_pipeline"))

if "rasterio" not in sys.modules:
    sys.modules["rasterio"] = types.ModuleType("rasterio")

import load_config

for _fn in ("get_augment_tiles_output_folder", "get_training_config", "get_model_save_path"):
    if not hasattr(load_config, _fn):
        setattr(load_config, _fn, lambda *args, **kwargs: "")

import predict as predict_mod


class _TinySegNet(nn.Module):
    def __init__(self, n_channels=3, n_classes=1):
        super().__init__()
        self.down1 = nn.Sequential(nn.Conv2d(n_channels, n_classes, kernel_size=1))

    def forward(self, x):
        return self.down1(x)


def test_visualize_prediction_headless_does_not_show_and_closes_fig(tmp_path, monkeypatch):
    img_path = tmp_path / "sample.png"
    save_path = tmp_path / "vis.png"
    Image.new("RGB", (32, 24), color=(10, 20, 30)).save(img_path)
    mask = np.zeros((24, 32), dtype=np.uint8)
    mask[5:10, 5:15] = 1

    show_mock = MagicMock()
    close_calls = []
    orig_close = plt.close

    def _spy_close(fig=None):
        close_calls.append(fig)
        return orig_close(fig)

    monkeypatch.setattr(plt, "show", show_mock)
    monkeypatch.setattr(plt, "close", _spy_close)

    predict_mod.visualize_prediction(str(img_path), mask, save_path=str(save_path), show=False)

    assert save_path.is_file()
    show_mock.assert_not_called()
    assert len(close_calls) == 1


def test_visualize_prediction_show_true_calls_show_and_closes_fig(tmp_path, monkeypatch):
    img_path = tmp_path / "sample.png"
    Image.new("RGB", (16, 16), color=(0, 0, 0)).save(img_path)
    mask = np.zeros((16, 16), dtype=np.uint8)

    show_mock = MagicMock()
    close_mock = MagicMock()
    monkeypatch.setattr(plt, "show", show_mock)
    monkeypatch.setattr(plt, "close", close_mock)

    predict_mod.visualize_prediction(str(img_path), mask, save_path=None, show=True)

    show_mock.assert_called_once()
    close_mock.assert_called_once()


def test_predict_image_rgb_and_four_band(tmp_path):
    rgb_path = tmp_path / "rgb.png"
    rgba_path = tmp_path / "bgrn.png"
    Image.new("RGB", (40, 30), color=(255, 255, 255)).save(rgb_path)
    Image.new("RGBA", (48, 36), color=(255, 255, 255, 255)).save(rgba_path)

    model_3 = _TinySegNet(n_channels=3, n_classes=1)
    mask_3 = predict_mod.predict_image(model_3, str(rgb_path), device="cpu", threshold=0.5)
    assert mask_3.shape == (30, 40)
    assert mask_3.dtype == np.uint8
    assert set(np.unique(mask_3)).issubset({0, 1})

    model_4 = _TinySegNet(n_channels=4, n_classes=1)
    mask_4 = predict_mod.predict_image(model_4, str(rgba_path), device="cpu", threshold=0.5)
    assert mask_4.shape == (36, 48)
    assert mask_4.dtype == np.uint8
    assert set(np.unique(mask_4)).issubset({0, 1})


def test_load_trained_model_uses_weights_only_and_infers_n_channels(tmp_path, monkeypatch):
    ckpt_path = tmp_path / "model_4band.pth"
    tiny = _TinySegNet(n_channels=4, n_classes=1)
    torch.save({"model_state_dict": tiny.state_dict(), "n_channels": 4}, ckpt_path)

    captured = {}
    orig_torch_load = torch.load

    def _spy_torch_load(path, *args, **kwargs):
        captured["weights_only"] = kwargs.get("weights_only")
        return orig_torch_load(path, *args, **kwargs)

    monkeypatch.setattr(torch, "load", _spy_torch_load)
    monkeypatch.setattr(predict_mod, "UNet", _TinySegNet)

    loaded = predict_mod.load_trained_model(str(ckpt_path), device="cpu")

    assert captured["weights_only"] is True
    assert predict_mod._infer_model_in_channels(loaded) == 4
    assert not loaded.training
