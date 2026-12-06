"""reefseg paketinin temel testleri (yalnızca CPU, sentetik veri; veri seti ve GPU gerekmez).

Çalıştırma (proje kökünden):
    .venv\\Scripts\\python.exe tests\\test_reefseg_core.py
veya pytest kuruluysa:
    .venv\\Scripts\\python.exe -m pytest tests -q
"""

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from reefseg import config  # noqa: E402
from reefseg.inference import (  # noqa: E402
    InferenceMethod,
    predict_probabilities,
    predict_sliding_window,
    window_starts,
)
from reefseg.metrics import (  # noqa: E402
    bootstrap_miou,
    confusion_from_prediction,
    metrics_from_confusion,
    paired_bootstrap_difference,
)
from reefseg.model import GroupNormUNet  # noqa: E402


class PixelwiseModel(nn.Module):
    """Bağlam kullanmayan 1x1 konvolüsyon: çıktı yalnızca pikselin kendisine bağlı.

    Böyle bir modelde tile, sliding window ve tam görüntü çıkarımı aynı sonucu vermelidir.
    """

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.conv = nn.Conv2d(3, config.NUM_CLASSES, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


class OomOnLargeInput(PixelwiseModel):
    """512'den büyük girdide CUDA bellek hatası taklit eder."""

    def forward(self, x):
        if x.shape[-1] > 512 or x.shape[-2] > 512:
            raise RuntimeError("CUDA out of memory. (test)")
        return super().forward(x)


def _image(height=512, width=1024):
    torch.manual_seed(1)
    return torch.randn(3, height, width)


def test_window_starts_cover_every_pixel():
    for length in [512, 700, 1024, 2048]:
        starts = window_starts(length, 512, 256)
        covered = np.zeros(length, dtype=bool)
        for s in starts:
            covered[s:s + 512] = True
        assert covered.all() and starts[-1] == max(length - 512, 0)


def test_methods_agree_for_pixelwise_model():
    model = PixelwiseModel().eval()
    image = _image()
    tiles, _ = predict_probabilities(model, image, InferenceMethod("t", "tiles"), amp_dtype=None)
    sliding, _ = predict_probabilities(model, image, InferenceMethod("s", "sliding"), amp_dtype=None)
    full, used_fallback = predict_probabilities(model, image, InferenceMethod("f", "full"), amp_dtype=None)
    assert tiles.shape == (config.NUM_SEMANTIC_CLASSES, 512, 1024)
    assert not used_fallback
    assert torch.allclose(tiles, sliding, atol=1e-5)
    assert torch.allclose(tiles, full, atol=1e-5)
    assert torch.allclose(tiles.sum(0), torch.ones(512, 1024), atol=1e-4)


def test_hflip_tta_is_neutral_for_pixelwise_model():
    model = PixelwiseModel().eval()
    image = _image(512, 1024)
    plain, _ = predict_probabilities(model, image, InferenceMethod("t", "tiles"), amp_dtype=None)
    tta, _ = predict_probabilities(model, image, InferenceMethod("t_flip", "tiles", hflip=True), amp_dtype=None)
    assert torch.allclose(plain, tta, atol=1e-5)


def test_full_image_falls_back_to_sliding_window_on_oom():
    model = OomOnLargeInput().eval()
    image = _image(1024, 1024)
    method = InferenceMethod("f", "full")
    probs, used_fallback = predict_probabilities(model, image, method, amp_dtype=None)
    assert used_fallback
    with torch.inference_mode():
        expected = predict_sliding_window(PixelwiseModel().eval(), image, amp_dtype=None)
    assert torch.allclose(probs, expected, atol=1e-5)


def test_confusion_ignores_void_pixels():
    target = torch.tensor([[0, 1, 2], [2, 0, 39]])
    prediction = torch.tensor([[5, 1, 1], [2, 7, 39]])
    conf = confusion_from_prediction(prediction, target).numpy()
    assert conf.sum() == 4                      # iki void piksel sayılmadı
    assert conf[0, 0] == 1 and conf[1, 0] == 1 and conf[1, 1] == 1 and conf[38, 38] == 1


def test_metrics_known_values():
    conf = np.zeros((39, 39), dtype=np.int64)
    conf[0, 0] = 3   # sınıf 1: TP=3
    conf[0, 1] = 1   # sınıf 1 -> sınıf 2 hatası
    conf[1, 1] = 2   # sınıf 2: TP=2
    m = metrics_from_confusion(conf)
    # sınıf 1 IoU = 3/(4+3-3)=0.75 ; sınıf 2 IoU = 2/(2+3-2)=2/3
    assert m["classes_in_metric"] == 2
    assert abs(m["mIoU"] - (0.75 + 2 / 3) / 2) < 1e-12
    assert abs(m["pixel_accuracy"] - 5 / 6) < 1e-12


def _random_per_image_confusions(seed, n=20):
    rng = np.random.default_rng(seed)
    conf = rng.integers(0, 50, size=(n, 39, 39))
    conf[:, np.arange(39), np.arange(39)] += 500
    return conf


def test_bootstrap_point_equals_global_metric_and_interval_contains_it():
    conf = _random_per_image_confusions(0)
    boot = bootstrap_miou(conf, n_boot=300)
    assert abs(boot["point"] - metrics_from_confusion(conf.sum(0))["mIoU"]) < 1e-12
    assert boot["low"] <= boot["point"] <= boot["high"]


def test_paired_bootstrap_of_identical_results_is_zero():
    conf = _random_per_image_confusions(1)
    diff = paired_bootstrap_difference(conf, conf.copy(), n_boot=200)
    assert diff["low"] == 0.0 and diff["high"] == 0.0 and diff["point_difference"] == 0.0


def test_groupnorm_unet_keys_and_output_shape():
    model = GroupNormUNet().eval()
    keys = set(model.state_dict())
    assert "encoder.enc1.double_conv.0.weight" in keys
    assert "bottleneck.conv.double_conv.4.weight" in keys
    assert "decoder.up4.weight" in keys
    assert "output_layer.conv.weight" in keys
    assert sum(p.numel() for p in model.parameters()) == 7_764_328
    with torch.inference_mode():
        out = model(torch.randn(1, 3, 64, 128))
    assert tuple(out.shape) == (1, config.NUM_CLASSES, 64, 128)


if __name__ == "__main__":
    tests = [obj for name, obj in sorted(globals().items()) if name.startswith("test_") and callable(obj)]
    for test in tests:
        test()
        print("PASS", test.__name__)
    print(f"{len(tests)} test geçti.")
