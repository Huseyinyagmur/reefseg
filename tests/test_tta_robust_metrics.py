"""20. aşama: TTA (multi-scale + hflip) değerlendirmesi ve robust mIoU için CPU testleri.

Gerçek veri seti ve GPU gerekmez; yalnızca sentetik veri kullanılır.

Çalıştırma (proje kökünden):
    PowerShell: $env:CUDA_VISIBLE_DEVICES=''; .venv\\Scripts\\python.exe tests\\test_tta_robust_metrics.py
"""

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS_DIR.parent / "src"))
sys.path.insert(0, str(TESTS_DIR))

from reefseg import config  # noqa: E402
from reefseg.evaluation import evaluate_method  # noqa: E402
from reefseg.inference import InferenceMethod  # noqa: E402
from reefseg.metrics import metrics_from_confusion, robust_class_mask, robust_metrics  # noqa: E402
from reefseg.tta import TTA_VARIANTS, component_weights, evaluate_tta_variants  # noqa: E402
from test_half_resolution import FakeSplit, PixelwiseModel, _expect, synthetic_mapping  # noqa: E402

WIDTH, HEIGHT = 2048, 1024


def _sample(seed):
    """Tam çözünürlüklü sentetik örnek: yatay şeritler + rastgele bloklar (sağ-sol asimetrik)."""
    rng = np.random.default_rng(seed)
    blocks = rng.integers(0, 96, size=(HEIGHT // 64, WIDTH // 64))
    ids = np.kron(blocks, np.ones((64, 64), dtype=np.int64)).astype(np.uint8)
    colors = rng.integers(0, 256, size=(96, 3)).astype(np.uint8)
    image = colors[ids]
    image[:, : WIDTH // 3] //= 2                       # sol bölge daha koyu: flip asimetrisi
    return {"image": Image.fromarray(image), "label": Image.fromarray(ids)}


def _split(n=2):
    return FakeSplit([_sample(s) for s in range(n)], split="validation")


class XDependentModel(nn.Module):
    """Çıktısı x koordinatına bağlı: flip TTA tahmini geri çevirmezse sonuç değişir."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(1)
        self.conv = nn.Conv2d(3, config.NUM_CLASSES, 1)

    def forward(self, x):
        ramp = torch.linspace(-3, 3, x.shape[-1], device=x.device).view(1, 1, 1, -1)
        out = self.conv(x)
        out[:, 1:2] = out[:, 1:2] + ramp
        return out


# ---------------------------------------------------------------------------
# Bileşen ağırlıkları
# ---------------------------------------------------------------------------

def test_variant_definitions_match_experiment_plan():
    assert TTA_VARIANTS["ss050"] == ((0.5,), False)
    assert TTA_VARIANTS["ss050_flip"] == ((0.5,), True)
    assert TTA_VARIANTS["ms"] == ((0.375, 0.5, 0.75), False)
    assert TTA_VARIANTS["ms_flip"] == ((0.375, 0.5, 0.75), True)


def test_component_weights_are_equal_per_view_and_sum_to_one():
    weights = component_weights(TTA_VARIANTS)
    totals = {}
    for component, per_variant in weights.items():
        for variant, w in per_variant.items():
            totals[variant] = totals.get(variant, 0.0) + w
    for variant, total in totals.items():
        assert abs(total - 1.0) < 1e-12, (variant, total)
    assert weights[(0.75, True)] == {"ms_flip": 1 / 6}
    assert weights[(0.5, False)] == {"ss050": 1.0, "ss050_flip": 0.5, "ms": 1 / 3, "ms_flip": 1 / 6}
    _expect(ValueError, lambda: component_weights({"bad": ((0.5, 0.5), False)}))


# ---------------------------------------------------------------------------
# Mevcut protokolle eşleşme ve flip geri çevirme
# ---------------------------------------------------------------------------

def test_single_scale_variant_equals_existing_sliding_window_evaluation():
    split, mapping, model = _split(2), synthetic_mapping(), XDependentModel()
    reference = evaluate_method(model, split, mapping, InferenceMethod(
        name="ref", mode="sliding", window=512, stride=256, weighting="gaussian", input_scale=0.5),
        "cpu", amp_dtype=None, progress_every=0)
    result = evaluate_tta_variants(model, split, mapping, {"ss050": ((0.5,), False)}, "cpu", amp_dtype=None)
    assert np.array_equal(result["ss050"], reference.per_image_confusion)


def test_flip_tta_flips_prediction_back_before_averaging():
    # Piksel bazlı (bağlamsız) model flip'e eşdeğişkendir: geri çevrilen flip tahmini orijinalle aynıdır,
    # bu yüzden flip TTA sonucu flip'siz sonuçla birebir aynı olmalı.
    split, mapping = _split(2), synthetic_mapping()
    result = evaluate_tta_variants(PixelwiseModel(), split, mapping,
                                   {"a": ((0.5,), False), "b": ((0.5,), True)}, "cpu", amp_dtype=None)
    assert np.array_equal(result["a"], result["b"])


def test_flip_tta_changes_result_for_position_dependent_model():
    split, mapping = _split(2), synthetic_mapping()
    result = evaluate_tta_variants(XDependentModel(), split, mapping,
                                   {"a": ((0.5,), False), "b": ((0.5,), True)}, "cpu", amp_dtype=None)
    assert not np.array_equal(result["a"], result["b"])
    assert result["a"].sum() == result["b"].sum()        # aynı geçerli piksel sayısı


def test_multiscale_confusions_cover_all_valid_pixels_at_original_resolution():
    split, mapping = _split(1), synthetic_mapping()
    result = evaluate_tta_variants(XDependentModel(), split, mapping, TTA_VARIANTS, "cpu", amp_dtype=None)
    raw = np.asarray(split[0]["label"])
    valid = int((mapping.lut[raw] > 0).sum())             # void (0) sayılmaz
    for name, conf in result.items():
        assert conf.shape == (1, 39, 39) and conf.dtype == np.int64
        assert int(conf.sum()) == valid, name


def test_tta_rejects_test_split():
    split = FakeSplit([_sample(0)], split="test")
    _expect(PermissionError, lambda: evaluate_tta_variants(PixelwiseModel(), split, synthetic_mapping(),
                                                           TTA_VARIANTS, "cpu", amp_dtype=None))


# ---------------------------------------------------------------------------
# Robust mIoU
# ---------------------------------------------------------------------------

def _confusions():
    """3 sınıflı örnek (39x39 içinde): sınıf 1 dört görüntüde, sınıf 2 tek görüntüde, sınıf 3 hiç yok."""
    conf = np.zeros((5, 39, 39), dtype=np.int64)
    for i in range(4):
        conf[i, 0, 0] = 10          # sınıf 1 doğru
        conf[i, 0, 2] = 5           # sınıf 1 -> sınıf 3 (FP sınıf 3)
    conf[4, 1, 1] = 3               # sınıf 2 doğru
    conf[4, 1, 0] = 1               # sınıf 2 -> sınıf 1
    return conf


def test_robust_mask_keeps_classes_present_in_at_least_min_images():
    keep, images = robust_class_mask(_confusions(), max_excluded_images=3)
    assert images[0] == 4 and images[1] == 1 and images[2] == 0
    assert keep[0] and not keep[1] and not keep[2]


def test_robust_miou_uses_dataset_level_confusion_and_lists_excluded():
    conf = _confusions()
    total = conf.sum(axis=0)
    base = metrics_from_confusion(total)
    out = robust_metrics(conf, max_excluded_images=3)
    iou1 = 40 / (40 + 20 + 1)                       # TP / (GT + Pred - TP) = 40 / (60 + 41 - 40)
    assert abs(out["robust_mIoU"] - iou1) < 1e-12
    assert out["excluded_class_ids"] == [2]         # sınıf 3 zaten GT'de yok: mIoU'ya hiç girmez
    assert out["robust_classes_in_metric"] == 1
    assert abs(base["mIoU"] - np.mean([iou1, 3 / 4])) < 1e-12   # normal tanım değişmedi


def test_robust_miou_equals_miou_when_nothing_is_excluded():
    conf = _confusions()[:4]
    out = robust_metrics(conf, max_excluded_images=0)
    assert abs(out["robust_mIoU"] - metrics_from_confusion(conf.sum(0))["mIoU"]) < 1e-12
    assert out["excluded_class_ids"] == []


if __name__ == "__main__":
    tests = [obj for name, obj in sorted(globals().items()) if name.startswith("test_") and callable(obj)]
    for test in tests:
        test()
        print("PASS", test.__name__)
    print(f"{len(tests)} test geçti.")
