"""Validation değerlendirme döngüsü, regresyon kontrolü ve sonuçların kaydı.

Her çıkarım yöntemi aynı şekilde değerlendirilir:
- aynı validation görüntüleri, aynı sırayla (index 0..N-1),
- tam çözünürlüklü (orijinal) etiket maskesi,
- aynı confusion matrix ve metrik fonksiyonları (metrics.py).
Görüntü başına confusion matrix'ler saklanır; bootstrap ve eşleştirilmiş
karşılaştırmalar bunlardan hesaplanır.
"""

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from . import config
from .data import load_sample_tensors
from .inference import InferenceMethod, predict_labels
from .metrics import confusion_from_prediction, metrics_from_confusion


@dataclass
class EvaluationResult:
    """Bir yöntemin validation sonucu."""

    method: InferenceMethod
    per_image_confusion: np.ndarray   # (N, 39, 39) int64
    image_indices: list
    total_seconds: float
    inference_seconds: float
    peak_memory_mb: float
    fallback_count: int
    amp_dtype: str
    checkpoint_sha256: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def name(self):
        return self.method.name

    @property
    def confusion(self):
        return self.per_image_confusion.sum(axis=0)

    @property
    def metrics(self):
        return metrics_from_confusion(self.confusion)

    @property
    def num_images(self):
        return len(self.image_indices)


def _dtype_name(amp_dtype):
    return "none" if amp_dtype is None else str(amp_dtype).replace("torch.", "")


@torch.inference_mode()
def evaluate_method(model, hf_split, mapping, method, device, amp_dtype=torch.float16,
                    limit=None, progress_every=25, checkpoint_sha256=""):
    """Bir çıkarım yöntemini validation görüntüleri üzerinde değerlendirir.

    limit: hızlı duman testi için ilk `limit` görüntü (None = tüm split).
    """
    model.eval()
    device = torch.device(device)
    num_images = len(hf_split) if limit is None else min(int(limit), len(hf_split))
    num_classes = config.NUM_SEMANTIC_CLASSES
    per_image = np.zeros((num_images, num_classes, num_classes), dtype=np.int64)
    fallback_count = 0
    inference_seconds = 0.0

    use_cuda = device.type == "cuda"
    if use_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    start = time.perf_counter()

    for index in range(num_images):
        # Görüntü method.input_scale ile ölçeklenir; maske HER ZAMAN orijinal çözünürlüktedir.
        image, mask = load_sample_tensors(hf_split, index, mapping, image_scale=method.input_scale)
        image = image.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)

        if use_cuda:
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        # Tahmin olasılıkları argmax'tan önce orijinal maske boyutuna taşınır.
        labels, used_fallback = predict_labels(model, image, method, amp_dtype, output_size=tuple(mask.shape))
        if use_cuda:
            torch.cuda.synchronize(device)
        inference_seconds += time.perf_counter() - t0

        per_image[index] = confusion_from_prediction(labels, mask, num_classes).cpu().numpy()
        fallback_count += int(used_fallback)
        del image, mask, labels

        if progress_every and ((index + 1) % progress_every == 0 or index + 1 == num_images):
            print(f"  [{method.name}] {index + 1}/{num_images} görüntü")

    total_seconds = time.perf_counter() - start
    peak_mb = torch.cuda.max_memory_allocated(device) / 1024 ** 2 if use_cuda else 0.0

    return EvaluationResult(
        method=method,
        per_image_confusion=per_image,
        image_indices=list(range(num_images)),
        total_seconds=total_seconds,
        inference_seconds=inference_seconds,
        peak_memory_mb=peak_mb,
        fallback_count=fallback_count,
        amp_dtype=_dtype_name(amp_dtype),
        checkpoint_sha256=checkpoint_sha256,
    )


# ---------------------------------------------------------------------------
# Kaydetme / yükleme
# ---------------------------------------------------------------------------

def site_metrics(per_image_confusion, image_indices, val_sites, train_sites):
    """Site bazlı mIoU ve görülen/görülmeyen site grupları (19. deney).

    per_image_confusion[i], dataset indeksi image_indices[i] olan görüntüye aittir; val_sites
    dataset indeks sırasıyla verilir. "Görülen" site: train split'inde de bulunan site.
    mIoU, grubun toplam confusion matrisinden hesaplanır (görüntü ortalaması değil).
    """
    confusion = np.asarray(per_image_confusion)
    sites = np.asarray(val_sites)[np.asarray(image_indices)]
    if len(sites) != len(confusion):
        raise ValueError(f"Site sayısı ({len(sites)}) confusion sayısıyla ({len(confusion)}) uyuşmuyor.")
    seen = np.isin(sites, sorted(set(train_sites)))
    out = {}
    for site in sorted(set(sites.tolist()), key=lambda s: int(s[4:]) if s[4:].isdigit() else s):
        out[f"mIoU_{site}"] = metrics_from_confusion(confusion[sites == site].sum(axis=0))["mIoU"]
    for name, mask in (("seen_sites", seen), ("unseen_sites", ~seen)):
        out[f"mIoU_{name}"] = metrics_from_confusion(confusion[mask].sum(axis=0))["mIoU"] if mask.any() else np.nan
        out[f"images_{name}"] = int(mask.sum())
    return out


def result_paths(output_dir, method_name):
    output_dir = Path(output_dir)
    return output_dir / f"{method_name}_confusions.npz", output_dir / f"{method_name}_meta.json"


def save_evaluation(result, output_dir):
    """Görüntü başına confusion matrix'leri (.npz) ve özet bilgileri (.json) kaydeder."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    npz_path, meta_path = result_paths(output_dir, result.name)

    np.savez_compressed(npz_path, per_image_confusion=result.per_image_confusion,
                        image_indices=np.asarray(result.image_indices, dtype=np.int64))
    metrics = result.metrics
    meta = {
        "method": result.method.to_dict(),
        "num_images": result.num_images,
        "total_seconds": result.total_seconds,
        "inference_seconds": result.inference_seconds,
        "peak_memory_mb": result.peak_memory_mb,
        "fallback_count": result.fallback_count,
        "amp_dtype": result.amp_dtype,
        "checkpoint_sha256": result.checkpoint_sha256,
        "mIoU": metrics["mIoU"],
        "mean_dice": metrics["mean_dice"],
        "pixel_accuracy": metrics["pixel_accuracy"],
        "classes_in_metric": metrics["classes_in_metric"],
        "valid_pixels": metrics["valid_pixels"],
        "test_used": False,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    return npz_path, meta_path


def load_evaluation(output_dir, method_name):
    """Kaydedilmiş bir sonucu yükler; dosya yoksa None döndürür."""
    npz_path, meta_path = result_paths(output_dir, method_name)
    if not (npz_path.is_file() and meta_path.is_file()):
        return None
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    # Dosya tutamacı kapatılır; Windows'ta açık .npz dosyasının üzerine yazılamaz.
    with np.load(npz_path) as arrays:
        per_image_confusion = arrays["per_image_confusion"].copy()
        image_indices = arrays["image_indices"].tolist()
    return EvaluationResult(
        method=InferenceMethod(**meta["method"]),
        per_image_confusion=per_image_confusion,
        image_indices=image_indices,
        total_seconds=meta["total_seconds"],
        inference_seconds=meta["inference_seconds"],
        peak_memory_mb=meta["peak_memory_mb"],
        fallback_count=meta["fallback_count"],
        amp_dtype=meta["amp_dtype"],
        checkpoint_sha256=meta.get("checkpoint_sha256", ""),
    )


def evaluate_or_load(model, hf_split, mapping, method, device, output_dir, amp_dtype=torch.float16,
                     checkpoint_sha256="", recompute=False, expected_images=None):
    """Kayıtlı sonuç aynı yöntem, aynı checkpoint ve aynı görüntü sayısına aitse yükler;
    değilse değerlendirmeyi çalıştırıp kaydeder."""
    expected_images = len(hf_split) if expected_images is None else expected_images
    if not recompute:
        cached = load_evaluation(output_dir, method.name)
        if cached is not None:
            same_method = cached.method == method
            same_checkpoint = cached.checkpoint_sha256 == checkpoint_sha256
            same_size = cached.num_images == expected_images
            same_dtype = cached.amp_dtype == _dtype_name(amp_dtype)
            if same_method and same_checkpoint and same_size and same_dtype:
                print(f"[{method.name}] kayıtlı sonuç yüklendi.")
                return cached
            print(f"[{method.name}] kayıtlı sonuç farklı ayara ait; yeniden hesaplanıyor.")

    result = evaluate_method(model, hf_split, mapping, method, device, amp_dtype,
                             checkpoint_sha256=checkpoint_sha256)
    save_evaluation(result, output_dir)
    return result


# ---------------------------------------------------------------------------
# Regresyon kontrolü
# ---------------------------------------------------------------------------

def regression_check(result, reference_miou=config.REFERENCE_VAL_MIOU, tolerance=config.REFERENCE_TOLERANCE,
                     reference_valid_pixels=config.REFERENCE_VALID_PIXELS,
                     reference_classes=config.REFERENCE_CLASSES_IN_METRIC):
    """Referans yöntemin (8 tile) 12. notebook'taki validation sonucunu tekrar ürettiğini doğrular.

    Kontroller:
    1. Validation'daki geçerli piksel sayısı birebir aynı (aynı veri ve etiket dönüşümü).
    2. mIoU'ya giren sınıf sayısı aynı (37).
    3. mIoU referansa tolerans içinde yakın (fp16/bf16 ve cuDNN farkları için).
    Dönüş: (geçti_mi, kontrol tablosu listesi)
    """
    metrics = result.metrics
    checks = [
        {
            "check": "valid_pixels",
            "expected": reference_valid_pixels,
            "observed": metrics["valid_pixels"],
            "passed": metrics["valid_pixels"] == reference_valid_pixels,
        },
        {
            "check": "classes_in_metric",
            "expected": reference_classes,
            "observed": metrics["classes_in_metric"],
            "passed": metrics["classes_in_metric"] == reference_classes,
        },
        {
            "check": f"mIoU (|fark| <= {tolerance})",
            "expected": round(reference_miou, 6),
            "observed": round(metrics["mIoU"], 6),
            "passed": abs(metrics["mIoU"] - reference_miou) <= tolerance,
        },
    ]
    return all(c["passed"] for c in checks), checks
