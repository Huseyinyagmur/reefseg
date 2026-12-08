"""16. deney: eğitimsiz (post-hoc) logit düzeltmesi.

    adjusted_logits[k] = logits[k] - tau * log(prior[k]),   k = 1..39

- prior: train split maskelerinin piksel frekansı (ID 0 / void sayılmaz).
- Kanal 0 (void) hiç değiştirilmez; çıkarım hattı onu zaten kullanmaz.
- Düzeltme, her pencerenin logit'lerine softmax'tan ÖNCE uygulanır. Sonrası mevcut hatla
  aynıdır: Gaussian ağırlıklı olasılık birleştirme -> bilinear büyütme -> argmax.
- Model ağırlıkları değişmez: düzeltme, parametresi olmayan bir sarmalayıcıdaki sabit
  buffer'dır. Optimizer, scheduler, GradScaler veya geri yayılım kullanılmaz.
"""

import hashlib
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from . import config
from .data import assert_not_test_split, convert_mask, resize_mask, scaled_size
from .metrics import metrics_from_confusion

NUM_C = config.NUM_SEMANTIC_CLASSES


# ---------------------------------------------------------------------------
# Prior ve offset
# ---------------------------------------------------------------------------

def log_priors_from_counts(pixel_counts):
    """39 sınıfın (1..39) piksel sayılarından log prior (39,) üretir.

    Sıfır sayım log(0) = -inf verir; prior'ı tanımsız bir sınıf için düzeltme yapılamaz.
    """
    counts = np.asarray(pixel_counts, dtype=np.float64)
    if counts.shape != (NUM_C,):
        raise ValueError(f"{NUM_C} sınıf için sayım bekleniyordu, shape={counts.shape}")
    if not np.all(counts > 0):
        raise ValueError(f"Sayımı sıfır olan sınıf var: {np.where(counts <= 0)[0] + 1}")
    return np.log(counts / counts.sum())


def logit_offset(log_priors, tau):
    """(40,) float32 offset: kanal 0 = 0, kanal k = -tau * log(prior[k])."""
    offset = torch.zeros(config.NUM_CLASSES, dtype=torch.float32)
    offset[1:] = torch.as_tensor(-float(tau) * np.asarray(log_priors), dtype=torch.float32)
    return offset


class LogitAdjustedModel(nn.Module):
    """Modelin logit'lerine sabit bir sınıf offset'i ekler. Yeni parametre içermez."""

    def __init__(self, model, offset):
        super().__init__()
        self.model = model
        self.register_buffer("offset", offset.detach().clone().view(1, -1, 1, 1))

    def forward(self, x):
        return self.model(x) + self.offset.to(x.device)


def parameter_digest(model):
    """Model parametrelerinin (buffer'lar hariç) bayt düzeyinde SHA-256 özeti."""
    digest = hashlib.sha256()
    for param in model.parameters():
        digest.update(param.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Train piksel sayımı
# ---------------------------------------------------------------------------

def count_train_pixels(hf_split, mapping, image_scale=0.5, progress_every=200):
    """Train maskelerindeki legacy sınıf piksel sayıları (40,), indeks 0 = void.

    Maske, eğitimdekiyle aynı şekilde nearest-neighbor ile image_scale'e küçültülür
    (training.ScaledCropDataset ile aynı resize_mask + convert_mask sırası).
    """
    assert_not_test_split(hf_split, role="prior hesabı")
    split_name = getattr(hf_split, "split", None)
    if split_name is not None and str(split_name) != "train":
        raise PermissionError(f"Prior yalnızca train split'inden hesaplanır (verilen: {split_name}).")

    labels_only = hf_split.select_columns(["label"]) if hasattr(hf_split, "select_columns") else hf_split
    counts = np.zeros(config.NUM_CLASSES, dtype=np.int64)
    start = time.perf_counter()
    for index in range(len(labels_only)):
        mask = labels_only[index]["label"]
        if image_scale != 1.0:
            mask = resize_mask(mask, scaled_size(mask.size, image_scale))
        legacy = convert_mask(mask, mapping)
        counts += np.bincount(legacy.ravel(), minlength=config.NUM_CLASSES)[:config.NUM_CLASSES]
        if progress_every and ((index + 1) % progress_every == 0 or index + 1 == len(labels_only)):
            print(f"  [prior] {index + 1}/{len(labels_only)} maske ({time.perf_counter() - start:.0f} sn)")
    return counts


# ---------------------------------------------------------------------------
# 2-fold çapraz seçim
# ---------------------------------------------------------------------------

def two_fold_indices(num_images, seed=config.SEED):
    """Görüntü indekslerini sabit tohumla karıştırıp iki ayrık fold'a böler (sıralı döner)."""
    order = np.random.default_rng(seed).permutation(num_images)
    half = num_images // 2
    return np.sort(order[:half]), np.sort(order[half:])


def fold_miou(per_image_confusion, indices):
    """Verilen görüntülerin toplam confusion'ından mIoU (yalnızca o görüntülerde bulunan sınıflar)."""
    return metrics_from_confusion(np.asarray(per_image_confusion)[np.asarray(indices)].sum(axis=0))["mIoU"]


def cross_fit_tau(per_tau_confusions, folds):
    """Her fold için tau diğer fold'da seçilir, ayrılmış fold'da değerlendirilir.

    per_tau_confusions: {tau: (N, 39, 39)}; folds: (indices_0, indices_1).
    Eşitlikte en küçük tau seçilir (düzeltme yok tarafında kalınır).
    Dönüş: (satırlar, pooled) — pooled her görüntü için kendi fold'unda seçilen tau'nun
    confusion'ıdır (N, 39, 39); bu, iki fold'un birleşik çapraz seçim sonucudur.
    """
    taus = sorted(per_tau_confusions)
    if 0.0 not in per_tau_confusions:
        raise ValueError("Karşılaştırma için tau=0 gerekli.")
    reference = per_tau_confusions[0.0]
    pooled = np.zeros_like(reference)
    rows = []
    for held_out, (select_idx, eval_idx) in enumerate(((folds[1], folds[0]), (folds[0], folds[1]))):
        select_scores = {tau: fold_miou(per_tau_confusions[tau], select_idx) for tau in taus}
        best = max(select_scores.values())
        selected = min(tau for tau in taus if select_scores[tau] == best)
        heldout_selected = fold_miou(per_tau_confusions[selected], eval_idx)
        heldout_zero = fold_miou(reference, eval_idx)
        pooled[eval_idx] = per_tau_confusions[selected][eval_idx]
        row = {
            "held_out_fold": held_out,
            "selection_images": len(select_idx),
            "held_out_images": len(eval_idx),
            "selected_tau": selected,
            "selection_miou_selected": select_scores[selected],
            "selection_miou_tau0": select_scores[0.0],
            "heldout_miou_selected": heldout_selected,
            "heldout_miou_tau0": heldout_zero,
            "heldout_delta": heldout_selected - heldout_zero,
        }
        row.update({f"selection_miou_tau{tau:.2f}": score for tau, score in select_scores.items()})
        row.update({f"heldout_miou_tau{tau:.2f}": fold_miou(per_tau_confusions[tau], eval_idx) for tau in taus})
        rows.append(row)
    return rows, pooled


# ---------------------------------------------------------------------------
# Sınıf tablosu
# ---------------------------------------------------------------------------

def class_table(confusion, class_names):
    """39x39 confusion'dan sınıf bazında IoU, Dice, precision, recall tablosu."""
    matrix = np.asarray(confusion, dtype=np.float64)
    metrics = metrics_from_confusion(matrix.astype(np.int64))
    tp = np.diag(matrix)
    gt, pred = matrix.sum(axis=1), matrix.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        precision = np.where(pred > 0, tp / pred, np.nan)
        recall = np.where(gt > 0, tp / gt, np.nan)
    return pd.DataFrame({
        "class_id": np.arange(1, NUM_C + 1),
        "class_name": [class_names[i] for i in range(1, NUM_C + 1)],
        "gt_pixels": gt.astype(np.int64),
        "pred_pixels": pred.astype(np.int64),
        "tp_pixels": tp.astype(np.int64),
        "IoU": metrics["iou"],
        "Dice": metrics["dice"],
        "precision": precision,
        "recall": recall,
        "in_metric": metrics["present"],
    })
