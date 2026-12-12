"""Global confusion matrix metrikleri, bootstrap güven aralıkları ve sınıf bazlı analiz.

Metrik tanımları 12. notebook ile aynıdır:
- Confusion matrix 39x39: satır = gerçek sınıf, sütun = tahmin; ID 0 pikselleri dışarıda.
- Tüm görüntülerin confusion matrix'i toplanır, metrik bu toplamdan hesaplanır
  (görüntü başına mIoU ortalaması alınmaz).
- mIoU ve Mean Dice: gerçek maskede en az bir pikseli olan sınıfların ortalaması.
- Pixel accuracy: doğru piksel / geçerli piksel.

Bootstrap: validation görüntüleri yerine koyarak yeniden örneklenir (görüntü düzeyinde);
her örneklemde görüntülerin confusion matrix'leri toplanıp mIoU aynı tanımla hesaplanır.
Bir sınıf o örneklemde hiç yoksa ortalamaya girmez (ana metrikle tutarlı).
"""

import warnings

import numpy as np
import pandas as pd
import torch

from . import config


# ---------------------------------------------------------------------------
# Confusion matrix
# ---------------------------------------------------------------------------

def confusion_from_prediction(prediction, target, num_classes=config.NUM_SEMANTIC_CLASSES):
    """Tahmin (1..39) ve hedef (0..39) tensörlerinden 39x39 int64 confusion matrix üretir.

    Hedefte ID 0 (void) olan pikseller sayılmaz. 12. notebook ile aynı kodlama kullanılır.
    """
    if prediction.shape != target.shape:
        raise ValueError(f"Tahmin ve hedef boyutu farklı: {tuple(prediction.shape)} vs {tuple(target.shape)}")
    valid = (target >= 1) & (target <= num_classes)
    if not valid.any():
        return torch.zeros((num_classes, num_classes), dtype=torch.int64, device=target.device)
    pred_valid = prediction[valid].long()
    if pred_valid.min() < 1 or pred_valid.max() > num_classes:
        raise ValueError("Tahmin ID'leri 1..39 aralığının dışında.")
    encoded = (target[valid].long() - 1) * num_classes + (pred_valid - 1)
    return torch.bincount(encoded, minlength=num_classes * num_classes).reshape(num_classes, num_classes)


def per_image_counts(per_image_confusion):
    """(N, C, C) confusion yığınından görüntü başına TP, GT ve tahmin sayıları (N, C) üretir."""
    conf = np.asarray(per_image_confusion, dtype=np.float64)
    tp = np.einsum("nii->ni", conf)
    gt = conf.sum(axis=2)
    pred = conf.sum(axis=1)
    return tp, gt, pred


# ---------------------------------------------------------------------------
# Metrikler
# ---------------------------------------------------------------------------

def metrics_from_counts(tp, gt, pred):
    """TP, GT ve tahmin piksel sayılarından (C,) metrikleri hesaplar."""
    tp = np.asarray(tp, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    num_classes = tp.shape[0]

    union = gt + pred - tp
    present = gt > 0
    iou = np.full(num_classes, np.nan)
    dice = np.full(num_classes, np.nan)
    iou[present] = tp[present] / np.maximum(union[present], 1.0)
    dice[present] = 2.0 * tp[present] / np.maximum(gt[present] + pred[present], 1.0)
    valid_pixels = gt.sum()

    return {
        "mIoU": float(np.nanmean(iou[present])) if present.any() else 0.0,
        "mean_dice": float(np.nanmean(dice[present])) if present.any() else 0.0,
        "pixel_accuracy": float(tp.sum() / max(valid_pixels, 1.0)),
        "classes_in_metric": int(present.sum()),
        "valid_pixels": int(valid_pixels),
        "iou": iou,
        "dice": dice,
        "gt_pixels": gt,
        "pred_pixels": pred,
        "present": present,
    }


def metrics_from_confusion(confusion):
    """39x39 confusion matrix'ten metrikler (12. notebook'taki validate_one_epoch ile aynı)."""
    matrix = np.asarray(confusion, dtype=np.int64)
    tp = np.diag(matrix)
    gt = matrix.sum(axis=1)
    pred = matrix.sum(axis=0)
    return metrics_from_counts(tp, gt, pred)


# ---------------------------------------------------------------------------
# Robust mIoU (ikincil metrik)
# ---------------------------------------------------------------------------

ROBUST_MAX_EXCLUDED_IMAGES = 3   # validation'da <= 3 görüntüde bulunan sınıflar robust mIoU'dan çıkarılır


def robust_class_mask(per_image_confusion, max_excluded_images=ROBUST_MAX_EXCLUDED_IMAGES):
    """(C,) bool: sınıf, GT'de en az `max_excluded_images + 1` görüntüde var mı; ve görüntü sayıları (C,).

    Yalnızca gerçek maskeye (confusion satırları) bakar; model tahmininden bağımsızdır. Void (ID 0)
    confusion'a hiç girmediği için sayılmaz.
    """
    _, gt, _ = per_image_counts(per_image_confusion)
    images_with_class = (gt > 0).sum(axis=0).astype(np.int64)
    return images_with_class > int(max_excluded_images), images_with_class


def robust_metrics(per_image_confusion, max_excluded_images=ROBUST_MAX_EXCLUDED_IMAGES):
    """Dataset düzeyi confusion'dan robust mIoU: az görüntülü sınıflar ortalamadan çıkarılır.

    Normal mIoU tanımı (GT'de bulunan tüm sınıflar) değişmez; bu yalnızca ikincil bir metriktir.
    excluded_class_ids: GT'de bulunduğu halde (>=1 görüntü) çıkarılan sınıflar (1..39 ID'leri).
    """
    keep, images = robust_class_mask(per_image_confusion, max_excluded_images)
    metrics = metrics_from_confusion(np.asarray(per_image_confusion).sum(axis=0))
    used = metrics["present"] & keep
    excluded = np.flatnonzero(metrics["present"] & ~keep) + 1
    return {
        "robust_mIoU": float(np.mean(metrics["iou"][used])) if used.any() else 0.0,
        "robust_mean_dice": float(np.mean(metrics["dice"][used])) if used.any() else 0.0,
        "robust_classes_in_metric": int(used.sum()),
        "excluded_class_ids": [int(c) for c in excluded],
        "images_with_class": images,
    }


def summary_row(metrics):
    """Metrik sözlüğünden yalnızca skaler değerleri döndürür (tablo satırı için)."""
    keys = ["mIoU", "mean_dice", "pixel_accuracy", "classes_in_metric", "valid_pixels"]
    return {key: metrics[key] for key in keys}


# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------

def bootstrap_weights(num_images, n_boot=2000, seed=config.SEED):
    """(n_boot, N) yeniden örnekleme ağırlıkları: her satır N görüntünün kaç kez seçildiği."""
    rng = np.random.default_rng(seed)
    probabilities = np.full(num_images, 1.0 / num_images)
    return rng.multinomial(num_images, probabilities, size=n_boot).astype(np.float64)


def _miou_batch(tp, gt, pred):
    """(B, C) sayı yığınlarından örneklem başına mIoU (B,) ve sınıf IoU (B, C)."""
    union = gt + pred - tp
    present = gt > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = np.where(present, tp / np.maximum(union, 1.0), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        miou = np.nanmean(iou, axis=1)
    return miou, iou


def _interval(samples, confidence):
    alpha = (1.0 - confidence) / 2.0
    return float(np.nanquantile(samples, alpha)), float(np.nanquantile(samples, 1.0 - alpha))


def bootstrap_miou(per_image_confusion, n_boot=2000, seed=config.SEED, confidence=0.95, weights=None):
    """mIoU için görüntü düzeyinde bootstrap güven aralığı.

    Dönüş sözlüğü: point (tüm veri), mean, std, low, high, samples, class_iou_samples.
    """
    tp, gt, pred = per_image_counts(per_image_confusion)
    if weights is None:
        weights = bootstrap_weights(tp.shape[0], n_boot, seed)
    miou, class_iou = _miou_batch(weights @ tp, weights @ gt, weights @ pred)
    low, high = _interval(miou, confidence)
    point = metrics_from_counts(tp.sum(0), gt.sum(0), pred.sum(0))["mIoU"]
    return {
        "point": point,
        "mean": float(np.nanmean(miou)),
        "std": float(np.nanstd(miou)),
        "low": low,
        "high": high,
        "confidence": confidence,
        "n_boot": int(weights.shape[0]),
        "samples": miou,
        "class_iou_samples": class_iou,
    }


def paired_bootstrap_difference(per_image_confusion_a, per_image_confusion_b, n_boot=2000,
                                seed=config.SEED, confidence=0.95):
    """B - A mIoU farkı için eşleştirilmiş bootstrap.

    İki yöntem aynı görüntü yeniden örneklemleriyle değerlendirilir; böylece görüntü
    zorluğundan gelen ortak varyans farktan düşer. İki girdinin aynı görüntüleri aynı
    sırayla içermesi gerekir.
    """
    a = np.asarray(per_image_confusion_a)
    b = np.asarray(per_image_confusion_b)
    if a.shape != b.shape:
        raise ValueError(f"Eşleştirilmiş bootstrap için şekiller aynı olmalı: {a.shape} vs {b.shape}")

    weights = bootstrap_weights(a.shape[0], n_boot, seed)
    result_a = bootstrap_miou(a, confidence=confidence, weights=weights)
    result_b = bootstrap_miou(b, confidence=confidence, weights=weights)
    diff = result_b["samples"] - result_a["samples"]
    low, high = _interval(diff, confidence)
    return {
        "point_difference": result_b["point"] - result_a["point"],
        "mean_difference": float(np.nanmean(diff)),
        "low": low,
        "high": high,
        "probability_b_better": float(np.nanmean(diff > 0)),
        "confidence": confidence,
        "n_boot": n_boot,
        "samples": diff,
    }


def bootstrap_class_iou_table(per_image_confusion, class_names, n_boot=2000, seed=config.SEED,
                              confidence=0.95):
    """Sınıf bazlı IoU, bootstrap güven aralığı ve piksel sayıları tablosu."""
    boot = bootstrap_miou(per_image_confusion, n_boot=n_boot, seed=seed, confidence=confidence)
    total = np.asarray(per_image_confusion).sum(axis=0)
    metrics = metrics_from_confusion(total)
    class_samples = boot["class_iou_samples"]
    alpha = (1.0 - confidence) / 2.0

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        low = np.nanquantile(class_samples, alpha, axis=0)
        high = np.nanquantile(class_samples, 1.0 - alpha, axis=0)

    tp, gt, _ = per_image_counts(per_image_confusion)
    num_classes = total.shape[0]
    return pd.DataFrame({
        "class_id": np.arange(1, num_classes + 1),
        "class_name": [class_names[i] for i in range(1, num_classes + 1)],
        "gt_pixels": metrics["gt_pixels"].astype(np.int64),
        "pred_pixels": metrics["pred_pixels"].astype(np.int64),
        "images_with_class": (gt > 0).sum(axis=0).astype(np.int64),
        "IoU": metrics["iou"],
        "IoU_low": np.where(metrics["present"], low, np.nan),
        "IoU_high": np.where(metrics["present"], high, np.nan),
        "Dice": metrics["dice"],
    })


# ---------------------------------------------------------------------------
# Sınıf frekans grupları ve hata analizi
# ---------------------------------------------------------------------------

def assign_frequency_groups(presence_df, count_column="train_image_count"):
    """Sınıfları train'de görüldükleri görüntü sayısına göre üç eşit gruba ayırır.

    Dönüş: class_id -> "tail" / "mid" / "head" eşleyen pandas Series.
    Yalnızca train split'inden türetilmiş tablo kullanılır (veri sızıntısı yok).
    """
    ranks = presence_df[count_column].rank(method="first")
    groups = pd.qcut(ranks, q=3, labels=["tail", "mid", "head"])
    return pd.Series(groups.astype(str).values, index=presence_df["class_id"].astype(int).values, name="group")


def group_mean_iou(class_table, groups, iou_column="IoU"):
    """Her frekans grubunda IoU ortalaması (validation'da bulunmayan sınıflar hariç)."""
    table = class_table[["class_id", iou_column]].copy()
    table["group"] = table["class_id"].map(groups)
    rows = []
    for group_name in ["tail", "mid", "head"]:
        subset = table[table["group"] == group_name]
        valid = subset[iou_column].dropna()
        rows.append({
            "group": group_name,
            "classes_total": int(len(subset)),
            "classes_in_val": int(len(valid)),
            "mean_IoU": float(valid.mean()) if len(valid) else np.nan,
            "zero_IoU_classes": int((valid == 0).sum()),
        })
    return pd.DataFrame(rows)


def top_confusions(confusion, class_names, top_k=15):
    """En büyük karışıklıklar: gerçek sınıf piksellerinin hangi oranı başka sınıfa gidiyor?"""
    matrix = np.asarray(confusion, dtype=np.float64)
    gt = matrix.sum(axis=1, keepdims=True)
    share = np.divide(matrix, gt, out=np.zeros_like(matrix), where=gt > 0)
    np.fill_diagonal(share, 0.0)

    order = np.argsort(share, axis=None)[::-1][:top_k]
    rows = []
    for flat_index in order:
        true_index, pred_index = np.unravel_index(flat_index, share.shape)
        if share[true_index, pred_index] <= 0:
            break
        rows.append({
            "true_class": class_names[true_index + 1],
            "predicted_as": class_names[pred_index + 1],
            "share_of_true_pixels": float(share[true_index, pred_index]),
            "pixels": int(matrix[true_index, pred_index]),
        })
    return pd.DataFrame(rows)
