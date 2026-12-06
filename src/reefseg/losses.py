"""Kayıp fonksiyonları: 0.5 CrossEntropy + 0.5 Dice.

Tanımlar 12. notebook (en iyi GroupNorm U-Net) ile birebir aynıdır:
- Model 40 kanal üretir; kanal 0 (void) kullanılmaz, CE ve Dice 1..39 kanallarında hesaplanır.
- ID 0 pikselleri iki kayıptan da çıkarılır.
- Dice, batch içinde GT'de bulunan sınıfların ortalamasıdır ("present-class" Dice).
  (AdamW notebook'undaki "all-class" Dice burada KULLANILMAZ.)
"""

import torch
import torch.nn.functional as F

from . import config


def cross_entropy_loss(logits, targets, ignore_index=config.IGNORE_INDEX,
                       num_classes=config.NUM_SEMANTIC_CLASSES):
    """Void pikselleri hariç ortalama cross entropy (sınıf ağırlığı yok)."""
    semantic_logits = logits[:, 1:, :, :].float()
    valid_mask = targets != ignore_index
    safe_targets = (targets - 1).clamp(min=0, max=num_classes - 1)
    pixel_losses = F.cross_entropy(semantic_logits, safe_targets, reduction="none")
    return (pixel_losses * valid_mask).sum() / valid_mask.sum().clamp(min=1)


def dice_loss(logits, targets, smooth=1.0, ignore_index=config.IGNORE_INDEX,
              num_classes=config.NUM_SEMANTIC_CLASSES):
    """1 - (batch'te bulunan sınıfların ortalama soft Dice'ı)."""
    semantic_logits = logits[:, 1:, :, :].float()
    probs = torch.softmax(semantic_logits, dim=1)

    valid_mask = (targets != ignore_index).unsqueeze(1).float()
    safe_targets = (targets - 1).clamp(min=0, max=num_classes - 1)
    target_one_hot = F.one_hot(safe_targets, num_classes=num_classes).permute(0, 3, 1, 2).float()

    probs = probs * valid_mask
    target_one_hot = target_one_hot * valid_mask

    intersection = (probs * target_one_hot).sum(dim=(0, 2, 3))
    denominator = probs.sum(dim=(0, 2, 3)) + target_one_hot.sum(dim=(0, 2, 3))
    dice_scores = (2 * intersection + smooth) / (denominator + smooth)
    present_classes = target_one_hot.sum(dim=(0, 2, 3)) > 0

    if present_classes.any():
        return 1 - dice_scores[present_classes].mean()
    return logits.sum() * 0.0


def combined_loss(logits, targets, ce_weight=0.5, dice_weight=0.5):
    """Toplam kayıp ve izleme için ayrık (detach edilmiş) CE ve Dice değerleri."""
    ce = cross_entropy_loss(logits, targets)
    dice = dice_loss(logits, targets)
    total = ce_weight * ce + dice_weight * dice
    return total, ce.detach(), dice.detach()
