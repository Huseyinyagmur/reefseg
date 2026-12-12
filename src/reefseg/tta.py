"""Test-time augmentation (TTA) değerlendirmesi: multi-scale ve yatay flip.

Birleştirme kuralı (OLASILIK ortalaması, logit değil):
- Her bileşen (ölçek s, flip f) için görüntü s ile bilinear küçültülür, mevcut sliding-window
  çıkarımı (512/256, Gaussian) softmax olasılıkları üretir. Flip bileşeninde girdi yatay çevrilir,
  çıkan olasılık haritası argmax'tan ÖNCE geri çevrilir.
- Her bileşenin olasılığı orijinal maske çözünürlüğüne (1024x2048) bilinear taşınır
  (inference.upsample_probabilities), sonra eşit ağırlıkla ortalanır:
  flip'li varyantta her ölçek içinde (orijinal + geri çevrilmiş flip) / 2, ölçekler arasında eşit ağırlık.
- Argmax orijinal çözünürlükte alınır; confusion void (ID 0) pikselleri saymaz (metrics.confusion_from_prediction).

ss050 varyantı, mevcut validation protokolüyle (half_res_sliding512_s256_gauss) bit düzeyinde aynıdır.
"""

import time

import numpy as np
import torch

from . import config
from .data import assert_not_test_split, image_to_tensor, mask_to_tensor, resize_image, scaled_size
from .inference import InferenceMethod, predict_probabilities, upsample_probabilities
from .metrics import confusion_from_prediction

# Aşama 1'de karşılaştırılan dört varyant: ad -> (ölçekler, hflip)
TTA_VARIANTS = {
    "ss050": ((0.5,), False),
    "ss050_flip": ((0.5,), True),
    "ms": ((0.375, 0.5, 0.75), False),
    "ms_flip": ((0.375, 0.5, 0.75), True),
}


def component_weights(variants):
    """{(ölçek, flip_bileşeni_mi): {varyant: ağırlık}}; her varyantın ağırlıkları toplamı 1."""
    weights = {}
    for name, (scales, hflip) in variants.items():
        scales = tuple(float(s) for s in scales)
        if len(set(scales)) != len(scales) or not scales:
            raise ValueError(f"{name}: ölçekler boş olmamalı ve tekrar etmemeli: {scales}")
        views = [(s, False) for s in scales] + ([(s, True) for s in scales] if hflip else [])
        for view in views:
            weights.setdefault(view, {})[name] = 1.0 / len(views)
    return weights


def _sliding_method(scale, window, stride, weighting):
    return InferenceMethod(name=f"tta_s{scale}", mode="sliding", hflip=False, window=window, stride=stride,
                           weighting=weighting, input_scale=scale)


@torch.inference_mode()
def evaluate_tta_variants(model, hf_split, mapping, variants, device, amp_dtype=torch.float16,
                          window=config.CROP_SIZE, stride=config.CROP_SIZE // 2, weighting="gaussian",
                          limit=None, progress_every=0):
    """Her varyant için görüntü başına confusion yığını {ad: (N, 39, 39) int64}.

    Bileşenler (ölçek, flip) görüntü başına yalnızca bir kez hesaplanır ve ihtiyaç duyan
    varyantların birikimlerine ağırlığıyla eklenir.
    """
    assert_not_test_split(hf_split, role="TTA validation")
    model.eval()
    device = torch.device(device)
    weights = component_weights(variants)
    num_images = len(hf_split) if limit is None else min(int(limit), len(hf_split))
    out = {name: np.zeros((num_images, config.NUM_SEMANTIC_CLASSES, config.NUM_SEMANTIC_CLASSES), np.int64)
           for name in variants}
    start = time.perf_counter()

    for index in range(num_images):
        sample = hf_split[int(index)]
        image = sample["image"].convert("RGB")
        if image.size != sample["label"].size:
            raise ValueError(f"Görüntü ve maske boyutu farklı (index={index}).")
        mask = mask_to_tensor(sample["label"], mapping).to(device)
        output_size = tuple(mask.shape)
        accum = {}
        scaled_cache = {}
        for (scale, flipped), per_variant in sorted(weights.items()):   # ölçeğe göre grupla
            if scale not in scaled_cache:
                scaled = image if scale == 1.0 else resize_image(image, scaled_size(image.size, scale))
                scaled_cache = {scale: image_to_tensor(scaled).to(device)}   # en fazla bir ölçek bellekte
            tensor = scaled_cache[scale]
            if flipped:
                tensor = torch.flip(tensor, dims=[-1])
            probs, _ = predict_probabilities(model, tensor, _sliding_method(scale, window, stride, weighting),
                                             amp_dtype)
            if flipped:
                probs = torch.flip(probs, dims=[-1])        # tahmin orijinal yöne geri çevrilir
            probs = upsample_probabilities(probs, output_size)
            for name, w in per_variant.items():
                if name in accum:
                    accum[name].add_(probs, alpha=w)
                else:
                    accum[name] = probs * w if w != 1.0 else probs.clone()
            del probs
        for name, total in accum.items():
            labels = total.argmax(dim=0) + 1
            out[name][index] = confusion_from_prediction(labels, mask).cpu().numpy()
        del accum, scaled_cache, mask
        if progress_every and ((index + 1) % progress_every == 0 or index + 1 == num_images):
            print(f"  [TTA] {index + 1}/{num_images} görüntü | {time.perf_counter() - start:.0f} s", flush=True)
    return out
