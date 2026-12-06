"""Çıkarım yöntemleri: 8 tile, sliding window, tam görüntü ve yatay flip TTA.

Tüm yöntemler aynı çıktıyı üretir: (39, H, W) float32 semantik sınıf olasılıkları.
Kanal k, legacy sınıf k+1'e karşılık gelir. Model çıkışındaki kanal 0 (void)
hiçbir yöntemde kullanılmaz; bu, eğitim notebook'larındaki
`argmax(logits[:, 1:]) + 1` kuralıyla aynıdır.

Not: GroupNorm istatistikleri her örneğin tüm uzamsal alanı üzerinden hesaplanır.
Model 512x512 crop'larla eğitildi; tam görüntüde (1024x2048) GN ortalama/varyansı
farklı bir alan üzerinden hesaplanır. Bu nedenle tam görüntü çıkarımı daha fazla
bağlam görse de sonucu daha iyi ya da daha kötü olabilir; bu deneysel olarak ölçülür.
"""

import gc
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F

from . import config


@dataclass(frozen=True)
class InferenceMethod:
    """Bir çıkarım yönteminin tam tanımı (sonuç dosyalarına da kaydedilir).

    mode:
        "tiles"   -> örtüşmesiz tile_size x tile_size parçalar (eğitim/validation düzeni)
        "sliding" -> örtüşmeli pencereler, olasılıklar ağırlıklı ortalanır
        "full"    -> tek ileri geçiş; bellek yetmezse sliding window'a düşer
    """

    name: str
    mode: str
    hflip: bool = False
    tile_size: int = config.CROP_SIZE
    window: int = config.CROP_SIZE
    stride: int = config.CROP_SIZE // 2
    weighting: str = "gaussian"  # "gaussian" veya "uniform"
    fallback_window: int = config.CROP_SIZE
    fallback_stride: int = config.CROP_SIZE // 2
    # Modele verilecek görüntünün ölçeği. 1.0 = orijinal çözünürlük (önceki davranış).
    # 0.5 = half-resolution: görüntü bilinear küçültülür, olasılıklar orijinal boyuta
    # bilinear büyütülür, argmax orijinal çözünürlükte alınır.
    input_scale: float = 1.0

    def __post_init__(self):
        if not self.input_scale > 0:
            raise ValueError(f"input_scale pozitif olmalı: {self.input_scale}")
        if self.mode not in {"tiles", "sliding", "full"}:
            raise ValueError(f"Bilinmeyen mode: {self.mode}")
        if self.weighting not in {"gaussian", "uniform"}:
            raise ValueError(f"Bilinmeyen weighting: {self.weighting}")
        for size in (self.tile_size, self.window, self.fallback_window):
            if size % config.SIZE_DIVISOR != 0:
                raise ValueError(f"Pencere boyutu {config.SIZE_DIVISOR}'nın katı olmalı: {size}")
        if not (0 < self.stride <= self.window and 0 < self.fallback_stride <= self.fallback_window):
            raise ValueError("Stride 0'dan büyük ve pencere boyutundan küçük/eşit olmalı.")

    def to_dict(self):
        return asdict(self)


# ---------------------------------------------------------------------------
# Temel ileri geçiş
# ---------------------------------------------------------------------------

def _autocast(device, amp_dtype):
    enabled = amp_dtype is not None and device.type == "cuda"
    return torch.autocast(device_type=device.type, dtype=amp_dtype or torch.float16, enabled=enabled)


def forward_probabilities(model, batch, amp_dtype=torch.float16):
    """(B, 3, H, W) girdi -> (B, 39, H, W) float32 softmax olasılıkları (kanal 0 hariç)."""
    with _autocast(batch.device, amp_dtype):
        logits = model(batch)
    return torch.softmax(logits[:, 1:, :, :].float(), dim=1)


def _pad_right_bottom(image, target_h, target_w):
    """Görüntüyü sağdan/alttan doldurur. Reflect mümkün değilse 0 (= ortalama renk) kullanılır."""
    _, h, w = image.shape
    pad_h, pad_w = target_h - h, target_w - w
    if pad_h == 0 and pad_w == 0:
        return image
    mode = "reflect" if (pad_h < h and pad_w < w) else "constant"
    return F.pad(image.unsqueeze(0), (0, pad_w, 0, pad_h), mode=mode).squeeze(0)


# ---------------------------------------------------------------------------
# 1) Örtüşmesiz tile çıkarımı (12. notebook'taki validation düzeni)
# ---------------------------------------------------------------------------

def predict_tiles(model, image, tile_size=config.CROP_SIZE, amp_dtype=torch.float16):
    """Görüntüyü örtüşmesiz tile'lara böler, her tile'ı ayrı ileri geçişten geçirir.

    1024x2048 görüntü ve 512 tile için 8 tile üretir; 12. notebook'taki
    crop dataset'iyle piksel düzeyinde aynı girdileri kullanır.
    """
    _, height, width = image.shape
    if height % tile_size or width % tile_size:
        raise ValueError(f"Görüntü ({height}x{width}) tile boyutuna ({tile_size}) tam bölünmüyor.")

    probs = torch.empty((config.NUM_SEMANTIC_CLASSES, height, width), dtype=torch.float32, device=image.device)
    for top in range(0, height, tile_size):
        for left in range(0, width, tile_size):
            tile = image[:, top:top + tile_size, left:left + tile_size].unsqueeze(0)
            probs[:, top:top + tile_size, left:left + tile_size] = forward_probabilities(model, tile, amp_dtype)[0]
    return probs


# ---------------------------------------------------------------------------
# 2) Sliding window çıkarımı
# ---------------------------------------------------------------------------

def window_starts(length, window, stride):
    """Bir eksendeki pencere başlangıçları; son pencere kenara hizalanır, her piksel kapsanır."""
    if length <= window:
        return [0]
    starts = list(range(0, length - window + 1, stride))
    if starts[-1] != length - window:
        starts.append(length - window)
    return starts


def window_weight(window, weighting="gaussian", device="cpu"):
    """(1, window, window) ağırlık haritası.

    gaussian: merkezde 1, kenarlara doğru azalır (sigma = window/8, nnU-Net yaklaşımı).
    Kenar piksellerinin bağlamı daha zayıf olduğu için örtüşen bölgelerde merkeze yakın
    tahminler daha fazla ağırlık alır.
    """
    if weighting == "uniform":
        return torch.ones((1, window, window), dtype=torch.float32, device=device)
    coords = torch.arange(window, dtype=torch.float32, device=device) - (window - 1) / 2.0
    sigma = window / 8.0
    gauss = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    weight = gauss[:, None] * gauss[None, :]
    weight = weight / weight.max()
    return weight.clamp(min=1e-4).unsqueeze(0)


def predict_sliding_window(model, image, window=config.CROP_SIZE, stride=config.CROP_SIZE // 2,
                           weighting="gaussian", amp_dtype=torch.float16):
    """Örtüşmeli pencerelerle çıkarım; olasılıklar ağırlıklı ortalama ile birleştirilir."""
    _, height, width = image.shape
    padded = _pad_right_bottom(image, max(height, window), max(width, window))
    _, pad_h, pad_w = padded.shape

    accum = torch.zeros((config.NUM_SEMANTIC_CLASSES, pad_h, pad_w), dtype=torch.float32, device=image.device)
    weight_sum = torch.zeros((1, pad_h, pad_w), dtype=torch.float32, device=image.device)
    weight = window_weight(window, weighting, device=image.device)

    for top in window_starts(pad_h, window, stride):
        for left in window_starts(pad_w, window, stride):
            crop = padded[:, top:top + window, left:left + window].unsqueeze(0)
            probs = forward_probabilities(model, crop, amp_dtype)[0]
            accum[:, top:top + window, left:left + window] += probs * weight
            weight_sum[:, top:top + window, left:left + window] += weight

    accum /= weight_sum
    return accum[:, :height, :width]


# ---------------------------------------------------------------------------
# 3) Tam görüntü çıkarımı (+ bellek yetmezse sliding window'a geri dönüş)
# ---------------------------------------------------------------------------

def predict_full_image(model, image, amp_dtype=torch.float16, divisor=config.SIZE_DIVISOR):
    """Tüm görüntüyü tek ileri geçişte işler (kenarlar 16'nın katına doldurulur)."""
    _, height, width = image.shape
    target_h = ((height + divisor - 1) // divisor) * divisor
    target_w = ((width + divisor - 1) // divisor) * divisor
    padded = _pad_right_bottom(image, target_h, target_w)
    probs = forward_probabilities(model, padded.unsqueeze(0), amp_dtype)[0]
    return probs[:, :height, :width]


def _is_out_of_memory(error):
    oom_type = getattr(torch.cuda, "OutOfMemoryError", None)
    if oom_type is not None and isinstance(error, oom_type):
        return True
    return "out of memory" in str(error).lower()


def predict_full_image_with_fallback(model, image, method, amp_dtype=torch.float16):
    """Tam görüntü çıkarımını dener; CUDA bellek hatasında sliding window kullanır.

    Dönüş: (olasılıklar, fallback_kullanıldı_mı)
    """
    oom = False
    try:
        return predict_full_image(model, image, amp_dtype), False
    except RuntimeError as error:  # torch.cuda.OutOfMemoryError, RuntimeError alt sınıfıdır
        if not _is_out_of_memory(error):
            raise
        oom = True

    # Hata nesnesi kapsam dışına çıktıktan sonra belleği serbest bırak
    if oom:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    probs = predict_sliding_window(
        model, image,
        window=method.fallback_window,
        stride=method.fallback_stride,
        weighting=method.weighting,
        amp_dtype=amp_dtype,
    )
    return probs, True


# ---------------------------------------------------------------------------
# Ortak giriş noktası (+ yatay flip TTA)
# ---------------------------------------------------------------------------

def _predict_once(model, image, method, amp_dtype):
    if method.mode == "tiles":
        return predict_tiles(model, image, method.tile_size, amp_dtype), False
    if method.mode == "sliding":
        probs = predict_sliding_window(model, image, method.window, method.stride, method.weighting, amp_dtype)
        return probs, False
    return predict_full_image_with_fallback(model, image, method, amp_dtype)


@torch.inference_mode()
def predict_probabilities(model, image, method, amp_dtype=torch.float16):
    """Tek görüntü (3, H, W) için seçilen yöntemle (39, H, W) olasılık haritası üretir.

    method.hflip=True ise görüntü yatay çevrilerek ikinci kez tahmin edilir; tahmin geri
    çevrilir ve iki olasılık haritasının ortalaması alınır.
    Dönüş: (olasılıklar, fallback_kullanıldı_mı)
    """
    probs, used_fallback = _predict_once(model, image, method, amp_dtype)
    if method.hflip:
        flipped_probs, flipped_fallback = _predict_once(model, torch.flip(image, dims=[-1]), method, amp_dtype)
        probs.add_(torch.flip(flipped_probs, dims=[-1])).mul_(0.5)
        del flipped_probs
        used_fallback = used_fallback or flipped_fallback
    return probs, used_fallback


def upsample_probabilities(probs, output_size):
    """(39, h, w) olasılık haritasını (39, H, W) boyutuna bilinear interpolasyonla taşır.

    Sıra: önce olasılıklar yeniden boyutlandırılır, SONRA argmax alınır.
    - Bilinear, komşu olasılık vektörlerinin dışbükey birleşimidir; her pikselde
      olasılıklar toplamı 1 kalır.
    - align_corners=False, PIL'in görüntü küçültmesindeki piksel merkezi kuralıyla
      uyumludur (küçültme ve büyütme aynı koordinat sistemini kullanır).
    - Etiketleri nearest ile büyütmek yerine olasılıkları büyütmek sınıf sınırlarını
      orijinal çözünürlükte daha yumuşak ve doğru yerleştirir.
    Boyut zaten aynıysa tensör değişmeden döner (input_scale=1.0 davranışı korunur).
    """
    output_size = (int(output_size[0]), int(output_size[1]))
    if tuple(probs.shape[-2:]) == output_size:
        return probs
    return F.interpolate(probs.unsqueeze(0), size=output_size, mode="bilinear", align_corners=False).squeeze(0)


@torch.inference_mode()
def predict_labels(model, image, method, amp_dtype=torch.float16, output_size=None):
    """(H, W) int64 legacy sınıf tahmini (1..39) ve fallback bilgisi döndürür.

    output_size verilirse (ör. orijinal maske boyutu) olasılıklar argmax'tan önce bu
    boyuta bilinear taşınır. Verilmezse tahmin, girdi görüntüsünün çözünürlüğündedir.
    """
    probs, used_fallback = predict_probabilities(model, image, method, amp_dtype)
    if output_size is not None:
        probs = upsample_probabilities(probs, output_size)
    labels = probs.argmax(dim=0) + 1
    del probs
    return labels, used_fallback
