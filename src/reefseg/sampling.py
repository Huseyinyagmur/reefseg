"""Repeat Factor Sampling (RFS, Gupta ve ark. 2019 – LVIS) için görüntü düzeyi örnekleme.

18. deney. Tanımlar:
- f_c: sınıf c'nin geçtiği TRAIN görüntülerinin oranı (piksel frekansı değil). Presence,
  eğitimin gördüğü ölçekte (image_scale, nearest) en az `min_pixels` piksel demektir.
- r_c = max(1, sqrt(t / f_c)); hiç geçmeyen sınıf için r_c = 1.
- r_i = min(max_repeat, max_{c ∈ i} r_c); sınıfı olmayan görüntü için r_i = 1.
  Birden fazla nadir sınıf içeren görüntüde en büyük faktör kullanılır (LVIS kuralı).

Sabit bütçe: her geçişte tam olarak N (= train görüntü sayısı) çekim yapılır, böylece adım
sayısı normal sampler ile aynı kalır. Çekimler systematic resampling ile dağıtılır: görüntü i,
λ_i = N·r_i/Σr için ⌊λ_i⌋ veya ⌈λ_i⌉ kez seçilir ve beklenen sayı tam λ_i'dir.

İndeks kodlaması: idx = (occ·N + görüntü)·crops + crop. occ (aynı geçişte kaçıncı tekrar) 0 iken
indeks eski sampler'ın indeksiyle aynıdır; dataset occ>0 için farklı bir crop/flip planı üretir.
"""

import hashlib

import numpy as np
from torch.utils.data import Sampler

from . import config
from .data import convert_mask, resize_mask, scaled_size

AGGREGATIONS = ("max",)
_RFS_SEED_SALT = 18_0001  # RFS rastgele akışını diğer tohumlardan ayırır


# ---------------------------------------------------------------------------
# İndeks kodlaması
# ---------------------------------------------------------------------------

def encode_crop_index(image_index, crop_index, occurrence, num_images, crops_per_image):
    return (int(occurrence) * int(num_images) + int(image_index)) * int(crops_per_image) + int(crop_index)


def decode_crop_index(index, num_images, crops_per_image):
    """-> (görüntü, crop, occurrence)."""
    occurrence, rest = divmod(int(index), int(num_images) * int(crops_per_image))
    image_index, crop_index = divmod(rest, int(crops_per_image))
    return image_index, crop_index, occurrence


# ---------------------------------------------------------------------------
# Sınıf varlığı ve tekrar faktörleri
# ---------------------------------------------------------------------------

def compute_class_presence(hf_split, mapping, image_scale, min_pixels=1, expected_images=None):
    """(N, 39) bool: görüntü i'de legacy sınıf c+1 en az `min_pixels` pikselle var mı.

    Yalnızca 'train' split'i kabul edilir; validation/test verisi RFS frekansına giremez.
    Maske eğitimdeki gibi küçültülür (ham ID'ler nearest, sonra LUT); void (0) sayılmaz.
    """
    split_name = str(getattr(hf_split, "split", ""))
    if split_name != "train":
        raise PermissionError(f"RFS frekansı yalnızca train split'inden hesaplanır (split='{split_name}').")
    if expected_images is not None and len(hf_split) != int(expected_images):
        raise ValueError(f"Train görüntü sayısı beklenenden farklı: {len(hf_split)} != {expected_images}")
    if int(min_pixels) < 1:
        raise ValueError("min_pixels en az 1 olmalı.")

    labels = hf_split.select_columns(["label"]) if hasattr(hf_split, "select_columns") else hf_split
    presence = np.zeros((len(hf_split), config.NUM_SEMANTIC_CLASSES), dtype=bool)
    for i in range(len(hf_split)):
        mask = labels[i]["label"]
        if image_scale != 1.0:
            mask = resize_mask(mask, scaled_size(mask.size, image_scale))
        counts = np.bincount(convert_mask(mask, mapping).ravel(), minlength=config.NUM_CLASSES)
        presence[i] = counts[1:config.NUM_CLASSES] >= int(min_pixels)
    return presence


def repeat_factors(presence, threshold, aggregation="max", max_repeat=4.0):
    """-> (r_görüntü [N], r_sınıf [C], f_sınıf [C])."""
    presence = np.asarray(presence, dtype=bool)
    if presence.ndim != 2 or presence.shape[0] == 0:
        raise ValueError(f"presence (N>0, C) boyutunda olmalı: {presence.shape}")
    if not threshold > 0:
        raise ValueError("RFS eşiği pozitif olmalı.")
    if aggregation not in AGGREGATIONS:
        raise ValueError(f"aggregation şunlardan biri olmalı: {AGGREGATIONS}")
    if not max_repeat >= 1:
        raise ValueError("max_repeat en az 1 olmalı.")

    freq = presence.mean(axis=0)
    with np.errstate(divide="ignore"):
        r_cls = np.where(freq > 0, np.maximum(1.0, np.sqrt(threshold / np.where(freq > 0, freq, 1.0))), 1.0)
    r_cls = np.minimum(r_cls, float(max_repeat))
    r_img = np.where(presence, r_cls[None, :], 1.0).max(axis=1)
    return r_img, r_cls, freq


def factor_fingerprint(presence, r_img):
    """Presence matrisi + faktörlerin SHA-256 özeti (resume'da verinin değişmediğini doğrular)."""
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(presence, dtype=np.uint8).tobytes())
    digest.update(np.ascontiguousarray(r_img, dtype=np.float64).tobytes())
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Sabit bütçeli systematic resampling ve sampler
# ---------------------------------------------------------------------------

def systematic_counts(weights, total, rng):
    """Toplamı tam `total` olan çekim sayıları; her biri ⌊λ⌋ veya ⌈λ⌉ ve beklenen değeri λ.

    λ_i = total·w_i/Σw. Görüntü sırası her çağrıda rastgele permütasyonla karıştırılır, böylece
    hangi görüntünün ⌈λ⌉ alacağı yalnızca kesirli kısma ve rastgele ofsete bağlıdır.
    """
    weights = np.asarray(weights, dtype=np.float64)
    order = rng.permutation(len(weights))
    expected = total * weights[order] / weights[order].sum()
    edges = np.concatenate([[0.0], np.cumsum(expected)])
    edges[-1] = float(total)                                   # yuvarlama hatasını kapat
    positions = rng.random() + np.arange(total)
    counts_ordered = np.diff(np.searchsorted(positions, edges, side="left"))
    counts = np.empty(len(weights), dtype=np.int64)
    counts[order] = counts_ordered
    return counts


class RepeatFactorCropSampler(Sampler):
    """Geçiş başına N çekim; her çekimin tüm crop'ları art arda (ImageGroupedCropSampler gibi).

    Sonuç yalnızca (seed, set_epoch değeri) ile belirlenir: resume sonrası aynı sıra üretilir.
    """

    kind = "rfs"

    def __init__(self, repeat_factors, crops_per_image, seed=config.SEED):
        r = np.asarray(repeat_factors, dtype=np.float64)
        if r.ndim != 1 or len(r) == 0 or not np.all(np.isfinite(r)) or r.min() < 1.0:
            raise ValueError("Tekrar faktörleri sonlu, ≥1 ve boş olmayan bir vektör olmalı.")
        self.repeat_factors = r
        self.num_images = len(r)
        self.crops_per_image = int(crops_per_image)
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def _rng(self):
        return np.random.default_rng([_RFS_SEED_SALT, self.seed, self.epoch])

    def pass_draws(self):
        """Bu geçişteki (görüntü, occurrence) çekimleri, eğitim sırasıyla."""
        rng = self._rng()
        counts = systematic_counts(self.repeat_factors, self.num_images, rng)
        draws = [(img, occ) for img in range(self.num_images) for occ in range(int(counts[img]))]
        return [draws[k] for k in rng.permutation(len(draws))], rng

    def __iter__(self):
        draws, rng = self.pass_draws()
        for image_index, occurrence in draws:
            for crop_index in rng.permutation(self.crops_per_image):
                yield encode_crop_index(image_index, crop_index, occurrence, self.num_images, self.crops_per_image)

    def __len__(self):
        return self.num_images * self.crops_per_image

    def verify_pass(self):
        """Geçişin tutarlılığını doğrular; özet döndürür (eğitim döngüsü her geçişte çağırır)."""
        order = [decode_crop_index(i, self.num_images, self.crops_per_image) for i in self]
        if len(order) != len(self):
            raise RuntimeError(f"RFS geçişi {len(order)} adım üretti, beklenen {len(self)}.")
        draws = {}
        for image_index, crop_index, occurrence in order:
            draws.setdefault((image_index, occurrence), set()).add(crop_index)
        if len(draws) != self.num_images or any(c != set(range(self.crops_per_image)) for c in draws.values()):
            raise RuntimeError("RFS geçişinde her çekim tüm crop'larını tam bir kez içermiyor.")
        return {"draws": len(draws), "steps": len(order),
                "unique_images": len({img for img, _ in draws}),
                "max_occurrence": max(occ for _, occ in draws)}
