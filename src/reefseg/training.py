"""Eğitim altyapısı: konfigürasyon, ölçekli crop dataset'i, sampler ve eğitim döngüsü.

Davranış, image_scale=1.0 için 12. notebook'taki GroupNorm U-Net eğitimiyle aynıdır:
- sabit ızgara crop'ları (augmentation yok),
- görüntü sırası her epoch karıştırılır; aynı görüntünün crop'ları art arda gelir,
- Adam, ReduceLROnPlateau (validation mIoU'yu maksimize eder), fp16 AMP + GradScaler,
- 0.5 CE + 0.5 Dice (losses.py), ID 0 ignore,
- en iyi checkpoint: validation mIoU'da kesin artış (12. notebook'taki kural),
- early stopping: art arda `early_stopping_patience` epoch iyileşme yoksa.

Farklar (kasıtlı ve belgelenmiş):
- Validation, orijinal çözünürlüklü maskelerle ve konfigürasyondaki çıkarım
  yöntemiyle (sliding window) yapılır. Validation loss hesaplanmaz; model seçimi
  zaten mIoU iledir.
- image_scale < 1 ise görüntü ve maske eğitimden önce küçültülür (half-resolution).

Sanal epoch (adım eşleştirme):
- Bir "epoch", veri üzerinden `passes_per_epoch` geçişten oluşur. Half-resolution'da
  1 geçiş = 3.580 adım, 4 geçiş = 14.320 adım = baseline'ın bir epoch'u.
- Her geçişte her crop tam bir kez görülür; her geçiş farklı bir sampler tohumu kullanır
  (global geçiş indeksi). Sanal epoch başına her crop tam `passes_per_epoch` kez görülür.
- Validation, ReduceLROnPlateau ve early stopping yalnızca sanal epoch sonunda çalışır.
- passes_per_epoch=1 iken sampler tohumları 12. notebook ile aynıdır (seed + epoch).

15. deney eklemeleri (varsayılan değerlerle önceki davranış değişmez):
- augmentation=True: hafif geometrik augmentation (light_geo_crop_plan).
- init_checkpoint: yeni deneyi önceki bir checkpoint'ten başlatır (dosya yalnızca okunur).
- track_validation_loss=True: her epoch sonunda validation loss (izleme amaçlı) kaydedilir.

17. deney eklemeleri (varsayılan architecture="unet" ile önceki davranış değişmez):
- architecture="unet_aspp": bottleneck çıkışına sıfır başlatılmış Residual ASPP (model.py).
- "unet" checkpoint'inden "unet_aspp" başlatma: taban ağırlıkları, Adam durumu (yalnızca taban
  parametreleri), scheduler ve GradScaler taşınır; ASPP parametreleri ikinci bir Adam grubunda
  durumsuz başlar (bkz. initialize_from_checkpoint).

18. deney eklemeleri (varsayılan sampler="grouped" ile önceki davranış bit düzeyinde değişmez):
- sampler="rfs": Repeat Factor Sampling (sampling.py). Faktörler yalnızca train maskelerinden;
  geçiş başına N çekim (adım sayısı aynı). Aynı geçişte tekrar seçilen görüntü, crop planında
  `occurrence` sayesinde farklı crop/flip alır; ızgara crop'u yalnızca ilk çekime aittir.
- Checkpoint'e RFS faktör özeti (SHA-256) yazılır; resume'da train maskeleri değişmişse reddedilir.

19. deney eklemeleri (varsayılan normalization="gn", site_metrics=False, track_peak_vram=False ile
önceki davranış ve history kolonları değişmez):
- normalization="ibn": model.IBN_POSITIONS normları (enc1 ilk norm) ShallowIBNorm. Parametre adları/şekilleri aynı;
  "gn" checkpoint'i strict yüklenir (yalnızca gn -> ibn başlatmaya izin verilir), Adam durumu tek grup
  olarak aynen taşınır.
- site_metrics=True: her epoch validation confusion'larından site bazlı mIoU ve görülen/görülmeyen
  site mIoU'su history'ye yazılır (yalnızca izleme; model seçimi yine toplam mIoU ile).
- track_peak_vram=True: epoch başına eğitim ve validation tepe VRAM'i history'ye yazılır.
- reset_selection_state=True (yalnızca init_checkpoint ile): eğitimden önce validation ölçülür, scheduler best bu
  ölçüme ayarlanır, koşunun best_miou'su bağımsız başlar (bkz. reset_selection_state). Resume'da tekrar uygulanmaz.
- save_final_epoch_snapshot=True: max_epochs checkpoint'i ayrıca epoch_XXX_model.pth olarak saklanır.
"""

import json
import os
import random
import time
from collections import OrderedDict
from dataclasses import MISSING, asdict, dataclass, field, fields
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Sampler

from . import config
from .data import (
    assert_not_test_split,
    image_paths,
    image_to_tensor,
    mask_to_tensor,
    resize_image,
    resize_mask,
    scaled_size,
    site_of_path,
)
from .evaluation import evaluate_method, save_evaluation, site_metrics
from .inference import InferenceMethod
from .losses import combined_loss
from .model import (
    ASPP_PREFIX,
    ARCHITECTURES,
    NORMALIZATIONS,
    aspp_diagnostics,
    build_model,
    count_parameters,
    split_new_parameters,
)
from .sampling import AGGREGATIONS as RFS_AGGREGATIONS
from .sampling import (
    RepeatFactorCropSampler,
    compute_class_presence,
    decode_crop_index,
    factor_fingerprint,
    repeat_factors,
)

SAMPLERS = ("grouped", "rfs")

_AMP_DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16, "none": None}


# ---------------------------------------------------------------------------
# Konfigürasyon
# ---------------------------------------------------------------------------

@dataclass
class TrainingConfig:
    """Bir eğitim deneyinin tüm ayarları (JSON'dan okunur, checkpoint'e kaydedilir)."""

    experiment_name: str
    checkpoint_dir: str
    output_dir: str
    image_scale: float = 1.0
    crop_size: int = config.CROP_SIZE
    batch_size: int = 1
    max_epochs: int = 100
    # Sanal epoch: veri üzerinden kaç geçiş bir epoch sayılır (1 = klasik epoch).
    passes_per_epoch: int = 1
    # Sanal epoch başına beklenen optimizer adımı (0 = kontrol yok). Uyuşmazsa eğitim durur.
    expected_steps_per_epoch: int = 0
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    ce_weight: float = 0.5
    dice_weight: float = 0.5
    scheduler_factor: float = 0.5
    scheduler_patience: int = 5
    min_lr: float = 1e-6
    early_stopping_patience: int = 15
    seed: int = config.SEED
    num_workers: int = 0
    cache_images: int = 2
    amp_dtype: str = "float16"
    train_split: str = "train"
    validation_split: str = "validation"
    # Hafif geometrik augmentation: rastgele yatay crop kayması + yatay flip
    # (yalnızca 1 satır x 2 crop düzeninde; bkz. light_geo_crop_plan).
    augmentation: bool = False
    # Bu altyapıda uygulanmayan seçenekler; True verilirse konfigürasyon reddedilir.
    class_weights: bool = False
    pretrained: bool = False
    log_every: int = 1000
    validation_method: dict = field(default_factory=dict)
    notes: str = ""
    # Eğitimin başlayacağı checkpoint (yalnızca okunur). Boş = model sıfırdan başlar.
    init_checkpoint: str = ""
    # True: her epoch sonunda validation loss da hesaplanır (yalnızca izleme; model seçimi mIoU ile).
    track_validation_loss: bool = False
    # Model mimarisi: "unet" (GroupNorm U-Net) veya "unet_aspp" (bottleneck'te Residual ASPP).
    architecture: str = "unet"
    # 18. deney: eğitim sampler'ı. "grouped" (varsayılan, önceki davranış) veya "rfs"
    # (Repeat Factor Sampling, sampling.py). rfs_* alanları yalnızca sampler="rfs" iken kullanılır.
    sampler: str = "grouped"
    rfs_threshold: float = 0.1
    rfs_aggregation: str = "max"
    rfs_max_repeat: float = 4.0
    rfs_min_pixels: int = 1
    # 19. deney: "gn" (varsayılan, önceki model) veya "ibn" (enc1 ilk normunda shallow IBN).
    normalization: str = "gn"
    # 19. deney izleme bayrakları (eğitimi etkilemez): site bazlı mIoU ve epoch başına tepe VRAM.
    site_metrics: bool = False
    track_peak_vram: bool = False
    # 19. deney: init_checkpoint'ten başlarken model seçim durumunu koşuya özel başlatır. Eğitimden önce
    # validation ölçülür; ReduceLROnPlateau'nun best'i bu ölçüme ayarlanır (patience/factor/min_lr aynı),
    # koşunun best_miou'su bağımsız başlar (ilk epoch da best olarak kaydedilebilir). Bkz. reset_selection_state.
    reset_selection_state: bool = False
    # True: max_epochs'taki checkpoint ayrıca epoch_XXX_model.pth olarak saklanır (latest her epoch yazılır).
    save_final_epoch_snapshot: bool = False
    # 20. deney: crop başına ölçek ~ U(scale_jitter_min, scale_jitter_max) (bkz. scale_jitter_crop_plan).
    # Flip ve göreli yatay konum light_geo planıyla aynıdır; image_scale yalnızca validation ölçeğini belirler.
    scale_jitter: bool = False
    scale_jitter_min: float = 0.375
    scale_jitter_max: float = 0.75

    # --- yollar -----------------------------------------------------------
    @staticmethod
    def _resolve(path):
        path = Path(path)
        return path if path.is_absolute() else (config.PROJECT_ROOT / path)

    @property
    def checkpoint_path(self):
        return self._resolve(self.checkpoint_dir).resolve()

    @property
    def output_path(self):
        return self._resolve(self.output_dir).resolve()

    @property
    def best_checkpoint_file(self):
        return self.checkpoint_path / "best_model.pth"

    @property
    def latest_checkpoint_file(self):
        return self.checkpoint_path / "latest_model.pth"

    @property
    def history_file(self):
        return self.output_path / "training_history.csv"

    @property
    def init_checkpoint_path(self):
        return self._resolve(self.init_checkpoint).resolve() if self.init_checkpoint else None

    # --- türetilmiş nesneler ---------------------------------------------
    @property
    def torch_amp_dtype(self):
        return _AMP_DTYPES[self.amp_dtype]

    def build_validation_method(self):
        return InferenceMethod(**self.validation_method)

    # --- doğrulama --------------------------------------------------------
    def validate(self):
        """Deney disiplinini bozacak ayarları reddeder."""
        if self.train_split != "train":
            raise ValueError(f"train_split yalnızca 'train' olabilir: {self.train_split}")
        if self.validation_split != "validation":
            raise ValueError(f"validation_split yalnızca 'validation' olabilir: {self.validation_split}")
        if not self.image_scale > 0:
            raise ValueError("image_scale pozitif olmalı.")
        if self.crop_size % config.SIZE_DIVISOR:
            raise ValueError(f"crop_size {config.SIZE_DIVISOR}'nın katı olmalı.")
        if self.amp_dtype not in _AMP_DTYPES:
            raise ValueError(f"amp_dtype şunlardan biri olmalı: {sorted(_AMP_DTYPES)}")
        if int(self.passes_per_epoch) < 1:
            raise ValueError("passes_per_epoch en az 1 olmalı.")
        if int(self.expected_steps_per_epoch) < 0:
            raise ValueError("expected_steps_per_epoch negatif olamaz.")
        for flag in ("class_weights", "pretrained"):
            if getattr(self, flag):
                raise NotImplementedError(f"{flag}=True bu eğitim altyapısında desteklenmiyor.")
        if self.architecture not in ARCHITECTURES:
            raise ValueError(f"architecture şunlardan biri olmalı: {sorted(ARCHITECTURES)}")
        if self.normalization not in NORMALIZATIONS:
            raise ValueError(f"normalization şunlardan biri olmalı: {NORMALIZATIONS}")
        if self.reset_selection_state and not self.init_checkpoint:
            raise ValueError("reset_selection_state yalnızca init_checkpoint ile kullanılabilir.")
        if self.sampler not in SAMPLERS:
            raise ValueError(f"sampler şunlardan biri olmalı: {SAMPLERS}")
        if self.sampler == "rfs":
            if not self.augmentation:
                raise ValueError("sampler='rfs' augmentation=True gerektirir (tekrarlar farklı crop/flip almalı).")
            if not 0 < float(self.rfs_threshold) <= 1:
                raise ValueError("rfs_threshold (0, 1] aralığında olmalı.")
            if self.rfs_aggregation not in RFS_AGGREGATIONS:
                raise ValueError(f"rfs_aggregation şunlardan biri olmalı: {RFS_AGGREGATIONS}")
            if not float(self.rfs_max_repeat) >= 1:
                raise ValueError("rfs_max_repeat en az 1 olmalı.")
            if int(self.rfs_min_pixels) < 1:
                raise ValueError("rfs_min_pixels en az 1 olmalı.")
        if self.scale_jitter:
            if not self.augmentation:
                raise ValueError("scale_jitter=True augmentation=True gerektirir (flip/konum planı light_geo'dan gelir).")
            if self.sampler != "grouped":
                raise ValueError("scale_jitter yalnızca sampler='grouped' ile desteklenir.")
            if not 0 < float(self.scale_jitter_min) <= float(self.scale_jitter_max):
                raise ValueError("0 < scale_jitter_min <= scale_jitter_max olmalı.")
        if not self.validation_method:
            raise ValueError("validation_method tanımlanmalı.")
        method = self.build_validation_method()
        if method.mode != "sliding":
            raise ValueError("Model seçimi yalnızca sliding-window validation mIoU ile yapılır "
                             f"(validation_method.mode='{method.mode}').")
        if abs(method.input_scale - self.image_scale) > 1e-12:
            raise ValueError("Validation input_scale ile eğitim image_scale aynı olmalı "
                             f"({method.input_scale} != {self.image_scale}).")

        for path in (self.checkpoint_path, self.output_path):
            for protected in config.PROTECTED_DIRS:
                protected = protected.resolve()
                if path == protected or protected in path.parents:
                    raise PermissionError(f"Korunan klasöre yazılamaz: {path} ({protected})")
        if self.checkpoint_path == self.output_path:
            raise ValueError("checkpoint_dir ve output_dir farklı klasörler olmalı.")
        # Başlangıç checkpoint'inin bulunduğu klasöre (ör. önceki deney) asla yazılmaz.
        if self.init_checkpoint and self.init_checkpoint_path.parent in (self.checkpoint_path, self.output_path):
            raise ValueError(f"Yeni deney, başlangıç checkpoint'inin klasörüne yazamaz: {self.init_checkpoint_path.parent}")
        return self

    # --- okuma / yazma ----------------------------------------------------
    @classmethod
    def from_json(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        known = set(cls.__dataclass_fields__)
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"Konfigürasyonda bilinmeyen alanlar: {sorted(unknown)}")
        return cls(**data).validate()

    def to_dict(self):
        return asdict(self)

    def save_json(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Dataset ve sampler
# ---------------------------------------------------------------------------

def crop_boxes(image_size, crop_size):
    """(genişlik, yükseklik) boyutundaki görüntü için örtüşmesiz crop kutuları.

    Sıra: satır satır, soldan sağa (12. notebook'taki crop indeksleriyle aynı).
    Boyut crop'a tam bölünmüyorsa hata verir; böylece her piksel tam bir kez kapsanır.
    """
    width, height = image_size
    if width % crop_size or height % crop_size:
        raise ValueError(f"Görüntü {image_size} crop boyutuna ({crop_size}) tam bölünmüyor.")
    return [
        (left, top, left + crop_size, top + crop_size)
        for top in range(0, height, crop_size)
        for left in range(0, width, crop_size)
    ]


HFLIP_PROBABILITY = 0.5


def grid_pass_for_image(seed, epoch, image_index, passes_per_epoch):
    """Görüntünün bu sanal epoch'ta sabit ızgarayla (tam kapsama) kırpılacağı geçiş.

    Her görüntü her sanal epoch'ta tam olarak bir geçişte ızgara kullanır; böylece
    kenar şeritleri dahil her piksel sanal epoch başına en az bir kez görülür.
    Hangi geçişin seçileceği görüntüden görüntüye rastgeledir.
    """
    rng = random.Random(f"grid-{seed}-{epoch}-{image_index}")
    return rng.randrange(passes_per_epoch)


def light_geo_crop_plan(seed, epoch, pass_index, passes_per_epoch, image_index, image_width, crop_size,
                        occurrence=0):
    """Bir görüntünün 2 crop'u için [(sol_kenar_A, flip_A), (sol_kenar_B, flip_B)] döndürür.

    Örnek: genişlik 1024, crop 512 -> en büyük sol kenar 512, orta nokta 256.
    - Izgara geçişi: A = 0, B = 512 (görüntünün tamamı kapsanır).
    - Diğer geçişler: A ~ U[0, 256], B ~ U[256, 512] (tamsayı, uçlar dahil).
      A en az [256, 512], B en az [512, 768] aralığını kapsar; orta bölge her geçişte görülür.
    - Her crop bağımsız olarak 0.5 olasılıkla yatay çevrilir.
    Sonuç yalnızca (seed, epoch, geçiş, görüntü) değerlerine bağlıdır; global RNG'yi kullanmaz,
    bu yüzden resume sonrası ve aynı görüntünün iki crop'u için aynı plan üretilir.

    occurrence (18. deney, RFS): aynı geçişte aynı görüntünün kaçıncı çekimi. 0 iken plan önceki
    davranışla birebir aynıdır. >0 iken tohum occurrence'ı da içerir (farklı crop/flip) ve ızgara
    kullanılmaz; ızgara geçişi yalnızca ilk çekime aittir.
    """
    key = f"crop-{seed}-{global_pass_index(epoch, pass_index, passes_per_epoch)}-{image_index}"
    if occurrence:
        key += f"-occ{int(occurrence)}"
    rng = random.Random(key)
    max_left = image_width - crop_size
    middle = max_left // 2

    if not occurrence and pass_index == grid_pass_for_image(seed, epoch, image_index, passes_per_epoch):
        lefts = [0, max_left]
    else:
        lefts = [rng.randint(0, middle), rng.randint(middle, max_left)]

    return [(left, rng.random() < HFLIP_PROBABILITY) for left in lefts]


def scale_jitter_crop_plan(seed, epoch, pass_index, passes_per_epoch, image_index, original_size, crop_size,
                           scale_min, scale_max, occurrence=0):
    """20. deney: bir görüntünün 2 crop'u için ölçekli crop planı (yalnızca ölçek, kontrol planından farklıdır).

    Her crop için sözlük: scale, scaled_size (Ws, Hs), left, top, flip.
    - Flip ve göreli yatay konum, aynı (seed, epoch, geçiş, görüntü) için light_geo_crop_plan'dan alınır:
      left = round(left_0.5 / max_left_0.5 * max_left_s). Ölçek 0.5 iken plan kontrolle birebir aynıdır;
      ızgara geçişinde sol kenarlar 0 ve max_left olur.
    - Ölçek, crop başına ayrı bir RNG'den U(scale_min, scale_max); Ws = round(W*s), Hs = round(H*s).
    - Dikey konum: Hs > crop ise aynı RNG'den top ~ U{0..Hs-crop}; Hs <= crop ise top = 0 (alttan doldurulur).
    """
    width, height = original_size
    half_width = width // 2
    control = light_geo_crop_plan(seed, epoch, pass_index, passes_per_epoch, image_index, half_width, crop_size,
                                  occurrence=occurrence)
    control_max_left = half_width - crop_size
    plan = []
    for crop_index, (control_left, flip) in enumerate(control):
        key = f"scale-{seed}-{global_pass_index(epoch, pass_index, passes_per_epoch)}-{image_index}-{crop_index}"
        if occurrence:
            key += f"-occ{int(occurrence)}"
        rng = random.Random(key)
        scale = float(scale_min) if scale_min == scale_max else rng.uniform(float(scale_min), float(scale_max))
        scaled = (int(round(width * scale)), int(round(height * scale)))
        max_left = scaled[0] - crop_size
        left = int(round(control_left / control_max_left * max_left)) if control_max_left else 0
        top = rng.randint(0, scaled[1] - crop_size) if scaled[1] > crop_size else 0
        plan.append({"scale": scale, "scaled_size": scaled, "left": left, "top": top, "flip": bool(flip)})
    return plan


class ScaledCropDataset(Dataset):
    """Görüntüyü `image_scale` ile yeniden boyutlandırıp crop'lar üretir.

    - Görüntü: bilinear (data.resize_image), maske: nearest-neighbor (data.resize_mask).
    - Maske önce ham fine ID'lerle küçültülür, sonra LUT ile 0..39'a dönüştürülür.
    - image_scale=1.0: 12. notebook'taki ReefSegCropDataset ile aynı (8 crop/görüntü).
    - image_scale=0.5: 1024x2048 -> 512x1024, 2 crop/görüntü.
    - augment=False (varsayılan): sabit ızgara crop'ları, önceki davranışla birebir aynı.
    - augment=True: crop koordinatları ve flip `light_geo_crop_plan` ile her geçişte yeniden
      belirlenir. Yalnızca 1 satır x 2 crop düzeninde (half-res) desteklenir.
    """

    def __init__(self, hf_split, mapping, crop_size=config.CROP_SIZE, image_scale=1.0, cache_images=2,
                 augment=False, seed=config.SEED, passes_per_epoch=1, scale_jitter=None):
        self.hf_split = hf_split
        self.mapping = mapping
        self.crop_size = int(crop_size)
        self.image_scale = float(image_scale)
        self.cache_images = int(cache_images)
        self.image_cache = OrderedDict()
        # 20. deney: (scale_min, scale_max) verilirse her crop kendi ölçeğiyle orijinal görüntüden üretilir.
        self.scale_jitter = None if scale_jitter is None else (float(scale_jitter[0]), float(scale_jitter[1]))

        first = hf_split[0]
        self.original_size = first["image"].size  # (genişlik, yükseklik)
        self.scaled_size = scaled_size(self.original_size, self.image_scale)
        self.boxes = crop_boxes(self.scaled_size, self.crop_size)
        self.crops_per_image = len(self.boxes)

        self.augment = bool(augment)
        self.seed = int(seed)
        self.passes_per_epoch = int(passes_per_epoch)
        self.epoch, self.pass_index = 1, 0  # eğitim döngüsü set_pass ile günceller
        if self.augment and not (self.crops_per_image == 2 and self.scaled_size[1] == self.crop_size):
            raise ValueError(f"Augmentation yalnızca 1 satır x 2 crop düzeninde desteklenir; "
                             f"ölçekli boyut {self.scaled_size}, crop {self.crop_size}.")
        if self.scale_jitter is not None:
            smin, smax = self.scale_jitter
            if not self.augment:
                raise ValueError("scale_jitter augmentation=True gerektirir.")
            if not 0 < smin <= smax:
                raise ValueError(f"Geçersiz ölçek aralığı: {self.scale_jitter}")
            if round(self.original_size[0] * smin) < self.crop_size:
                raise ValueError(f"En küçük ölçekte ({smin}) genişlik crop boyutundan küçük; yatay crop sığmaz.")

    def set_pass(self, epoch, pass_index):
        """Geçerli (sanal epoch, geçiş) çiftini kaydeder; crop planı buna göre üretilir."""
        self.epoch, self.pass_index = int(epoch), int(pass_index)

    def crop_plan(self, image_index, occurrence=0):
        """Geçerli geçişte bu görüntünün iki crop'u için [(sol_kenar, flip), ...].

        scale_jitter verilmişse scale_jitter_crop_plan sözlükleri döner.
        """
        if self.scale_jitter is not None:
            return scale_jitter_crop_plan(self.seed, self.epoch, self.pass_index, self.passes_per_epoch, image_index,
                                          self.original_size, self.crop_size, *self.scale_jitter,
                                          occurrence=occurrence)
        return light_geo_crop_plan(self.seed, self.epoch, self.pass_index, self.passes_per_epoch,
                                   image_index, self.scaled_size[0], self.crop_size, occurrence=occurrence)

    def __len__(self):
        return len(self.hf_split) * self.crops_per_image

    def load_scaled_pair(self, image_index):
        """Ölçeklenmiş (PIL görüntü, PIL ham maske) çiftini döndürür (küçük LRU önbellekli)."""
        if image_index in self.image_cache:
            self.image_cache.move_to_end(image_index)
            return self.image_cache[image_index]

        sample = self.hf_split[int(image_index)]
        image = sample["image"].convert("RGB")
        mask = sample["label"]
        if image.size != self.original_size or mask.size != self.original_size:
            raise ValueError(f"Görüntü {image_index} boyutu beklenenden farklı: {image.size}, {mask.size}")
        if self.image_scale != 1.0:
            image = resize_image(image, self.scaled_size)
            mask = resize_mask(mask, self.scaled_size)

        self.image_cache[image_index] = (image, mask)
        while len(self.image_cache) > self.cache_images:
            self.image_cache.popitem(last=False)
        return image, mask

    def load_original_pair(self, image_index):
        """Orijinal çözünürlüklü (PIL RGB görüntü, PIL ham maske) çifti (scale-jitter; küçük LRU önbellekli)."""
        key = ("original", int(image_index))
        if key in self.image_cache:
            self.image_cache.move_to_end(key)
            return self.image_cache[key]
        sample = self.hf_split[int(image_index)]
        image = sample["image"].convert("RGB")
        mask = sample["label"]
        if image.size != self.original_size or mask.size != self.original_size:
            raise ValueError(f"Görüntü {image_index} boyutu beklenenden farklı: {image.size}, {mask.size}")
        if mask.mode not in {"L", "P", "I", "I;16"}:
            raise ValueError(f"Beklenmeyen maske modu: {mask.mode}")
        self.image_cache[key] = (image, mask)
        while len(self.image_cache) > self.cache_images:
            self.image_cache.popitem(last=False)
        return image, mask

    def _scale_jitter_item(self, image_index, crop_index, occurrence):
        """Ölçekli crop: tüm görüntüyü (Ws, Hs) boyutuna getirip (left, top) noktasından kırpmakla eşdeğer.

        Görüntü: PIL `resize(box=...)` bilinear (antialias); filtre ağırlıkları tam görüntüye göre hesaplanır,
        kaynak kutusu ölçekli koordinatların orijinal karşılığıdır (tam yeniden boyutlandırma + kırpmadan farkı
        sabit noktalı yuvarlama kadar, <= 3/255). Maske: tüm maske nearest ile (Ws, Hs), sonra aynı tamsayı
        kutuyla kırpma (ham fine ID'ler, sonra LUT). Hs < crop ise görüntü alttan reflect ile (çıkarımdaki _pad_right_bottom ile aynı),
        maske 0 (void, loss'a girmez) ile doldurulur. Flip görüntü ve maskeye birlikte uygulanır.
        """
        image, mask = self.load_original_pair(image_index)
        crop = self.crop_plan(image_index, occurrence)[crop_index]
        width, height = self.original_size
        ws, hs = crop["scaled_size"]
        ch = min(self.crop_size, hs)
        fx, fy = width / ws, height / hs
        box = (crop["left"] * fx, crop["top"] * fy, (crop["left"] + self.crop_size) * fx, (crop["top"] + ch) * fy)
        image_crop = image.resize((self.crop_size, ch), Image.Resampling.BILINEAR, box=box)
        # Maske: tanımın kendisi (tüm maske nearest ile (Ws, Hs) boyutuna, sonra tamsayı kutuyla kırpma). box ile
        # nearest örnekleme kayan nokta eşitliklerinde komşu kaynak satırını seçebildiği için kullanılmaz.
        mask_crop = resize_mask(mask, (ws, hs)).crop((crop["left"], crop["top"], crop["left"] + self.crop_size,
                                                      crop["top"] + ch))
        image_t = image_to_tensor(image_crop)
        mask_t = mask_to_tensor(mask_crop, self.mapping)
        if ch < self.crop_size:
            pad = self.crop_size - ch
            mode = "reflect" if pad < ch else "constant"
            image_t = torch.nn.functional.pad(image_t.unsqueeze(0), (0, 0, 0, pad), mode=mode).squeeze(0)
            mask_t = torch.nn.functional.pad(mask_t, (0, 0, 0, pad), value=config.IGNORE_INDEX)
        if crop["flip"]:
            image_t = torch.flip(image_t, dims=[-1])
            mask_t = torch.flip(mask_t, dims=[-1])
        return image_t.contiguous(), mask_t.contiguous()

    def __getitem__(self, idx):
        # occurrence > 0 yalnızca RFS sampler'ından gelir (sampling.encode_crop_index); 0 iken eski indeks.
        image_index, crop_index, occurrence = decode_crop_index(idx, len(self.hf_split), self.crops_per_image)
        if occurrence and not self.augment:
            raise ValueError("Tekrarlanan çekim (occurrence>0) augmentation olmadan aynı crop'u verir.")
        if self.scale_jitter is not None:
            return self._scale_jitter_item(image_index, crop_index, occurrence)
        image, mask = self.load_scaled_pair(image_index)
        if not self.augment:
            box = self.boxes[crop_index]
            return image_to_tensor(image.crop(box)), mask_to_tensor(mask.crop(box), self.mapping)

        # Augmentation: görüntü ve maske AYNI kutuyla kırpılır, gerekirse BİRLİKTE çevrilir.
        left, flip = self.crop_plan(image_index, occurrence)[crop_index]
        box = (left, 0, left + self.crop_size, self.crop_size)  # tek satır: üst kenar her zaman 0
        image_crop, mask_crop = image.crop(box), mask.crop(box)
        if flip:
            # Piksel yeniden örneklenmez, yalnızca sütun sırası ters çevrilir; maske ID'leri değişmez.
            image_crop = image_crop.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            mask_crop = mask_crop.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        return image_to_tensor(image_crop), mask_to_tensor(mask_crop, self.mapping)


class ImageGroupedCropSampler(Sampler):
    """Görüntü sırasını her epoch karıştırır; aynı görüntünün crop'larını art arda verir.

    12. notebook'taki sampler ile aynı: rng = random.Random(seed + epoch).
    """

    def __init__(self, dataset_size, crops_per_image, seed=config.SEED):
        self.dataset_size = int(dataset_size)
        self.crops_per_image = int(crops_per_image)
        self.num_images = self.dataset_size // self.crops_per_image
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        image_indices = list(range(self.num_images))
        rng.shuffle(image_indices)
        for image_index in image_indices:
            crop_indices = list(range(self.crops_per_image))
            rng.shuffle(crop_indices)
            for crop_index in crop_indices:
                yield image_index * self.crops_per_image + crop_index

    def __len__(self):
        return self.dataset_size


def global_pass_index(epoch, pass_index, passes_per_epoch):
    """Sanal epoch (1'den başlar) ve geçiş (0'dan başlar) için sampler'a verilecek tohum ofseti.

    Her (epoch, geçiş) çifti farklı bir değer üretir: 1, 2, 3, ...
    passes_per_epoch=1 iken sonuç `epoch` olur; 12. notebook'taki set_epoch(epoch) ile aynı.
    """
    if not 0 <= pass_index < passes_per_epoch:
        raise ValueError(f"Geçiş indeksi 0..{passes_per_epoch - 1} aralığında olmalı: {pass_index}")
    return (int(epoch) - 1) * int(passes_per_epoch) + int(pass_index) + 1


def virtual_epoch_indices(sampler, epoch, passes_per_epoch):
    """Bir sanal epoch'ta sampler'ın vereceği crop indekslerinin tam listesi (geçiş geçiş).

    Eğitim döngüsüyle aynı tohum kuralını kullanır; testler ve denetim için.
    """
    passes = []
    for pass_index in range(passes_per_epoch):
        sampler.set_epoch(global_pass_index(epoch, pass_index, passes_per_epoch))
        passes.append(list(sampler))
    return passes


def steps_per_virtual_epoch(loader, passes_per_epoch):
    """Sanal epoch başına optimizer adımı = geçiş başına batch sayısı × geçiş sayısı."""
    return len(loader) * int(passes_per_epoch)


def check_steps_per_epoch(cfg, loader):
    """Konfigürasyondaki beklenen adım sayısını eğitim başlamadan doğrular."""
    planned = steps_per_virtual_epoch(loader, cfg.passes_per_epoch)
    expected = int(cfg.expected_steps_per_epoch)
    if expected and planned != expected:
        raise ValueError(f"Sanal epoch adımı beklenenden farklı: {planned} != {expected} "
                         f"({len(loader)} batch × {cfg.passes_per_epoch} geçiş).")
    return planned


def build_rfs_sampler(cfg, train_hf, mapping, crops_per_image):
    """Train maskelerinden sınıf varlığını ve tekrar faktörlerini hesaplayıp RFS sampler'ı kurar.

    Yalnızca `train_hf` okunur (compute_class_presence 'train' dışını reddeder). Hesap için
    kullanılan presence, sınıf faktörleri ve özet, raporlama/resume için sampler'a eklenir.
    """
    # Train boyutu (1790) data.load_split'te zaten doğrulanır.
    presence = compute_class_presence(train_hf, mapping, cfg.image_scale, cfg.rfs_min_pixels)
    r_img, r_cls, freq = repeat_factors(presence, cfg.rfs_threshold, cfg.rfs_aggregation, cfg.rfs_max_repeat)
    sampler = RepeatFactorCropSampler(r_img, crops_per_image, seed=cfg.seed)
    sampler.presence, sampler.class_factors, sampler.class_frequency = presence, r_cls, freq
    sampler.fingerprint = factor_fingerprint(presence, r_img)
    return sampler


def save_rfs_tables(sampler, mapping, output_dir):
    """Eğitimde kullanılan faktör tablolarını deney klasörüne yazar."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"image_index": np.arange(sampler.num_images),
                  "repeat_factor": sampler.repeat_factors,
                  "num_classes_present": sampler.presence.sum(axis=1)}).to_csv(
        output_dir / "rfs_image_repeat_factors.csv", index=False)
    class_ids = np.arange(1, config.NUM_SEMANTIC_CLASSES + 1)
    pd.DataFrame({"class_id": class_ids,
                  "class_name": [mapping.name(c) for c in class_ids],
                  "train_images": sampler.presence.sum(axis=0),
                  "image_frequency": sampler.class_frequency,
                  "class_repeat_factor": sampler.class_factors}).to_csv(
        output_dir / "rfs_class_repeat_factors.csv", index=False)


def build_train_loader(cfg, train_hf, mapping, pin_memory=False):
    """Eğitim dataset'i, sampler ve DataLoader'ı oluşturur."""
    assert_not_test_split(train_hf, role="eğitim")
    scale_jitter = (cfg.scale_jitter_min, cfg.scale_jitter_max) if cfg.scale_jitter else None
    dataset = ScaledCropDataset(train_hf, mapping, cfg.crop_size, cfg.image_scale, cfg.cache_images,
                                augment=cfg.augmentation, seed=cfg.seed, passes_per_epoch=cfg.passes_per_epoch,
                                scale_jitter=scale_jitter)
    if cfg.sampler == "rfs":
        sampler = build_rfs_sampler(cfg, train_hf, mapping, dataset.crops_per_image)
    else:
        sampler = ImageGroupedCropSampler(len(dataset), dataset.crops_per_image, seed=cfg.seed)
    loader = DataLoader(dataset, batch_size=cfg.batch_size, sampler=sampler,
                        num_workers=cfg.num_workers, pin_memory=pin_memory)
    return dataset, sampler, loader


def build_validation_loss_loader(cfg, val_hf, mapping):
    """Validation loss için loader: sabit ızgara crop'ları, augmentation yok, sabit sıra.

    Crop'lar eğitimdekiyle aynı ölçekte (half-res, maske nearest) olduğundan validation
    loss, train loss ile aynı tanıma sahiptir. mIoU ise ayrıca orijinal maskelerle hesaplanır.
    """
    assert_not_test_split(val_hf, role="validation")
    dataset = ScaledCropDataset(val_hf, mapping, cfg.crop_size, cfg.image_scale, cfg.cache_images)
    return DataLoader(dataset, batch_size=1, shuffle=False, num_workers=cfg.num_workers)


# ---------------------------------------------------------------------------
# Yardımcılar
# ---------------------------------------------------------------------------

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_torch_save(state, path):
    """Önce geçici dosyaya yazar, sonra yerine taşır (yarım kalan dosya oluşmaz)."""
    path = Path(path)
    tmp_path = path.with_name(path.name + ".tmp")
    torch.save(state, tmp_path)
    os.replace(tmp_path, path)


def capture_rng_state(include_cuda=False):
    """Python, NumPy, PyTorch CPU (ve istenirse CUDA) RNG durumlarını kaydeder.

    include_cuda yalnızca eğitim CUDA üzerinde çalışırken True olmalıdır; aksi hâlde
    CUDA gereksiz yere başlatılmaz.
    """
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if include_cuda:
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state):
    """capture_rng_state çıktısını geri yükler.

    Checkpoint map_location ile GPU'ya yüklenmiş olsa bile RNG tensörleri CPU'ya taşınır;
    torch.set_rng_state yalnızca CPU ByteTensor kabul eder.
    """
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


# Resume sırasında değişmesi deneyin anlamını bozacak konfigürasyon alanları
_RESUME_IGNORED_FIELDS = {"notes", "log_every", "num_workers", "cache_images"}


def _sampler_fingerprint_state(sampler):
    """RFS sampler'ı için checkpoint'e eklenecek alanlar; diğer sampler'lar için boş."""
    if getattr(sampler, "kind", None) != "rfs":
        return {}
    return {"kind": "rfs", "repeat_factor_sha256": sampler.fingerprint}


def build_checkpoint_state(model, optimizer, scheduler, scaler, cfg, method, progress, include_cuda_rng=False,
                           sampler=None):
    """Checkpoint sözlüğü: model, optimizer, scheduler, scaler, ilerleme, RNG ve sampler durumu."""
    return {
        "epoch": progress["epoch"],
        "data_steps": progress["data_steps"],
        "optimizer_steps": progress["optimizer_steps"],
        "amp_skipped_steps": progress["amp_skipped_steps"],
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "best_miou": progress["best_miou"],
        "best_epoch": progress["best_epoch"],
        "patience_counter": progress["patience_counter"],
        "history": progress["history"],
        "rng_state": capture_rng_state(include_cuda=include_cuda_rng),
        "sampler_state": {
            "seed": cfg.seed,
            "passes_per_epoch": cfg.passes_per_epoch,
            "next_global_pass": global_pass_index(progress["epoch"] + 1, 0, cfg.passes_per_epoch),
            **_sampler_fingerprint_state(sampler),
        },
        "config": cfg.to_dict(),
        "validation_method": method.to_dict(),
        "selection_metric": "validation sliding-window mIoU",
        "torch_version": torch.__version__,
        "test_used": False,
    }


def restore_checkpoint_state(state, model, optimizer, scheduler, scaler, cfg, sampler=None):
    """build_checkpoint_state çıktısını geri yükler ve ilerleme sözlüğünü döndürür.

    Konfigürasyon (ölçek, LR, patience vb.) veya sampler ayarı değişmişse hata verir;
    yarım kalan bir deney farklı ayarlarla sessizce sürdürülemez.
    """
    # Eski checkpoint'lerde sonradan eklenen alanlar yoktur; bunlar varsayılan değerleriyle karşılaştırılır.
    defaults = {f.name: f.default for f in fields(TrainingConfig) if f.default is not MISSING}
    saved_cfg = {k: v for k, v in {**defaults, **state["config"]}.items() if k not in _RESUME_IGNORED_FIELDS}
    current_cfg = {k: v for k, v in cfg.to_dict().items() if k not in _RESUME_IGNORED_FIELDS}
    differing = sorted(k for k in set(saved_cfg) | set(current_cfg) if saved_cfg.get(k) != current_cfg.get(k))
    if differing:
        raise ValueError(f"Checkpoint farklı bir konfigürasyonla üretilmiş: {differing}")

    sampler_state = state["sampler_state"]
    if sampler_state["seed"] != cfg.seed or sampler_state["passes_per_epoch"] != cfg.passes_per_epoch:
        raise ValueError("Sampler ayarları checkpoint ile uyuşmuyor.")
    expected_next = global_pass_index(int(state["epoch"]) + 1, 0, cfg.passes_per_epoch)
    if sampler_state["next_global_pass"] != expected_next:
        raise ValueError("Checkpoint'teki sampler konumu epoch ile tutarsız.")
    current = _sampler_fingerprint_state(sampler)
    saved = {k: sampler_state[k] for k in ("kind", "repeat_factor_sha256") if k in sampler_state}
    if sampler is not None and current != saved:
        raise ValueError("RFS tekrar faktörleri checkpoint'tekiyle uyuşmuyor (train maskeleri veya ayarlar değişmiş).")

    model.load_state_dict(state["model_state_dict"])
    optimizer.load_state_dict(state["optimizer_state_dict"])
    scheduler.load_state_dict(state["scheduler_state_dict"])
    scaler.load_state_dict(state["scaler_state_dict"])
    restore_rng_state(state["rng_state"])

    if optimizer_update_count(optimizer) != int(state["optimizer_steps"]):
        raise ValueError("Checkpoint'teki optimizer_steps, optimizer durumundaki adım sayacıyla uyuşmuyor.")

    return {
        "epoch": int(state["epoch"]),
        "data_steps": int(state["data_steps"]),
        "optimizer_steps": int(state["optimizer_steps"]),
        "amp_skipped_steps": int(state["amp_skipped_steps"]),
        "best_miou": float(state["best_miou"]),
        "best_epoch": int(state["best_epoch"]),
        "patience_counter": int(state["patience_counter"]),
        "history": list(state.get("history", [])),
    }


def build_optimizer(model, cfg):
    """Adam. "unet": tek grup (önceki davranışla aynı). "unet_aspp": [taban, ASPP] iki grup.

    İki grup, E15'in tek gruplu Adam durumunun taban parametrelerine birebir taşınabilmesi
    içindir; iki grubun hiperparametreleri (LR, weight decay, betas) aynıdır.
    """
    base, new = split_new_parameters(model)
    if cfg.architecture == "unet":
        if new:
            raise ValueError("architecture='unet' ama modelde ASPP parametreleri var.")
        return torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    if not new:
        raise ValueError(f"architecture='{cfg.architecture}' ama modelde '{ASPP_PREFIX}*' parametresi yok.")
    return torch.optim.Adam([{"params": base}, {"params": new}], lr=cfg.learning_rate, weight_decay=cfg.weight_decay)


def build_scheduler(optimizer, cfg):
    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=cfg.scheduler_factor, patience=cfg.scheduler_patience, min_lr=cfg.min_lr)


def _load_base_into_aspp(state, model, optimizer, scheduler, cfg):
    """"unet" checkpoint'ini "unet_aspp" modeline/optimizer'ına açıkça taşır.

    Model: eksik anahtarlar tam olarak `aspp.*` olmalı, beklenmeyen anahtar olmamalı; taban
    ağırlıkları birebir kopyalanır, ASPP yeni başlatılmış (projeksiyon sıfır) kalır.
    Optimizer: kayıtlı Adam durumu tek gruptur ve iki gruplu optimizer'a doğrudan yüklenemez.
    Kayıtlı grup 0 (taban, aynı parametre sırası) aynen alınır; grup 1 (ASPP) grup 0'ın
    hiperparametreleriyle eklenir ve durumu boştur (moment yok, step=0: Adam bias düzeltmesi
    bu parametreler için baştan başlar). Sonuç birleşik bir state_dict olarak yüklenir.
    Scheduler: durum (best, kötü epoch sayacı, cooldown) aynen; min_lrs grup sayısına genişletilir.
    """
    missing, unexpected = model.load_state_dict(state["model_state_dict"], strict=False)
    aspp_keys = {k for k in model.state_dict() if k.startswith(ASPP_PREFIX)}
    if unexpected or set(missing) != aspp_keys:
        raise ValueError(f"Taban checkpoint ASPP modeline uymuyor: eksik={sorted(set(missing) - aspp_keys)}, "
                         f"fazla={sorted(unexpected)}, yüklenmemiş ASPP dışı={sorted(aspp_keys - set(missing))}")

    saved = state["optimizer_state_dict"]
    base, new = split_new_parameters(model)
    if len(saved["param_groups"]) != 1 or len(saved["param_groups"][0]["params"]) != len(base):
        raise ValueError("Kayıtlı optimizer durumu, taban parametreleriyle aynı tek gruptan oluşmalı.")
    if len(optimizer.param_groups) != 2 or len(optimizer.param_groups[1]["params"]) != len(new):
        raise ValueError("ASPP optimizer'ı [taban, ASPP] iki grubundan oluşmalı.")
    group0 = saved["param_groups"][0]
    group1 = {**group0, "params": list(range(len(base), len(base) + len(new)))}
    optimizer.load_state_dict({"state": saved["state"], "param_groups": [group0, group1]})

    scheduler.load_state_dict(state["scheduler_state_dict"])
    if scheduler.default_min_lr is not None and scheduler.default_min_lr != cfg.min_lr:
        raise ValueError("Checkpoint'teki scheduler min_lr konfigürasyondan farklı.")
    scheduler.min_lrs = [cfg.min_lr] * len(optimizer.param_groups)
    scheduler._last_lr = [group["lr"] for group in optimizer.param_groups]


def initialize_from_checkpoint(path, model, optimizer, scheduler, scaler, cfg):
    """Yeni bir deneyi önceki bir checkpoint'ten başlatır (resume değil, dosya yalnızca okunur).

    Taşınanlar: model ağırlıkları, Adam durumu (momentlar + adım sayacı), ReduceLROnPlateau
    durumu (en iyi skor, kötü epoch sayacı) ve GradScaler ölçeği. Böylece yeni deney, kontrol
    koşusunun (aynı checkpoint'ten augmentation'sız devam) başladığı durumla birebir aynı yerden
    başlar; iki koşu arasındaki tek fark augmentation olur.
    Dönüş: ilerleme sözlüğü (epoch ve adım sayaçları checkpoint'ten devam eder; history boştur).
    """
    state = torch.load(path, map_location="cpu", weights_only=False)

    # Checkpoint aynı veri düzeniyle (ölçek, crop, geçiş sayısı, tohum) üretilmiş olmalı
    for key in ("image_scale", "crop_size", "passes_per_epoch", "seed"):
        if state["config"].get(key) != getattr(cfg, key):
            raise ValueError(f"Başlangıç checkpoint'inin {key} değeri farklı: "
                             f"{state['config'].get(key)} != {getattr(cfg, key)}")

    # Normalizasyon: aynı tip veya gn -> ibn (parametreler birebir aynı; yalnızca IBN katmanlarındaki
    # normalizasyon istatistikleri değişir). ibn -> gn başlatma reddedilir.
    saved_normalization = state["config"].get("normalization", "gn")
    if saved_normalization != cfg.normalization and (saved_normalization, cfg.normalization) != ("gn", "ibn"):
        raise ValueError(f"'{saved_normalization}' normalizasyonlu checkpoint'ten '{cfg.normalization}' "
                         "başlatılamaz.")

    saved_architecture = state["config"].get("architecture", "unet")
    if saved_architecture == cfg.architecture:
        model.load_state_dict(state["model_state_dict"])  # strict: tüm anahtarlar eşleşmeli
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
    elif (saved_architecture, cfg.architecture) == ("unet", "unet_aspp"):
        _load_base_into_aspp(state, model, optimizer, scheduler, cfg)
    else:
        raise ValueError(f"'{saved_architecture}' checkpoint'inden '{cfg.architecture}' başlatılamaz.")
    scaler.load_state_dict(state["scaler_state_dict"])

    # Yüklenen optimizer/scheduler ayarları konfigürasyonla aynı olmalı (sessiz fark olmasın)
    for group in optimizer.param_groups:
        if group["lr"] != cfg.learning_rate or group["weight_decay"] != cfg.weight_decay:
            raise ValueError(f"Checkpoint LR/WD ({group['lr']}, {group['weight_decay']}) konfigürasyondan farklı "
                             f"({cfg.learning_rate}, {cfg.weight_decay}).")
    if scheduler.patience != cfg.scheduler_patience or scheduler.factor != cfg.scheduler_factor:
        raise ValueError("Checkpoint'teki scheduler ayarları konfigürasyondan farklı.")
    if optimizer_update_count(optimizer) != int(state["optimizer_steps"]):
        raise ValueError("Checkpoint'teki optimizer_steps, Adam'ın adım sayacıyla uyuşmuyor.")

    return {
        "epoch": int(state["epoch"]),
        "data_steps": int(state["data_steps"]),
        "optimizer_steps": int(state["optimizer_steps"]),
        "amp_skipped_steps": int(state["amp_skipped_steps"]),
        "best_miou": float(state["best_miou"]),   # yeni best ancak bu değer geçilirse kaydedilir
        "best_epoch": int(state["best_epoch"]),
        "patience_counter": 0,
        "history": [],                            # yeni deneyin history'si yalnızca yeni epoch'ları içerir
    }


def reset_selection_state(progress, scheduler, start_miou):
    """Devralınan seçim durumunu koşunun kendi başlangıç ölçümüne göre yeniden kurar (19. deney).

    - ReduceLROnPlateau: `best` = eğitimden önce ölçülen validation mIoU; kötü epoch ve cooldown
      sayaçları sıfır. patience, factor, min_lr, threshold ve mevcut LR değişmez.
    - Koşunun best_miou'su -1: ilk validation da best checkpoint olarak kaydedilebilir.
    GN kontrolünde ölçülen başlangıç (0.2378) devralınan değerle aynı olduğundan scheduler davranışı
    değişmez; kural iki kolda da aynıdır, yalnızca IBN'in başlangıç noktası farklıdır.
    """
    start_miou = float(start_miou)
    if not np.isfinite(start_miou):
        raise ValueError(f"Başlangıç mIoU'su sonlu olmalı: {start_miou}")
    scheduler.best = start_miou
    scheduler.num_bad_epochs = 0
    scheduler.cooldown_counter = 0
    progress.update(best_miou=-1.0, best_epoch=0, patience_counter=0)
    return progress


def per_class_table(metrics, class_names):
    num_classes = len(metrics["iou"])
    return pd.DataFrame({
        "class_id": np.arange(1, num_classes + 1),
        "class_name": [class_names[i] for i in range(1, num_classes + 1)],
        "gt_pixels": metrics["gt_pixels"].astype(np.int64),
        "pred_pixels": metrics["pred_pixels"].astype(np.int64),
        "IoU": metrics["iou"],
        "Dice": metrics["dice"],
    })


def _autocast(device, amp_dtype):
    enabled = amp_dtype is not None and device.type == "cuda"
    return torch.autocast(device_type=device.type, dtype=amp_dtype or torch.float16, enabled=enabled)


# ---------------------------------------------------------------------------
# Eğitim ve validation adımları
# ---------------------------------------------------------------------------

def optimizer_update_count(optimizer):
    """Optimizer'ın gerçekten uyguladığı güncelleme sayısı (Adam'ın iç `step` sayacı).

    GradScaler inf/NaN nedeniyle optimizer.step'i atladığında bu sayaç artmaz; bu yüzden
    yalnızca başarılı güncellemeleri sayar. Tüm parametreler her adımda birlikte
    güncellendiğinden ilk parametrenin sayacı yeterlidir. İlk başarılı adımdan önce 0'dır.
    """
    first_param = optimizer.param_groups[0]["params"][0]
    step = optimizer.state.get(first_param, {}).get("step", 0)
    return int(step.item()) if torch.is_tensor(step) else int(step)


def verify_pass_order(sampler):
    """Geçişin sırası her crop'u tam bir kez içermeli (ucuz: yalnızca indeks listesi)."""
    order = list(sampler)
    if len(order) != len(sampler) or sorted(order) != list(range(len(sampler))):
        raise RuntimeError("Sampler geçişi her crop'u tam bir kez içermiyor.")
    return order


def train_one_epoch(model, loader, sampler, optimizer, scaler, cfg, device, epoch):
    """Bir sanal epoch eğitim: `passes_per_epoch` veri geçişi, her geçiş farklı sampler tohumu.

    Sayaçlar:
    - `epoch_steps`: işlenen batch (veri adımı) sayısı. Her crop geçiş başına tam 1 kez
      görüldüğü için sabittir ve `expected_steps_per_epoch` (14.320) ile birebir eşleşmelidir.
    - `optimizer_updates`: yalnızca başarılı optimizer güncellemeleri, Adam'ın iç sayacından.
    - `amp_skipped_steps`: fp16 GradScaler'ın inf/NaN nedeniyle atladığı adımlar.
    Sanal epoch sonunda `optimizer_updates + amp_skipped_steps == epoch_steps` doğrulanır.
    """
    model.train()
    amp_dtype = cfg.torch_amp_dtype
    passes = int(cfg.passes_per_epoch)
    expected_steps = steps_per_virtual_epoch(loader, passes)

    loss_sum = ce_sum = dice_sum = 0.0
    step_count = 0
    skipped_steps = 0
    pass_steps = []
    updates_before = optimizer_update_count(optimizer)
    start = time.time()

    for pass_index in range(passes):
        sampler.set_epoch(global_pass_index(epoch, pass_index, passes))
        if hasattr(sampler, "verify_pass"):
            sampler.verify_pass()          # RFS: N çekim, her çekim tüm crop'larıyla
        else:
            verify_pass_order(sampler)
        # Augmentation'lı dataset crop koordinatlarını (sanal epoch, geçiş) çiftinden üretir.
        if hasattr(loader.dataset, "set_pass"):
            loader.dataset.set_pass(epoch, pass_index)
        steps_in_pass = 0

        for images, masks in loader:
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with _autocast(device, amp_dtype):
                logits = model(images)
            loss, ce, dice = combined_loss(logits, masks, cfg.ce_weight, cfg.dice_weight)

            scale_before = scaler.get_scale() if scaler.is_enabled() else None
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if scale_before is not None and scaler.get_scale() < scale_before:
                skipped_steps += 1  # GradScaler inf/NaN gördü: ölçeği düşürdü, optimizer.step atlandı

            loss_sum += float(loss.detach().item())
            ce_sum += float(ce.item())
            dice_sum += float(dice.item())
            step_count += 1
            steps_in_pass += 1

            if cfg.log_every and step_count % cfg.log_every == 0:
                print(f"  Adım {step_count:,}/{expected_steps:,} (geçiş {pass_index + 1}/{passes}) "
                      f"| loss {loss.item():.4f}")

        if steps_in_pass != len(loader):
            raise RuntimeError(f"Sanal epoch {epoch}, geçiş {pass_index + 1}: {steps_in_pass} batch, "
                               f"{len(loader)} bekleniyordu.")
        pass_steps.append(steps_in_pass)

    if step_count != expected_steps:
        raise RuntimeError(f"Sanal epoch {epoch}: {step_count} veri adımı, {expected_steps} bekleniyordu.")
    if cfg.expected_steps_per_epoch and step_count != int(cfg.expected_steps_per_epoch):
        raise RuntimeError(f"Sanal epoch {epoch}: {step_count} != expected_steps_per_epoch "
                           f"{cfg.expected_steps_per_epoch}.")

    updates = optimizer_update_count(optimizer) - updates_before
    if updates + skipped_steps != step_count:
        raise RuntimeError(f"Sanal epoch {epoch}: başarılı güncelleme ({updates}) + AMP atlanan "
                           f"({skipped_steps}) != veri adımı ({step_count}).")
    if updates == 0:
        raise RuntimeError(f"Sanal epoch {epoch}: hiçbir optimizer güncellemesi başarılı olmadı (inf/NaN).")
    if skipped_steps:
        print(f"  Uyarı: AMP {skipped_steps} adımı inf/NaN nedeniyle atladı "
              f"({updates:,} başarılı güncelleme / {step_count:,} veri adımı).")

    return {
        "train_loss": loss_sum / max(step_count, 1),
        "train_ce": ce_sum / max(step_count, 1),
        "train_dice": dice_sum / max(step_count, 1),
        "train_minutes": (time.time() - start) / 60.0,
        "epoch_steps": step_count,
        "optimizer_updates": updates,
        "passes": passes,
        "steps_per_pass": "/".join(str(s) for s in pass_steps),
        "amp_skipped_steps": skipped_steps,
    }


@torch.inference_mode()
def compute_validation_loss(model, loader, device, amp_dtype, ce_weight, dice_weight):
    """Validation crop'larında eğitimle aynı 0.5 CE + 0.5 Dice loss (crop başına ortalama).

    Model eval() modunda, gradyan hesaplanmadan çalışır. ID 0 pikselleri losses.py içinde
    hem CE'den hem Dice'tan çıkarılır. Yalnızca izleme metriğidir; model seçimi mIoU iledir.
    """
    model.eval()
    loss_sum = ce_sum = dice_sum = 0.0
    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        with _autocast(device, amp_dtype):
            logits = model(images)
        loss, ce, dice = combined_loss(logits, masks, ce_weight, dice_weight)
        loss_sum += float(loss.item())
        ce_sum += float(ce.item())
        dice_sum += float(dice.item())
    count = max(len(loader), 1)
    return {"val_loss": loss_sum / count, "val_ce": ce_sum / count, "val_dice": dice_sum / count}


def validate(model, val_hf, mapping, method, device, amp_dtype):
    """Orijinal çözünürlüklü maskelerle validation (evaluation.evaluate_method)."""
    assert_not_test_split(val_hf, role="validation")
    result = evaluate_method(model, val_hf, mapping, method, device, amp_dtype, progress_every=0)
    return result


# ---------------------------------------------------------------------------
# Ana eğitim fonksiyonu
# ---------------------------------------------------------------------------

def run_training(cfg, train_hf, val_hf, mapping, device, resume=False, model=None):
    """Konfigürasyondaki deneyi eğitir. Notebook'ta yalnızca açık onayla çağrılmalıdır.

    - resume=False iken hedef klasörde checkpoint varsa hata verir (üzerine yazmaz).
    - resume=True iken latest checkpoint'ten tüm durumu geri yükler: model, optimizer,
      scheduler, GradScaler, early stopping sayacı, en iyi mIoU, kümülatif adım sayısı,
      RNG durumları ve sampler konumu. Checkpoint'ler sanal epoch sonunda yazıldığı için
      yarıda kesilen bir sanal epoch baştan (aynı sampler sırasıyla) tekrarlanır.
    - En iyi checkpoint yalnızca validation sliding-window mIoU'daki kesin artışla seçilir.
    """
    cfg.validate()
    device = torch.device(device)
    assert_not_test_split(train_hf, role="eğitim")
    assert_not_test_split(val_hf, role="validation")
    method = cfg.build_validation_method()
    amp_dtype = cfg.torch_amp_dtype

    cfg.checkpoint_path.mkdir(parents=True, exist_ok=True)
    cfg.output_path.mkdir(parents=True, exist_ok=True)
    existing = [p for p in (cfg.best_checkpoint_file, cfg.latest_checkpoint_file) if p.exists()]
    if existing and not resume:
        raise FileExistsError(f"Hedef klasörde checkpoint var: {existing}. "
                              "Devam etmek için resume=True kullan veya yeni bir klasör seç.")

    set_seed(cfg.seed)
    if model is None:
        model = build_model(cfg.architecture, num_classes=config.NUM_CLASSES, normalization=cfg.normalization)
    model.to(device)
    print(f"Model: {cfg.architecture} | normalizasyon {cfg.normalization} | {count_parameters(model):,} parametre")

    # Site metrikleri: validation siteleri dataset indeks sırasıyla; "görülen" = train'de de bulunan site
    val_sites = train_sites = None
    if cfg.site_metrics:
        val_sites = [site_of_path(p) for p in image_paths(val_hf)]
        train_sites = {site_of_path(p) for p in image_paths(train_hf)}
        counts = pd.Series(val_sites).value_counts().to_dict()
        print(f"Validation siteleri: {counts} | train'de olmayan: "
              f"{sorted(set(val_sites) - train_sites)}")
    track_vram = cfg.track_peak_vram and device.type == "cuda"

    _, sampler, loader = build_train_loader(cfg, train_hf, mapping, pin_memory=device.type == "cuda")
    planned_steps = check_steps_per_epoch(cfg, loader)
    print(f"Sanal epoch: {cfg.passes_per_epoch} geçiş × {len(loader):,} adım = {planned_steps:,} optimizer adımı")

    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16))
    include_cuda_rng = device.type == "cuda"

    progress = {"epoch": 0, "data_steps": 0, "optimizer_steps": 0, "amp_skipped_steps": 0,
                "best_miou": -1.0, "best_epoch": 0, "patience_counter": 0, "history": []}

    if resume:
        if not cfg.latest_checkpoint_file.is_file():
            raise FileNotFoundError(f"Resume checkpoint bulunamadı: {cfg.latest_checkpoint_file}")
        state = torch.load(cfg.latest_checkpoint_file, map_location=device, weights_only=False)
        progress = restore_checkpoint_state(state, model, optimizer, scheduler, scaler, cfg, sampler=sampler)
        del state
        if progress["patience_counter"] >= cfg.early_stopping_patience:
            print("Checkpoint early stopping ile bitmiş bir eğitime ait; devam edilecek epoch yok.")
        print(f"Resume: epoch {progress['epoch'] + 1}, veri adımı {progress['data_steps']:,}, "
              f"başarılı güncelleme {progress['optimizer_steps']:,}, "
              f"best mIoU {progress['best_miou']:.4f} (epoch {progress['best_epoch']}), "
              f"early stop {progress['patience_counter']}/{cfg.early_stopping_patience}")
    elif cfg.init_checkpoint:
        # Yeni deney: önceki checkpoint'ten başla (dosya yalnızca okunur, kendi klasörüne yazılmaz)
        progress = initialize_from_checkpoint(cfg.init_checkpoint_path, model, optimizer, scheduler, scaler, cfg)
        print(f"Başlangıç checkpoint'i: {cfg.init_checkpoint_path} (epoch {progress['epoch']}, "
              f"best mIoU {progress['best_miou']:.4f}, LR {optimizer.param_groups[0]['lr']:.2e})")
        if cfg.reset_selection_state:
            # Eğitimden önce validation; RNG durumu korunur, böylece eğitim bayraksız koşuyla aynı kalır.
            inherited = {"inherited_best_miou": progress["best_miou"], "inherited_best_epoch": progress["best_epoch"],
                         "inherited_scheduler_best": float(scheduler.best),
                         "inherited_scheduler_bad_epochs": int(scheduler.num_bad_epochs)}
            rng_state = capture_rng_state(include_cuda=include_cuda_rng)
            start = validate(model, val_hf, mapping, method, device, amp_dtype)
            restore_rng_state(rng_state)
            start_info = {"epoch": progress["epoch"], "mIoU": start.metrics["mIoU"],
                          "mean_dice": start.metrics["mean_dice"], "pixel_accuracy": start.metrics["pixel_accuracy"],
                          **inherited}
            if cfg.site_metrics:
                start_info.update(site_metrics(start.per_image_confusion, start.image_indices, val_sites, train_sites))
            save_evaluation(start, cfg.output_path / "initial_validation")
            with open(cfg.output_path / "initial_validation.json", "w", encoding="utf-8") as f:
                json.dump(start_info, f, indent=2, ensure_ascii=False)
            reset_selection_state(progress, scheduler, start.metrics["mIoU"])
            print(f"Seçim durumu koşuya özel başlatıldı: başlangıç mIoU {start.metrics['mIoU']:.4f} "
                  f"(devralınan best {inherited['inherited_best_miou']:.4f}) -> scheduler best "
                  f"{scheduler.best:.4f}, koşu best'i bağımsız.")

    cfg.save_json(cfg.output_path / "config_used.json")
    if getattr(sampler, "kind", None) == "rfs":
        save_rfs_tables(sampler, mapping, cfg.output_path)
    best_validation_dir = cfg.output_path / "best_validation"
    history = progress["history"]
    val_loss_loader = build_validation_loss_loader(cfg, val_hf, mapping) if cfg.track_validation_loss else None

    for epoch in range(progress["epoch"] + 1, cfg.max_epochs + 1):
        if progress["patience_counter"] >= cfg.early_stopping_patience:
            break
        epoch_start = time.time()
        print(f"\n{'=' * 18} Sanal epoch {epoch}/{cfg.max_epochs} {'=' * 18}")

        vram = {}
        if track_vram:
            torch.cuda.reset_peak_memory_stats(device)
        train_metrics = train_one_epoch(model, loader, sampler, optimizer, scaler, cfg, device, epoch)
        if track_vram:
            vram["peak_train_vram_mb"] = torch.cuda.max_memory_allocated(device) / 1024 ** 2
            vram["peak_train_reserved_mb"] = torch.cuda.max_memory_reserved(device) / 1024 ** 2
            torch.cuda.reset_peak_memory_stats(device)
        progress["data_steps"] += train_metrics["epoch_steps"]
        progress["optimizer_steps"] += train_metrics["optimizer_updates"]
        progress["amp_skipped_steps"] += train_metrics["amp_skipped_steps"]
        if progress["data_steps"] != epoch * planned_steps:
            raise RuntimeError(f"Kümülatif veri adımı tutarsız: {progress['data_steps']} != {epoch * planned_steps}")
        if progress["optimizer_steps"] != optimizer_update_count(optimizer):
            raise RuntimeError("Kümülatif optimizer_steps, Adam'ın iç sayacıyla uyuşmuyor.")
        if progress["optimizer_steps"] + progress["amp_skipped_steps"] != progress["data_steps"]:
            raise RuntimeError("optimizer_steps + amp_skipped_steps != data_steps")

        # Model seçimi, LR planı ve early stopping: yalnızca sliding-window validation mIoU
        result = validate(model, val_hf, mapping, method, device, amp_dtype)
        metrics = result.metrics
        # Validation loss yalnızca izleme içindir; LR planı ve checkpoint seçimine katılmaz.
        val_losses = {}
        if val_loss_loader is not None:
            val_losses = compute_validation_loss(model, val_loss_loader, device, amp_dtype,
                                                 cfg.ce_weight, cfg.dice_weight)
        if track_vram:
            vram["peak_validation_vram_mb"] = torch.cuda.max_memory_allocated(device) / 1024 ** 2
        sites = {}
        if cfg.site_metrics:
            sites = site_metrics(result.per_image_confusion, result.image_indices, val_sites, train_sites)

        scheduler.step(metrics["mIoU"])
        current_lr = optimizer.param_groups[0]["lr"]

        is_best = metrics["mIoU"] > progress["best_miou"]
        if is_best:
            progress.update(best_miou=metrics["mIoU"], best_epoch=epoch, patience_counter=0)
        else:
            progress["patience_counter"] += 1
        progress["epoch"] = epoch
        best_miou, best_epoch = progress["best_miou"], progress["best_epoch"]
        patience_counter = progress["patience_counter"]

        row = {
            "epoch": epoch,
            "data_steps": progress["data_steps"],                    # kümülatif işlenen batch
            "optimizer_steps": progress["optimizer_steps"],          # kümülatif başarılı güncelleme
            "total_amp_skipped_steps": progress["amp_skipped_steps"],
            **train_metrics,
            **val_losses,
            "mIoU": metrics["mIoU"],
            "mean_dice": metrics["mean_dice"],
            "pixel_accuracy": metrics["pixel_accuracy"],
            "classes_in_metric": metrics["classes_in_metric"],
            "valid_pixels": metrics["valid_pixels"],
            "validation_minutes": result.total_seconds / 60.0,
            "learning_rate": current_lr,
            "best_miou": best_miou,
            "best_epoch": best_epoch,
            "early_stopping_counter": patience_counter,
            "epoch_minutes": (time.time() - epoch_start) / 60.0,
            **aspp_diagnostics(model),   # yalnızca unet_aspp: projeksiyon ağırlık/bias L2 normları
            **sites,                     # yalnızca site_metrics=True
            **vram,                      # yalnızca track_peak_vram=True ve CUDA
        }
        history.append(row)
        pd.DataFrame(history).to_csv(cfg.history_file, index=False)

        state = build_checkpoint_state(model, optimizer, scheduler, scaler, cfg, method, progress,
                                       include_cuda_rng=include_cuda_rng, sampler=sampler)
        if is_best:
            atomic_torch_save(state, cfg.best_checkpoint_file)
            save_evaluation(result, best_validation_dir)
            per_class_table(metrics, mapping.legacy_names).to_csv(
                cfg.output_path / "best_per_class_metrics.csv", index=False)
        atomic_torch_save(state, cfg.latest_checkpoint_file)
        if cfg.save_final_epoch_snapshot and epoch == cfg.max_epochs:
            atomic_torch_save(state, cfg.checkpoint_path / f"epoch_{epoch:03d}_model.pth")

        print(f"Train loss:      {train_metrics['train_loss']:.4f}")
        if val_losses:
            print(f"Val loss:        {val_losses['val_loss']:.4f} (CE {val_losses['val_ce']:.4f}, "
                  f"Dice {val_losses['val_dice']:.4f})")
        print(f"Validation mIoU: {metrics['mIoU']:.4f} | Mean Dice {metrics['mean_dice']:.4f} "
              f"| Pixel Acc {metrics['pixel_accuracy']:.4f} | sınıf {metrics['classes_in_metric']}")
        print(f"Best mIoU:       {best_miou:.4f} (epoch {best_epoch}) | LR {current_lr:.7f} "
              f"| early stop {patience_counter}/{cfg.early_stopping_patience}")
        print(f"Adım:            {row['epoch_steps']:,} veri / {row['optimizer_updates']:,} güncelleme bu epoch "
              f"| toplam {row['data_steps']:,} veri / {row['optimizer_steps']:,} güncelleme "
              f"| AMP atlanan {row['amp_skipped_steps']} (toplam {row['total_amp_skipped_steps']})")
        print(f"Epoch dakika:    {row['epoch_minutes']:.2f} (validation {row['validation_minutes']:.2f})")
        if sites:
            print(f"Site mIoU:       görülen {sites['mIoU_seen_sites']:.4f} | görülmeyen "
                  f"{sites['mIoU_unseen_sites']:.4f} | "
                  + " | ".join(f"{k[5:]} {v:.4f}" for k, v in sites.items() if k.startswith("mIoU_site")))
        if vram:
            print(f"Tepe VRAM:       eğitim {vram['peak_train_vram_mb']:.0f} MB "
                  f"(rezerve {vram['peak_train_reserved_mb']:.0f}) | validation {vram['peak_validation_vram_mb']:.0f} MB")
        if "aspp_project_weight_norm" in row:
            print(f"ASPP projeksiyon: ||W|| {row['aspp_project_weight_norm']:.4f} | ||b|| {row['aspp_project_bias_norm']:.4f}")

        if patience_counter >= cfg.early_stopping_patience:
            print("Early stopping: validation mIoU iyileşmedi.")
            break

    return {
        "best_miou": progress["best_miou"],
        "best_epoch": progress["best_epoch"],
        "data_steps": progress["data_steps"],
        "optimizer_steps": progress["optimizer_steps"],
        "amp_skipped_steps": progress["amp_skipped_steps"],
        "epochs_completed": len(history),
        "history_file": str(cfg.history_file),
        "best_checkpoint": str(cfg.best_checkpoint_file),
        "latest_checkpoint": str(cfg.latest_checkpoint_file),
    }
