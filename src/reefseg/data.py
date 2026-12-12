"""Sınıf eşlemesi, maske dönüşümü ve görüntü ön işleme.

Davranış 12. notebook ile aynıdır:
- Ham maske ID 0 void/ignore olarak kalır.
- Ham fine ID'ler 1..95, LUT ile legacy ID 1..39'a dönüştürülür.
- Maske `convert("L")` ile yeniden kodlanmaz; ham ID'ler okunur.
- Görüntü [0, 1] aralığına ölçeklenir ve veri setine özgü mean/std ile normalize edilir.
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from . import config


@dataclass
class ClassMapping:
    """95 -> 39 sınıf eşlemesi ve sınıf adları."""

    fine_to_legacy: dict
    legacy_names: dict
    lut: np.ndarray

    def name(self, class_id):
        return self.legacy_names[int(class_id)]


def _extract_legacy_id(value):
    # class_mapping.json iki biçimde olabilir: {"1": 3} veya {"1": {"legacy_id": 3}}
    if isinstance(value, dict):
        if "legacy_id" not in value:
            raise ValueError(f"Eşleme girdisinde legacy_id alanı yok: {value}")
        return int(value["legacy_id"])
    return int(value)


def load_class_mapping(path=config.MAPPING_PATH):
    """class_mapping.json dosyasını okur, doğrular ve LUT üretir."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"class_mapping.json bulunamadı: {path}")

    with open(path, "r", encoding="utf-8") as f:
        mapping_data = json.load(f)

    raw = mapping_data.get("fine_to_legacy")
    if not isinstance(raw, dict):
        raise TypeError("class_mapping.json içinde fine_to_legacy sözlüğü bulunamadı.")

    fine_to_legacy = {int(k): _extract_legacy_id(v) for k, v in raw.items()}

    if set(fine_to_legacy) != set(range(1, config.NUM_FINE_CLASSES + 1)):
        raise ValueError("Fine ID eşlemesi 1..95 aralığıyla uyuşmuyor.")
    if set(fine_to_legacy.values()) != set(range(1, config.NUM_SEMANTIC_CLASSES + 1)):
        raise ValueError("Legacy ID eşlemesi 1..39 sınıflarının tamamını içermiyor.")

    legacy_names = {}
    legacy_classes = mapping_data.get("legacy_classes", {})
    if isinstance(legacy_classes, dict):
        for class_id, info in legacy_classes.items():
            if isinstance(info, dict):
                legacy_names[int(class_id)] = str(info.get("name", info.get("label", f"Class {class_id}")))
            else:
                legacy_names[int(class_id)] = str(info)
    elif isinstance(legacy_classes, list):
        for info in legacy_classes:
            if isinstance(info, dict) and info.get("id") is not None:
                class_id = int(info["id"])
                legacy_names[class_id] = str(info.get("name", info.get("label", f"Class {class_id}")))

    for class_id in range(1, config.NUM_SEMANTIC_CLASSES + 1):
        legacy_names.setdefault(class_id, f"Class {class_id}")

    lut = np.zeros(256, dtype=np.uint8)
    for fine_id, legacy_id in fine_to_legacy.items():
        lut[fine_id] = legacy_id

    return ClassMapping(fine_to_legacy=fine_to_legacy, legacy_names=legacy_names, lut=lut)


def mask_to_array(mask):
    """PIL maskesini tek kanallı NumPy dizisine çevirir (ID'ler değişmez)."""
    array = np.asarray(mask)
    if array.ndim == 3 and array.shape[-1] == 1:
        array = array[..., 0]
    if array.ndim != 2:
        raise ValueError(f"Maske tek kanallı değil: shape={array.shape}")
    return array


def convert_mask(mask, mapping):
    """Ham maskeyi (0..95) legacy maskeye (0..39) dönüştürür; bilinmeyen ID'de hata verir."""
    raw = mask_to_array(mask).astype(np.int64, copy=False)
    if raw.min() < 0 or raw.max() >= len(mapping.lut):
        raise ValueError(f"Maske ID aralığı LUT dışında: min={raw.min()}, max={raw.max()}")
    unknown = set(np.unique(raw).tolist()) - {0} - set(mapping.fine_to_legacy)
    if unknown:
        raise ValueError(f"Eşleme dışı maske ID bulundu: {sorted(unknown)}")
    return mapping.lut[raw]


_MEAN = torch.tensor(config.IMAGE_MEAN, dtype=torch.float32).view(3, 1, 1)
_STD = torch.tensor(config.IMAGE_STD, dtype=torch.float32).view(3, 1, 1)


def image_to_tensor(image):
    """PIL RGB görüntüyü normalize edilmiş (3, H, W) float32 tensöre çevirir."""
    array = np.asarray(image.convert("RGB"), dtype=np.float32)
    tensor = torch.from_numpy(array).permute(2, 0, 1) / 255.0
    return (tensor - _MEAN) / _STD


def denormalize_image(tensor):
    """Görselleştirme için normalize tensörü (H, W, 3) [0, 1] dizisine geri çevirir."""
    image = tensor.detach().cpu() * _STD + _MEAN
    return image.clamp(0, 1).permute(1, 2, 0).numpy()


def mask_to_tensor(mask, mapping):
    """PIL maskesini (H, W) int64 legacy ID tensörüne çevirir."""
    return torch.from_numpy(convert_mask(mask, mapping).astype(np.int64))


# ---------------------------------------------------------------------------
# Çözünürlük değiştirme (half-resolution deneyi)
# ---------------------------------------------------------------------------

def scaled_size(size, scale):
    """PIL (genişlik, yükseklik) boyutunu ölçekler; sonuç tam sayı olmalıdır.

    Örnek: (2048, 1024) ve 0.5 -> (1024, 512). Kesirli sonuç piksel hizasını
    belirsiz yapacağı için hata verilir.
    """
    width, height = size
    new_width, new_height = width * scale, height * scale
    if abs(new_width - round(new_width)) > 1e-9 or abs(new_height - round(new_height)) > 1e-9:
        raise ValueError(f"Ölçek {scale}, {size} boyutunu tam sayıya dönüştürmüyor.")
    return int(round(new_width)), int(round(new_height))


def resize_image(image, size):
    """RGB görüntüyü bilinear interpolasyonla yeniden boyutlandırır.

    PIL, küçültmede bilinear filtreyi ölçek oranında genişletir (antialias); 2x küçültmede
    her çıkış pikseli yaklaşık 4x4 kaynak piksel komşuluğunun ağırlıklı ortalamasıdır.
    Piksel merkezleri hizalıdır (PyTorch'taki align_corners=False ile aynı kural).
    """
    return image.convert("RGB").resize(tuple(size), Image.Resampling.BILINEAR)


def resize_mask(mask, size):
    """Ham maskeyi (fine ID'ler 0..95) nearest-neighbor ile yeniden boyutlandırır.

    Nearest-neighbor yeni ID üretmez; her çıkış pikseli kaynaktaki tek bir pikselin
    ID'sini alır. ID 0 (void) korunur. LUT dönüşümü yeniden boyutlandırmadan sonra
    `convert_mask` ile yapılır; nearest için sıra sonucu değiştirmez.
    """
    if mask.mode not in {"L", "P", "I", "I;16"}:
        raise ValueError(f"Beklenmeyen maske modu: {mask.mode}")
    return mask.resize(tuple(size), Image.Resampling.NEAREST)


def load_split(split_name, allow_test=False):
    """Hugging Face önbelleğinden bir split yükler.

    Test split'i yalnızca allow_test=True ile yüklenebilir; model seçimi bitmeden
    test verisinin yanlışlıkla kullanılmasını engeller.
    """
    if split_name == "test" and not allow_test:
        raise PermissionError("Test split'i bu aşamada kullanılmaz (allow_test=False).")

    from datasets import load_dataset  # ağır import, yalnızca gerektiğinde

    dataset = load_dataset(config.DATASET_ID, cache_dir=str(config.CACHE_DIR))
    split = dataset[split_name]

    expected = config.EXPECTED_SPLIT_SIZES.get(split_name)
    if expected is not None and len(split) != expected:
        raise ValueError(f"{split_name} boyutu beklenenden farklı: {len(split)} != {expected}")
    return split


def load_sample_tensors(hf_split, index, mapping, image_scale=1.0):
    """Bir validation örneğini (görüntü tensörü, maske tensörü) olarak döndürür.

    image_scale yalnızca GÖRÜNTÜYÜ ölçekler (bilinear). Maske her zaman orijinal
    çözünürlükte kalır; metrikler orijinal etiketler üzerinde hesaplanır.
    image_scale=1.0 önceki davranışla birebir aynıdır.
    """
    sample = hf_split[int(index)]
    image = sample["image"].convert("RGB")
    mask = sample["label"]
    if image.size != mask.size:
        raise ValueError(f"Görüntü ve maske boyutu farklı (index={index}): {image.size} vs {mask.size}")
    if image_scale != 1.0:
        image = resize_image(image, scaled_size(image.size, image_scale))
    return image_to_tensor(image), mask_to_tensor(mask, mapping)


# ---------------------------------------------------------------------------
# Site bilgisi (19. deney: görülen / görülmeyen site metrikleri)
# ---------------------------------------------------------------------------

_SITE_PATTERN = re.compile(r"(site\d+)_")


def site_of_path(path):
    """Dosya adındaki site öneki: 'site29_000001_010000_leftImg8bit.png' -> 'site29'."""
    match = _SITE_PATTERN.match(Path(str(path)).name)
    if match is None:
        raise ValueError(f"Dosya adında site öneki yok: {path}")
    return match.group(1)


def image_paths(hf_split, batch_size=256):
    """Split'teki her örneğin görüntü dosya adı, dataset indeks sırasıyla.

    Hugging Face split'inde 'image' sütununun `path` alanı Arrow'dan okunur; görüntüler decode
    edilmez. Testlerdeki sahte split'ler `image_paths` özniteliğiyle aynı bilgiyi verir.
    """
    if hasattr(hf_split, "image_paths"):
        paths = list(hf_split.image_paths)
    else:
        arrow = hf_split.with_format("arrow")
        paths = []
        for start in range(0, len(hf_split), batch_size):
            column = arrow[start:start + batch_size].column("image")
            for chunk in column.chunks:
                paths.extend(chunk.field("path").to_pylist())
    if len(paths) != len(hf_split) or any(not p for p in paths):
        raise ValueError(f"Görüntü yolları eksik: {len(paths)} yol, {len(hf_split)} örnek.")
    return paths


def assert_not_test_split(hf_split, role="eğitim/validation"):
    """Hugging Face split nesnesi test split'iyse hata verir (yanlışlıkla kullanım koruması)."""
    split_name = getattr(hf_split, "split", None)
    if split_name is not None and str(split_name) == "test":
        raise PermissionError(f"Test split'i {role} akışında kullanılamaz.")
    if len(hf_split) == config.EXPECTED_SPLIT_SIZES["test"]:
        raise PermissionError(f"Split boyutu test split'iyle aynı ({len(hf_split)}); {role} akışı reddedildi.")
