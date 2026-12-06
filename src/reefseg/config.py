"""Proje genelindeki sabitler ve yollar.

Bu dosya torch import etmez; yalnızca sabit değerler içerir.
"""

from pathlib import Path

# Proje kökü: C:\ReefSeg (bu dosya src/reefseg/config.py konumunda)
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Veri yolları
DATASET_ID = "josauder/coralscapesV2"
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
CACHE_DIR = DATA_RAW_DIR / "hf_cache"
MAPPING_PATH = DATA_RAW_DIR / "metadata" / "class_mapping.json"

# Mevcut en iyi model (12. notebook, epoch 62). Bu dosya yalnızca okunur.
BEST_CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints_groupnorm_full" / "best_groupnorm_full.pth"

# Train maskelerinden çıkarılmış sınıf-görüntü varlık tablosu (validation/test içermez)
TRAIN_PRESENCE_CSV = PROJECT_ROOT / "outputs" / "groupnorm_adamw_strong_aug" / "train_class_image_presence.csv"

# Çıkarım karşılaştırma çıktıları
INFERENCE_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "inference_comparison"

# Deney konfigürasyonları (JSON)
CONFIGS_DIR = PROJECT_ROOT / "configs"
HALF_RESOLUTION_CONFIG_PATH = CONFIGS_DIR / "half_resolution.json"

# Önceki deneylerin klasörleri: yeni eğitimler bu klasörlere YAZAMAZ.
PROTECTED_DIRS = tuple(
    PROJECT_ROOT / name
    for name in [
        "checkpoints",
        "checkpoints_lr",
        "checkpoints_dropout",
        "checkpoints_augmentation",
        "checkpoints_groupnorm",
        "checkpoints_groupnorm_full",
        "checkpoints_class_weighted_ce_dice",
        "checkpoints_groupnorm_adamw_strong_aug",
        "outputs/evaluation",
        "outputs/diagnostics",
        "outputs/groupnorm_experiment",
        "outputs/groupnorm_full",
        "outputs/class_weighted_ce_dice",
        "outputs/groupnorm_adamw_strong_aug",
        "outputs/inference_comparison",
    ]
)

# Sınıf yapısı
NUM_FINE_CLASSES = 95
NUM_SEMANTIC_CLASSES = 39          # gerçek semantik sınıflar: 1..39
NUM_CLASSES = NUM_SEMANTIC_CLASSES + 1  # model çıkışı 40 kanal; kanal 0 kullanılmaz
IGNORE_INDEX = 0

# Model ve crop
GROUPS = 8
CROP_SIZE = 512
SIZE_DIVISOR = 16  # 4 pooling seviyesi -> girdi kenarları 16'nın katı olmalı

# Veri setine özgü RGB normalizasyonu (önceki tüm notebook'larla aynı)
IMAGE_MEAN = (0.3155488, 0.51109336, 0.50385326)
IMAGE_STD = (0.20077191, 0.1957371, 0.2042009)

# Split boyutları
EXPECTED_SPLIT_SIZES = {"train": 1790, "validation": 170, "test": 473}

# Regresyon kontrolü için referans değerler (12. notebook, fp16 autocast, 8 tile)
REFERENCE_VAL_MIOU = 0.1647098475917033   # checkpoint içindeki best_miou
REFERENCE_VAL_MIOU_BF16 = 0.16478223711324808  # AdamW notebook'unda bf16 ile yeniden ölçüm
REFERENCE_VALID_PIXELS = 309_297_014     # validation'da ID 0 dışındaki piksel sayısı
REFERENCE_CLASSES_IN_METRIC = 37         # sınıf 31 ve 39 validation'da yok
REFERENCE_TOLERANCE = 0.001

SEED = 42
