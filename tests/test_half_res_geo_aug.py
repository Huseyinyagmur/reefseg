"""15. deney (half-res + hafif geometrik augmentation) için CPU testleri.

Gerçek veri seti ve GPU gerekmez; yalnızca sentetik veri kullanılır. Bir test,
varsa gerçek epoch 44 checkpoint'ini YALNIZCA OKUR ve dosyanın değişmediğini doğrular.

Çalıştırma (proje kökünden):
    PowerShell: $env:CUDA_VISIBLE_DEVICES=''; .venv\\Scripts\\python.exe tests\\test_half_res_geo_aug.py
"""

import random
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image

TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS_DIR.parent / "src"))
sys.path.insert(0, str(TESTS_DIR))

from reefseg import config  # noqa: E402
from reefseg.data import image_to_tensor  # noqa: E402
from reefseg.losses import combined_loss  # noqa: E402
from reefseg.model import GroupNormUNet, file_sha256  # noqa: E402
from reefseg.training import (  # noqa: E402
    ScaledCropDataset,
    TrainingConfig,
    build_checkpoint_state,
    build_validation_loss_loader,
    compute_validation_loss,
    grid_pass_for_image,
    initialize_from_checkpoint,
    light_geo_crop_plan,
    restore_checkpoint_state,
    run_training,
    train_one_epoch,
)
from test_half_resolution import (  # noqa: E402  (mevcut sentetik veri yardımcıları)
    FakeSplit,
    PixelwiseModel,
    _expect,
    fake_split,
    synthetic_mapping,
)

GEO_AUG_CONFIG_PATH = config.CONFIGS_DIR / "half_res_geo_aug.json"
REAL_INIT_CHECKPOINT = config.PROJECT_ROOT / "checkpoints_half_resolution" / "best_model.pth"

WIDTH, HEIGHT, CROP = 1024, 512, 512   # half-res görüntü boyutu (genişlik, yükseklik)
VOID_COLUMNS = range(100, 110)          # bu sütunlarda maske ID 0 (void)


# ---------------------------------------------------------------------------
# Sentetik veri: her pikselin x koordinatı görüntüye ve maskeye kodlanır
# ---------------------------------------------------------------------------

def fine_id_for_column(x):
    """Maske sütunu x için ham fine ID (1..95); void sütunlarda 0."""
    return 0 if x in VOID_COLUMNS else 1 + (x // 4) % 95


def coordinate_sample(width=WIDTH, height=HEIGHT):
    """R = x % 256, G = x // 256: piksel değerinden x koordinatı geri okunabilir."""
    xs = np.arange(width)
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:, :, 0] = xs % 256
    image[:, :, 1] = xs // 256
    mask_row = np.array([fine_id_for_column(x) for x in xs], dtype=np.uint8)
    mask = np.tile(mask_row, (height, 1))
    return {"image": Image.fromarray(image), "label": Image.fromarray(mask)}


def coordinate_split(num_images=3, split="train"):
    return FakeSplit([coordinate_sample() for _ in range(num_images)], split=split)


def decode_x(image_tensor):
    """Normalize edilmiş (3, H, W) tensörden piksel başına x koordinatı (H, W)."""
    mean = torch.tensor(config.IMAGE_MEAN).view(3, 1, 1)
    std = torch.tensor(config.IMAGE_STD).view(3, 1, 1)
    pixels = torch.round((image_tensor * std + mean) * 255.0).long()
    return pixels[0] + 256 * pixels[1]


def geo_dataset(split=None, passes=4, seed=42):
    split = split if split is not None else coordinate_split()
    return ScaledCropDataset(split, synthetic_mapping(), crop_size=CROP, image_scale=1.0,
                             augment=True, seed=seed, passes_per_epoch=passes)


# ---------------------------------------------------------------------------
# 1) Crop koordinatları
# ---------------------------------------------------------------------------

def test_crop_lefts_stay_inside_their_strata():
    for epoch in range(1, 6):
        for pass_index in range(4):
            for image_index in range(30):
                plan = light_geo_crop_plan(42, epoch, pass_index, 4, image_index, WIDTH, CROP)
                (left_a, _), (left_b, _) = plan
                assert 0 <= left_a <= 256 and 256 <= left_b <= 512
                assert left_b + CROP <= WIDTH                     # crop görüntü dışına taşmaz


def test_center_is_covered_every_pass_and_whole_image_every_virtual_epoch():
    for epoch in range(1, 6):
        for image_index in range(40):
            epoch_coverage = np.zeros(WIDTH, dtype=int)
            for pass_index in range(4):
                pass_coverage = np.zeros(WIDTH, dtype=int)
                for left, _ in light_geo_crop_plan(42, epoch, pass_index, 4, image_index, WIDTH, CROP):
                    pass_coverage[left:left + CROP] += 1
                assert (pass_coverage[256:768] >= 1).all()        # orta bölge her geçişte görülür
                epoch_coverage += pass_coverage
            assert (epoch_coverage >= 1).all()                   # her piksel sanal epoch'ta en az 1 kez


def test_exactly_one_grid_pass_per_image_per_virtual_epoch():
    for epoch in range(1, 6):
        for image_index in range(40):
            grid_pass = grid_pass_for_image(42, epoch, image_index, 4)
            assert 0 <= grid_pass < 4
            plan = light_geo_crop_plan(42, epoch, grid_pass, 4, image_index, WIDTH, CROP)
            assert [left for left, _ in plan] == [0, 512]
    # Izgara geçişi görüntüden görüntüye değişir (hep aynı geçiş değil)
    chosen = {grid_pass_for_image(42, 1, i, 4) for i in range(40)}
    assert len(chosen) == 4


def test_crop_plan_is_random_across_passes_but_reproducible():
    lefts = [light_geo_crop_plan(42, e, p, 4, 0, WIDTH, CROP)[0][0] for e in range(1, 51) for p in range(4)]
    assert len(set(lefts)) > 50                                   # koordinatlar gerçekten değişiyor
    random.seed(123)                                              # global RNG planı etkilememeli
    first = light_geo_crop_plan(42, 3, 1, 4, 7, WIDTH, CROP)
    random.seed(999)
    assert light_geo_crop_plan(42, 3, 1, 4, 7, WIDTH, CROP) == first
    assert light_geo_crop_plan(7, 3, 1, 4, 7, WIDTH, CROP) != first   # tohum planı belirler


def test_horizontal_flip_probability_is_about_half():
    flips = [flip for e in range(1, 101) for p in range(4) for i in range(5)
             for _, flip in light_geo_crop_plan(42, e, p, 4, i, WIDTH, CROP)]
    assert 0.45 < np.mean(flips) < 0.55


# ---------------------------------------------------------------------------
# 2) Görüntü ve maske aynı crop'u ve aynı flip'i alıyor mu?
# ---------------------------------------------------------------------------

def test_image_and_mask_get_same_crop_and_same_flip():
    mapping = synthetic_mapping()
    dataset = geo_dataset()
    seen_flip = seen_no_flip = False
    for epoch in (1, 2):
        for pass_index in range(4):
            dataset.set_pass(epoch, pass_index)
            for image_index in range(len(dataset.hf_split)):
                plan = dataset.crop_plan(image_index)
                for crop_index, (left, flip) in enumerate(plan):
                    image, mask = dataset[image_index * 2 + crop_index]
                    assert image.shape == (3, CROP, CROP) and mask.shape == (CROP, CROP)

                    x = decode_x(image)
                    expected_row = torch.arange(left, left + CROP)
                    if flip:
                        expected_row = expected_row.flip(0)
                    assert torch.equal(x, expected_row.expand(CROP, CROP))   # doğru koordinat + flip

                    # Maske, görüntüdeki her pikselin x koordinatına karşılık gelen sınıfı taşımalı
                    expected_fine = torch.tensor([fine_id_for_column(int(v)) for v in expected_row])
                    expected_mask = torch.from_numpy(mapping.lut[expected_fine.numpy()].astype(np.int64))
                    assert torch.equal(mask, expected_mask.expand(CROP, CROP))
                    seen_flip |= flip
                    seen_no_flip |= not flip
    assert seen_flip and seen_no_flip


def test_mask_ids_are_preserved_and_void_stays_zero():
    dataset = geo_dataset()
    source_ids = set(synthetic_mapping().lut[[fine_id_for_column(x) for x in range(WIDTH)]].tolist())
    for epoch in (1, 2):
        for pass_index in range(4):
            dataset.set_pass(epoch, pass_index)
            for idx in range(len(dataset)):
                image, mask = dataset[idx]
                ids = set(torch.unique(mask).tolist())
                assert ids <= source_ids                           # yeni ID oluşmaz
                x = decode_x(image)
                void = (x >= VOID_COLUMNS.start) & (x < VOID_COLUMNS.stop)
                assert (mask[void] == 0).all() and (mask[~void] > 0).all()


def test_half_resolution_augmented_crop_shapes_and_ids():
    split = fake_split(2)                                          # 2048x1024 sentetik görüntüler
    dataset = ScaledCropDataset(split, synthetic_mapping(), crop_size=CROP, image_scale=0.5,
                                augment=True, seed=42, passes_per_epoch=4)
    assert len(dataset) == 4 and dataset.crops_per_image == 2
    dataset.set_pass(1, 0)
    for idx in range(len(dataset)):
        image, mask = dataset[idx]
        assert image.shape == (3, 512, 512) and mask.shape == (512, 512)
        assert mask.dtype == torch.int64 and 0 <= int(mask.min()) and int(mask.max()) <= 39


def test_augmentation_requires_one_row_of_two_crops():
    split = fake_split(1)                                          # 2048x1024, ölçek 1.0 -> 8 crop
    _expect(ValueError, lambda: ScaledCropDataset(split, synthetic_mapping(), crop_size=CROP,
                                                  image_scale=1.0, augment=True))


def test_dataset_without_augmentation_keeps_fixed_grid():
    split = coordinate_split(1)
    dataset = ScaledCropDataset(split, synthetic_mapping(), crop_size=CROP, image_scale=1.0)
    for crop_index, left in enumerate((0, 512)):
        image, _ = dataset[crop_index]
        assert torch.equal(decode_x(image), torch.arange(left, left + CROP).expand(CROP, CROP))


class _PassRecordingDataset(ScaledCropDataset):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.pass_calls = []

    def set_pass(self, epoch, pass_index):
        self.pass_calls.append((epoch, pass_index))
        super().set_pass(epoch, pass_index)


def test_train_one_epoch_tells_dataset_the_current_pass():
    base = TrainingConfig.from_json(GEO_AUG_CONFIG_PATH).to_dict()
    cfg = TrainingConfig(**{**base, "image_scale": 1.0, "passes_per_epoch": 2, "expected_steps_per_epoch": 0,
                            "amp_dtype": "none", "log_every": 0,
                            "validation_method": {**base["validation_method"], "input_scale": 1.0}})
    dataset = _PassRecordingDataset(coordinate_split(2), synthetic_mapping(), crop_size=CROP, image_scale=1.0,
                                    augment=True, seed=cfg.seed, passes_per_epoch=2)
    from reefseg.training import ImageGroupedCropSampler
    sampler = ImageGroupedCropSampler(len(dataset), 2, seed=cfg.seed)
    loader = torch.utils.data.DataLoader(dataset, batch_size=1, sampler=sampler)
    model = PixelwiseModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    train_one_epoch(model, loader, sampler, optimizer, scaler, cfg, torch.device("cpu"), epoch=3)
    assert dataset.pass_calls == [(3, 0), (3, 1)]


# ---------------------------------------------------------------------------
# 3) Validation loss
# ---------------------------------------------------------------------------

class _ModeRecordingModel(PixelwiseModel):
    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, x):
        self.calls.append((self.training, torch.is_grad_enabled()))
        return super().forward(x)


def _geo_cfg(**changes):
    base = TrainingConfig.from_json(GEO_AUG_CONFIG_PATH).to_dict()
    return TrainingConfig(**{**base, **changes})


def test_validation_loss_matches_manual_average_in_eval_mode_without_grad():
    cfg = _geo_cfg(amp_dtype="none")
    val_split = fake_split(2, split="validation")
    loader = build_validation_loss_loader(cfg, val_split, synthetic_mapping())
    assert len(loader) == 4                                        # 2 görüntü x 2 sabit ızgara crop'u

    model = _ModeRecordingModel()
    model.train()
    result = compute_validation_loss(model, loader, torch.device("cpu"), None, cfg.ce_weight, cfg.dice_weight)
    assert model.calls and all(training is False and grad is False for training, grad in model.calls)
    assert set(result) == {"val_loss", "val_ce", "val_dice"}

    # Elle hesap: aynı crop'lar, aynı combined_loss, crop başına ortalama
    dataset = ScaledCropDataset(val_split, synthetic_mapping(), crop_size=CROP, image_scale=0.5)
    totals, ces, dices = [], [], []
    with torch.no_grad():
        for idx in range(len(dataset)):
            image, mask = dataset[idx]
            loss, ce, dice = combined_loss(PixelwiseModel()(image.unsqueeze(0)), mask.unsqueeze(0), 0.5, 0.5)
            totals.append(loss.item()); ces.append(ce.item()); dices.append(dice.item())
    assert abs(result["val_loss"] - np.mean(totals)) < 1e-5
    assert abs(result["val_ce"] - np.mean(ces)) < 1e-5
    assert abs(result["val_dice"] - np.mean(dices)) < 1e-5


def test_validation_loss_ignores_void_pixels():
    cfg = _geo_cfg(image_scale=1.0, amp_dtype="none",
                   validation_method={**_geo_cfg().validation_method, "input_scale": 1.0})
    clean = coordinate_split(1, split="validation")
    noisy_sample = coordinate_sample()
    image = np.array(noisy_sample["image"])
    image[:, VOID_COLUMNS.start:VOID_COLUMNS.stop, :] = 255       # yalnızca void sütunlarını boz
    noisy = FakeSplit([{"image": Image.fromarray(image), "label": noisy_sample["label"]}], split="validation")

    def loss_for(split):
        loader = build_validation_loss_loader(cfg, split, synthetic_mapping())
        return compute_validation_loss(PixelwiseModel(), loader, torch.device("cpu"), None, 0.5, 0.5)

    a, b = loss_for(clean), loss_for(noisy)
    for key in a:
        assert abs(a[key] - b[key]) < 1e-6


def test_validation_loss_loader_rejects_test_split():
    _expect(PermissionError, lambda: build_validation_loss_loader(_geo_cfg(), fake_split(1, split="test"),
                                                                  synthetic_mapping()))


# ---------------------------------------------------------------------------
# 4) Konfigürasyon
# ---------------------------------------------------------------------------

def test_geo_aug_config_matches_experiment_design():
    cfg = TrainingConfig.from_json(GEO_AUG_CONFIG_PATH)
    assert cfg.augmentation is True and cfg.track_validation_loss is True
    assert not (cfg.class_weights or cfg.pretrained)
    assert cfg.image_scale == 0.5 and cfg.crop_size == 512 and cfg.batch_size == 1
    assert cfg.learning_rate == 5e-5 and cfg.weight_decay == 1e-5
    assert cfg.ce_weight == 0.5 and cfg.dice_weight == 0.5
    assert cfg.passes_per_epoch == 4 and cfg.expected_steps_per_epoch == 14320
    assert cfg.scheduler_factor == 0.5 and cfg.scheduler_patience == 5 and cfg.min_lr == 1e-6
    assert cfg.early_stopping_patience == 10
    assert cfg.max_epochs - 44 == 16                                # epoch 45..60 = en fazla 16 sanal epoch
    assert cfg.amp_dtype == "float16" and cfg.seed == 42
    method = cfg.build_validation_method()
    assert (method.mode, method.window, method.stride, method.weighting, method.input_scale, method.hflip) == \
        ("sliding", 512, 256, "gaussian", 0.5, False)
    assert cfg.init_checkpoint_path == REAL_INIT_CHECKPOINT.resolve()
    assert cfg.checkpoint_path == (config.PROJECT_ROOT / "checkpoints_half_res_geo_aug").resolve()
    assert cfg.output_path == (config.PROJECT_ROOT / "outputs" / "half_res_geo_aug").resolve()


def test_config_still_rejects_class_weights_pretrained_and_protected_dirs():
    base = TrainingConfig.from_json(GEO_AUG_CONFIG_PATH).to_dict()
    _expect(NotImplementedError, lambda: TrainingConfig(**{**base, "class_weights": True}).validate())
    _expect(NotImplementedError, lambda: TrainingConfig(**{**base, "pretrained": True}).validate())
    _expect(PermissionError, lambda: TrainingConfig(**{**base, "checkpoint_dir": "checkpoints_groupnorm_full"}).validate())


def test_config_rejects_writing_into_init_checkpoint_folder():
    base = TrainingConfig.from_json(GEO_AUG_CONFIG_PATH).to_dict()
    same_dir = {**base, "checkpoint_dir": "checkpoints_half_resolution"}
    _expect(ValueError, lambda: TrainingConfig(**same_dir).validate())
    same_out = {**base, "output_dir": "checkpoints_half_resolution"}
    _expect(ValueError, lambda: TrainingConfig(**same_out).validate())


def test_old_checkpoint_without_new_config_fields_can_still_resume():
    old_cfg = TrainingConfig.from_json(config.HALF_RESOLUTION_CONFIG_PATH)
    model = nn.Linear(4, 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=old_cfg.learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max")
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    progress = {"epoch": 2, "data_steps": 0, "optimizer_steps": 0, "amp_skipped_steps": 0,
                "best_miou": 0.1, "best_epoch": 2, "patience_counter": 0, "history": []}
    state = build_checkpoint_state(model, optimizer, scheduler, scaler, old_cfg,
                                   old_cfg.build_validation_method(), progress)
    for new_field in ("init_checkpoint", "track_validation_loss"):
        state["config"].pop(new_field)                             # eski checkpoint'lerde bu alanlar yok
    restored = restore_checkpoint_state(state, model, optimizer, scheduler, scaler, old_cfg)
    assert restored["epoch"] == 2


# ---------------------------------------------------------------------------
# 5) Başlangıç checkpoint'inden yükleme
# ---------------------------------------------------------------------------

def _trained_state(cfg, model, epoch=4, planned_steps=8):
    """Adam + ReduceLROnPlateau durumu dolu, LR'si 5e-5'e inmiş sentetik bir checkpoint."""
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=cfg.scheduler_factor, patience=cfg.scheduler_patience, min_lr=cfg.min_lr)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    for _ in range(3):
        optimizer.zero_grad()
        model(torch.randn(1, 3, 4, 4)).pow(2).mean().backward()
        optimizer.step()
    for miou in (0.10, 0.12, 0.11, 0.11, 0.11, 0.11, 0.11, 0.11):  # 6 kötü epoch -> LR 5e-5
        scheduler.step(miou)
    assert optimizer.param_groups[0]["lr"] == 5e-5
    old_cfg = TrainingConfig(**{**cfg.to_dict(), "learning_rate": 1e-4, "augmentation": False,
                                "track_validation_loss": False, "init_checkpoint": ""})
    progress = {"epoch": epoch, "data_steps": epoch * planned_steps, "optimizer_steps": 3,
                "amp_skipped_steps": epoch * planned_steps - 3, "best_miou": 0.12, "best_epoch": 2,
                "patience_counter": 0, "history": [{"epoch": 1}]}
    state = build_checkpoint_state(model, optimizer, scheduler, scaler, old_cfg,
                                   old_cfg.build_validation_method(), progress)
    return state, optimizer, scheduler


def _fresh_objects(cfg, model):
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=cfg.scheduler_factor, patience=cfg.scheduler_patience, min_lr=cfg.min_lr)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    return optimizer, scheduler, scaler


def test_initialize_from_checkpoint_copies_weights_and_optimizer_state_without_touching_file():
    cfg = _geo_cfg()
    source_model = PixelwiseModel()
    state, source_optimizer, source_scheduler = _trained_state(cfg, source_model)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "best_model.pth"
        torch.save(state, path)
        hash_before, mtime_before = file_sha256(path), path.stat().st_mtime_ns

        model = PixelwiseModel()
        with torch.no_grad():
            model.conv.weight.add_(1.0)                            # farklı başlangıç ağırlıkları
        optimizer, scheduler, scaler = _fresh_objects(cfg, model)
        progress = initialize_from_checkpoint(path, model, optimizer, scheduler, scaler, cfg)

        assert file_sha256(path) == hash_before and path.stat().st_mtime_ns == mtime_before
    for p, q in zip(source_model.parameters(), model.parameters()):
        assert torch.equal(p, q)
    s1, s2 = source_optimizer.state_dict(), optimizer.state_dict()
    for k in s1["state"]:
        for name in ("exp_avg", "exp_avg_sq", "step"):
            assert torch.equal(torch.as_tensor(s1["state"][k][name]), torch.as_tensor(s2["state"][k][name]))
    assert optimizer.param_groups[0]["lr"] == 5e-5
    assert scheduler.state_dict() == source_scheduler.state_dict()
    assert progress == {"epoch": 4, "data_steps": 32, "optimizer_steps": 3, "amp_skipped_steps": 29,
                        "best_miou": 0.12, "best_epoch": 2, "patience_counter": 0, "history": []}


def test_initialize_rejects_mismatched_learning_rate_or_image_scale():
    cfg = _geo_cfg()
    state, _, _ = _trained_state(cfg, PixelwiseModel())
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "best_model.pth"
        torch.save(state, path)
        for change in ({"learning_rate": 1e-4},
                       {"image_scale": 1.0, "validation_method": {**cfg.validation_method, "input_scale": 1.0}}):
            other = _geo_cfg(**change)
            model = PixelwiseModel()
            _expect(ValueError, lambda: initialize_from_checkpoint(path, model, *_fresh_objects(other, model), other))


def test_real_epoch_44_checkpoint_loads_read_only():
    if not REAL_INIT_CHECKPOINT.is_file():
        print("  (atlandı: gerçek checkpoint yok)")
        return
    cfg = TrainingConfig.from_json(GEO_AUG_CONFIG_PATH)
    hash_before = file_sha256(REAL_INIT_CHECKPOINT)
    mtime_before = REAL_INIT_CHECKPOINT.stat().st_mtime_ns

    model = GroupNormUNet(num_classes=config.NUM_CLASSES)
    optimizer, scheduler, scaler = _fresh_objects(cfg, model)
    progress = initialize_from_checkpoint(cfg.init_checkpoint_path, model, optimizer, scheduler, scaler, cfg)

    assert progress["epoch"] == 44 and progress["best_epoch"] == 44
    assert abs(progress["best_miou"] - 0.22378442377145105) < 1e-12
    assert progress["data_steps"] == 44 * 14320 and progress["patience_counter"] == 0
    assert optimizer.param_groups[0]["lr"] == 5e-5
    saved = torch.load(REAL_INIT_CHECKPOINT, map_location="cpu", weights_only=False)["model_state_dict"]
    for name, tensor in model.state_dict().items():
        assert torch.equal(tensor, saved[name])
    assert file_sha256(REAL_INIT_CHECKPOINT) == hash_before
    assert REAL_INIT_CHECKPOINT.stat().st_mtime_ns == mtime_before


# ---------------------------------------------------------------------------
# 6) Uçtan uca küçük eğitim (CPU): augmentation + validation loss + init checkpoint
# ---------------------------------------------------------------------------

def test_run_training_from_init_checkpoint_writes_validation_loss_and_keeps_init_file():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        base = TrainingConfig.from_json(GEO_AUG_CONFIG_PATH).to_dict()
        cfg = TrainingConfig(**{**base, "image_scale": 1.0, "passes_per_epoch": 2, "expected_steps_per_epoch": 0,
                                "amp_dtype": "none", "log_every": 0, "max_epochs": 6,
                                "validation_method": {**base["validation_method"], "input_scale": 1.0},
                                "checkpoint_dir": str(tmp / "ckpt"), "output_dir": str(tmp / "out"),
                                "init_checkpoint": str(tmp / "init" / "best_model.pth")})
        cfg.init_checkpoint_path.parent.mkdir()
        # 2 görüntü x 2 crop x 2 geçiş = sanal epoch başına 8 adım
        state, _, _ = _trained_state(cfg, PixelwiseModel(), epoch=4, planned_steps=8)
        torch.save(state, cfg.init_checkpoint_path)
        init_hash = file_sha256(cfg.init_checkpoint_path)

        summary = run_training(cfg, coordinate_split(2), coordinate_split(1, "validation"), synthetic_mapping(),
                               "cpu", resume=False, model=PixelwiseModel())

        assert file_sha256(cfg.init_checkpoint_path) == init_hash
        history = pd.read_csv(cfg.history_file)
        assert history["epoch"].tolist() == [5, 6]                 # epoch numarası checkpoint'ten devam eder
        for column in ("train_loss", "val_loss", "val_ce", "val_dice", "mIoU", "mean_dice", "pixel_accuracy"):
            assert column in history and np.isfinite(history[column]).all()
        assert summary["epochs_completed"] == 2
        assert cfg.latest_checkpoint_file.is_file()
        saved = torch.load(cfg.latest_checkpoint_file, map_location="cpu", weights_only=False)
        assert saved["config"]["init_checkpoint"] == str(tmp / "init" / "best_model.pth")


if __name__ == "__main__":
    tests = [obj for name, obj in sorted(globals().items()) if name.startswith("test_") and callable(obj)]
    for test in tests:
        test()
        print("PASS", test.__name__)
    print(f"{len(tests)} test geçti.")
