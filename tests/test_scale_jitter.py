"""20. deney (scale-jitter eğitimi) için CPU testleri. Gerçek veri ve GPU gerekmez.

Çalıştırma (proje kökünden):
    PowerShell: $env:CUDA_VISIBLE_DEVICES=''; .venv\\Scripts\\python.exe tests\\test_scale_jitter.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS_DIR.parent / "src"))
sys.path.insert(0, str(TESTS_DIR))

from reefseg import config  # noqa: E402
from reefseg.data import image_to_tensor, mask_to_tensor, resize_image, resize_mask  # noqa: E402
from reefseg.training import (  # noqa: E402
    ScaledCropDataset,
    TrainingConfig,
    build_checkpoint_state,
    grid_pass_for_image,
    light_geo_crop_plan,
    restore_checkpoint_state,
    scale_jitter_crop_plan,
)
from test_half_resolution import (  # noqa: E402
    ORIGINAL_SIZE,
    FakeSplit,
    _expect,
    synthetic_mapping,
    synthetic_sample,
)

CONTROL_CONFIG = config.CONFIGS_DIR / "half_res_aspp_control.json"
JITTER_CONFIG = config.CONFIGS_DIR / "half_res_scale_jitter.json"
JITTER_SEED43_CONFIG = config.CONFIGS_DIR / "half_res_scale_jitter_seed43.json"
W, H = ORIGINAL_SIZE
CROP = 512


def _split(n=2):
    return FakeSplit([synthetic_sample(s)[0] for s in range(n)], split="train")


def _jitter_dataset(split, smin=0.375, smax=0.75, seed=42):
    return ScaledCropDataset(split, synthetic_mapping(), crop_size=CROP, image_scale=0.5, augment=True, seed=seed,
                             passes_per_epoch=4, scale_jitter=(smin, smax))


def _plan(epoch=3, pass_index=1, image_index=0, smin=0.375, smax=0.75, seed=42, occurrence=0):
    return scale_jitter_crop_plan(seed, epoch, pass_index, 4, image_index, ORIGINAL_SIZE, CROP, smin, smax,
                                  occurrence=occurrence)


# ---------------------------------------------------------------------------
# 1) Crop planı
# ---------------------------------------------------------------------------

def test_scales_are_uniform_in_range_per_crop_and_reproducible():
    scales = []
    for epoch in range(1, 30):
        for p in range(4):
            for img in range(5):
                plan = _plan(epoch, p, img)
                assert plan == _plan(epoch, p, img)                       # aynı girdiler -> aynı plan
                scales += [c["scale"] for c in plan]
    scales = np.array(scales)
    assert scales.min() >= 0.375 and scales.max() <= 0.75
    assert abs(scales.mean() - 0.5625) < 0.01                             # U(0.375, 0.75) ortalaması
    assert np.histogram(scales, bins=3, range=(0.375, 0.75))[0].min() > 0.28 * len(scales)
    assert len({tuple(c["scale"] for c in _plan(1, 0, i)) for i in range(20)}) == 20   # crop'lar arasında değişir


def test_flips_and_relative_positions_follow_control_plan():
    for epoch in range(1, 8):
        for p in range(4):
            for img in range(4):
                control = light_geo_crop_plan(42, epoch, p, 4, img, W // 2, CROP)
                plan = _plan(epoch, p, img)
                for c, (left_ctrl, flip_ctrl) in zip(plan, control):
                    assert c["flip"] == flip_ctrl                         # flip kararları kontrolle aynı
                    max_left = c["scaled_size"][0] - CROP
                    assert c["left"] == int(round(left_ctrl / (W // 2 - CROP) * max_left))
                    assert 0 <= c["left"] <= max_left
                    ch = min(CROP, c["scaled_size"][1])
                    assert 0 <= c["top"] <= c["scaled_size"][1] - ch


def test_fixed_scale_half_reproduces_light_geo_plan_exactly():
    for epoch in range(1, 6):
        for p in range(4):
            control = light_geo_crop_plan(42, epoch, p, 4, 1, W // 2, CROP)
            plan = _plan(epoch, p, 1, smin=0.5, smax=0.5)
            assert [(c["left"], c["flip"]) for c in plan] == control
            assert all(c["top"] == 0 and c["scaled_size"] == (1024, 512) for c in plan)


def test_grid_pass_uses_extreme_left_edges():
    for img in range(6):
        epoch = 2
        grid = grid_pass_for_image(42, epoch, img, 4)
        plan = _plan(epoch, grid, img)
        assert plan[0]["left"] == 0 and plan[1]["left"] == plan[1]["scaled_size"][0] - CROP


def test_repeated_occurrence_gets_different_scales():
    assert _plan(occurrence=0) != _plan(occurrence=1)


# ---------------------------------------------------------------------------
# 2) Dataset: hizalama, eşdeğerlik, padding
# ---------------------------------------------------------------------------

def _reference_crop(sample, crop, mapping):
    """Tanım: tüm görüntüyü ölçekli boyuta getir (bilinear / nearest), sonra kırp, gerekirse alttan doldur."""
    ws, hs = crop["scaled_size"]
    image = resize_image(sample["image"], (ws, hs))
    mask = resize_mask(sample["label"], (ws, hs))
    ch = min(CROP, hs)
    box = (crop["left"], crop["top"], crop["left"] + CROP, crop["top"] + ch)
    img_t = image_to_tensor(image.crop(box))
    mask_t = mask_to_tensor(mask.crop(box), mapping)
    if ch < CROP:
        img_t = F.pad(img_t.unsqueeze(0), (0, 0, 0, CROP - ch), mode="reflect").squeeze(0)
        mask_t = F.pad(mask_t, (0, 0, 0, CROP - ch), value=0)
    if crop["flip"]:
        img_t, mask_t = torch.flip(img_t, dims=[-1]), torch.flip(mask_t, dims=[-1])
    return img_t, mask_t


def test_fixed_half_scale_dataset_is_bit_identical_to_light_geo_dataset():
    split = _split(2)
    jitter = _jitter_dataset(split, 0.5, 0.5)
    control = ScaledCropDataset(split, synthetic_mapping(), crop_size=CROP, image_scale=0.5, augment=True, seed=42,
                                passes_per_epoch=4)
    for epoch, p in ((1, 0), (3, 2), (5, 3)):
        jitter.set_pass(epoch, p)
        control.set_pass(epoch, p)
        for idx in range(len(control)):
            a_img, a_mask = jitter[idx]
            b_img, b_mask = control[idx]
            assert torch.equal(a_mask, b_mask)
            assert torch.allclose(a_img, b_img, atol=1e-6), float((a_img - b_img).abs().max())


def test_jitter_crop_equals_resize_then_crop_definition():
    split, mapping = _split(2), synthetic_mapping()
    ds = _jitter_dataset(split)
    seen_small = seen_large = False
    for epoch in range(1, 4):
        for p in range(4):
            ds.set_pass(epoch, p)
            for idx in range(len(ds)):
                image_index, crop_index = divmod(idx, 2)
                crop = ds.crop_plan(image_index)[crop_index]
                img, mask = ds[idx]
                ref_img, ref_mask = _reference_crop(split[image_index], crop, mapping)
                assert img.shape == (3, CROP, CROP) and mask.shape == (CROP, CROP) and mask.dtype == torch.int64
                assert torch.equal(mask, ref_mask), crop                  # maske tanımla birebir aynı
                # bilinear: box ile yeniden örnekleme tam görüntü + kırpma ile aynı (yuvarlama payı)
                diff = (img - ref_img).abs()
                levels = diff * torch.tensor(config.IMAGE_STD).view(3, 1, 1) * 255.0   # 0..255 gri seviye
                assert float(levels.max()) <= 3.0 and float(levels.mean()) < 0.05, (crop, float(levels.max()))
                seen_small |= crop["scale"] < 0.5
                seen_large |= crop["scale"] > 0.5
    assert seen_small and seen_large


def test_small_scale_pads_bottom_with_void_and_keeps_ids_valid():
    split, mapping = _split(1), synthetic_mapping()
    ds = _jitter_dataset(split, 0.375, 0.375)
    ds.set_pass(1, 0)
    img, mask = ds[0]
    hs = int(round(H * 0.375))                                   # 384
    assert (mask[hs:] == 0).all()                                # doldurma bölgesi void (loss'a girmez)
    assert (mask[:hs] > 0).float().mean() > 0.5
    valid_ids = set(np.unique(mapping.lut).tolist())
    assert set(torch.unique(mask).tolist()) <= valid_ids
    assert torch.isfinite(img).all()


def test_image_and_mask_stay_aligned_after_scaling_and_flip():
    """Görüntü rengi maske bloğunun ID'sini kodlar; blok içi piksellerde renk ve etiket uyuşmalı."""
    mapping = synthetic_mapping()
    rng = np.random.default_rng(3)
    block = 64
    ids = rng.integers(1, 40, size=(H // block, W // block))   # fine 1..39 -> legacy birebir (renk-etiket eşsiz)
    mask_arr = np.kron(ids, np.ones((block, block), dtype=np.int64)).astype(np.uint8)
    palette = rng.integers(0, 256, size=(96, 3)).astype(np.uint8)
    sample = {"image": Image.fromarray(palette[mask_arr]), "label": Image.fromarray(mask_arr)}
    ds = _jitter_dataset(FakeSplit([sample]))
    mean = torch.tensor(config.IMAGE_MEAN).view(3, 1, 1)
    std = torch.tensor(config.IMAGE_STD).view(3, 1, 1)
    legacy_palette = {int(mapping.lut[fine]): [palette[fine].astype(np.int64)] for fine in range(1, 40)}
    for epoch in range(1, 5):
        for p in range(4):
            ds.set_pass(epoch, p)
            for idx in range(2):
                img, mask = ds[idx]
                rgb = torch.round((img * std + mean) * 255).long().permute(1, 2, 0).numpy()
                m = mask.numpy()
                # blok sınırlarından uzak pikseller: 5x5 komşulukta tek etiket
                interior = (m > 0)
                for dy in (-2, 0, 2):
                    for dx in (-2, 0, 2):
                        interior &= np.roll(np.roll(m, dy, 0), dx, 1) == m
                ys, xs = np.nonzero(interior)
                pick = rng.choice(len(ys), size=min(300, len(ys)), replace=False)
                ok = 0
                for y, x in zip(ys[pick], xs[pick]):
                    candidates = legacy_palette[int(m[y, x])]
                    ok += min(np.abs(rgb[y, x] - c).max() for c in candidates) <= 2
                assert ok / len(pick) > 0.99, (epoch, p, idx, ok / len(pick))


def test_scale_jitter_requires_augmented_half_res_layout():
    split = _split(1)
    _expect(ValueError, lambda: ScaledCropDataset(split, synthetic_mapping(), crop_size=CROP, image_scale=0.5,
                                                  augment=False, scale_jitter=(0.375, 0.75)))
    _expect(ValueError, lambda: _jitter_dataset(split, 0.8, 0.6))
    _expect(ValueError, lambda: _jitter_dataset(split, 0.2, 0.75))   # 2048*0.2 < 512: yatay crop sığmaz


# ---------------------------------------------------------------------------
# 3) Konfigürasyon
# ---------------------------------------------------------------------------

def _load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


ALLOWED_DIFF = {"experiment_name", "checkpoint_dir", "output_dir", "notes", "scale_jitter", "scale_jitter_min",
                "scale_jitter_max", "site_metrics", "track_peak_vram", "save_final_epoch_snapshot"}


def test_jitter_config_differs_from_control_only_in_scale_and_monitoring():
    control = TrainingConfig.from_json(CONTROL_CONFIG).to_dict()
    jitter = TrainingConfig.from_json(JITTER_CONFIG).to_dict()
    differing = {k for k in control if control[k] != jitter[k]}
    assert differing <= ALLOWED_DIFF, differing - ALLOWED_DIFF
    assert jitter["scale_jitter"] is True
    assert (jitter["scale_jitter_min"], jitter["scale_jitter_max"]) == (0.375, 0.75)
    assert jitter["site_metrics"] and jitter["save_final_epoch_snapshot"]
    assert jitter["reset_selection_state"] is False and jitter["seed"] == 42
    assert jitter["init_checkpoint"] == "checkpoints_half_res_geo_aug/best_model.pth"


def test_seed43_config_differs_from_seed42_only_in_seed_and_paths():
    a = TrainingConfig.from_json(JITTER_CONFIG).to_dict()
    b = _load_json(JITTER_SEED43_CONFIG)
    differing = {k for k in a if a[k] != b.get(k, a[k])} | (set(b) - set(a))
    assert differing <= {"experiment_name", "checkpoint_dir", "output_dir", "notes", "seed"}, differing
    assert b["seed"] == 43


def test_config_validation_rejects_bad_jitter_settings():
    base = TrainingConfig.from_json(JITTER_CONFIG).to_dict()
    for change in ({"scale_jitter_min": 0.8}, {"augmentation": False}, {"sampler": "rfs"},
                   {"scale_jitter_min": 0.0}):
        _expect(ValueError, lambda change=change: TrainingConfig(**{**base, **change}).validate())


def _checkpoint(cfg, model):
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max")
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    progress = {"epoch": 2, "data_steps": 0, "optimizer_steps": 0, "amp_skipped_steps": 0,
                "best_miou": 0.1, "best_epoch": 2, "patience_counter": 0, "history": []}
    state = build_checkpoint_state(model, optimizer, scheduler, scaler, cfg, cfg.build_validation_method(), progress)
    return state, optimizer, scheduler, scaler


def test_old_checkpoints_without_jitter_fields_still_resume_and_jitter_change_is_rejected():
    control_cfg = TrainingConfig.from_json(CONTROL_CONFIG)
    model = nn.Linear(4, 2)
    state, optimizer, scheduler, scaler = _checkpoint(control_cfg, model)
    for key in ("scale_jitter", "scale_jitter_min", "scale_jitter_max"):
        assert key in state["config"]
        state["config"].pop(key)                                  # eski checkpoint: alanlar yok
    assert restore_checkpoint_state(state, model, optimizer, scheduler, scaler, control_cfg)["epoch"] == 2
    jitter_cfg = TrainingConfig(**{**control_cfg.to_dict(), "scale_jitter": True})
    _expect(ValueError, lambda: restore_checkpoint_state(state, model, optimizer, scheduler, scaler, jitter_cfg))


def test_run_training_with_scale_jitter_end_to_end_on_cpu():
    import tempfile

    import pandas as pd

    from reefseg.training import run_training
    from test_half_resolution import PixelwiseModel

    with tempfile.TemporaryDirectory() as tmp:
        base = TrainingConfig.from_json(JITTER_CONFIG).to_dict()
        cfg = TrainingConfig(**{**base, "checkpoint_dir": str(Path(tmp) / "c"), "output_dir": str(Path(tmp) / "o"),
                                "init_checkpoint": "", "max_epochs": 1, "passes_per_epoch": 1,
                                "expected_steps_per_epoch": 4, "site_metrics": False, "track_peak_vram": False,
                                "log_every": 0, "amp_dtype": "none"}).validate()
        val = FakeSplit([synthetic_sample(9)[0]], split="validation")
        summary = run_training(cfg, _split(2), val, synthetic_mapping(), "cpu", resume=False, model=PixelwiseModel())
        history = pd.read_csv(cfg.history_file)
        assert summary["epochs_completed"] == 1 and history["epoch_steps"].tolist() == [4]
        for column in ("train_loss", "val_loss", "mIoU", "mean_dice", "pixel_accuracy"):
            assert np.isfinite(history[column]).all(), column
        saved = torch.load(cfg.latest_checkpoint_file, map_location="cpu", weights_only=False)
        assert saved["config"]["scale_jitter"] is True and saved["config"]["scale_jitter_min"] == 0.375
        assert (cfg.checkpoint_path / "epoch_001_model.pth").is_file()       # save_final_epoch_snapshot


if __name__ == "__main__":
    tests = [obj for name, obj in sorted(globals().items()) if name.startswith("test_") and callable(obj)]
    for test in tests:
        test()
        print("PASS", test.__name__)
    print(f"{len(tests)} test geçti.")
