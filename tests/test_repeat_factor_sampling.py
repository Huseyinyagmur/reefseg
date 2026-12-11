"""18. deney (Repeat Factor Sampling) için CPU testleri.

Gerçek veri seti ve GPU gerekmez; sentetik veri kullanılır. İki test, varsa gerçek dosyaları
YALNIZCA OKUR: E18 ön analizinin sayım matrisi ve E15 epoch 58 checkpoint'i.

Çalıştırma (proje kökünden; eğitim sürerken GPU'yu gizle):
    PowerShell: $env:CUDA_VISIBLE_DEVICES='-1'; .venv\\Scripts\\python.exe tests\\test_repeat_factor_sampling.py
"""

import math
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS_DIR.parent / "src"))
sys.path.insert(0, str(TESTS_DIR))

from reefseg import config  # noqa: E402
from reefseg.model import file_sha256  # noqa: E402
from reefseg.sampling import (  # noqa: E402
    RepeatFactorCropSampler,
    compute_class_presence,
    decode_crop_index,
    encode_crop_index,
    repeat_factors,
    systematic_counts,
)
from reefseg.training import (  # noqa: E402
    ImageGroupedCropSampler,
    ScaledCropDataset,
    TrainingConfig,
    build_checkpoint_state,
    build_train_loader,
    light_geo_crop_plan,
    restore_checkpoint_state,
    run_training,
    virtual_epoch_indices,
)
from test_half_res_geo_aug import coordinate_split, decode_x, geo_dataset  # noqa: E402
from test_half_resolution import FakeSplit, PixelwiseModel, _expect, synthetic_mapping  # noqa: E402

RFS_CONFIG_PATH = config.CONFIGS_DIR / "half_res_rfs.json"
CONTROL_CONFIG_PATH = config.CONFIGS_DIR / "half_res_aspp_control.json"
ANALYSIS_COUNTS = config.PROJECT_ROOT / "outputs" / "half_res_rfs" / "analysis" / "train_val_class_pixel_counts.npz"
E15_CHECKPOINT = config.PROJECT_ROOT / "checkpoints_half_res_geo_aug" / "best_model.pth"


# ---------------------------------------------------------------------------
# 1) Repeat factor hesabı
# ---------------------------------------------------------------------------

def _presence():
    """4 görüntü x 3 sınıf. f = [1.0, 0.5, 0.25]."""
    return np.array([[1, 1, 1],
                     [1, 1, 0],
                     [1, 0, 0],
                     [1, 0, 0]], dtype=bool)


def test_class_and_image_repeat_factors_match_lvis_formula_with_max():
    r_img, r_cls, freq = repeat_factors(_presence(), threshold=1.0, aggregation="max", max_repeat=4.0)
    np.testing.assert_allclose(freq, [1.0, 0.5, 0.25])
    np.testing.assert_allclose(r_cls, [1.0, math.sqrt(2), 2.0])
    # Birden fazla nadir sınıf içeren görüntü: en büyük sınıf faktörü (çarpım veya ortalama değil)
    np.testing.assert_allclose(r_img, [2.0, math.sqrt(2), 1.0, 1.0])


def test_threshold_below_all_frequencies_gives_uniform_factors():
    r_img, r_cls, _ = repeat_factors(_presence(), threshold=0.2, aggregation="max", max_repeat=4.0)
    np.testing.assert_allclose(r_cls, 1.0)
    np.testing.assert_allclose(r_img, 1.0)


def test_max_repeat_caps_factors_and_absent_classes_and_empty_images_get_one():
    presence = np.array([[1, 0], [0, 0], [0, 0], [0, 0]] * 25, dtype=bool)  # sınıf 0: f=0.25, sınıf 1: hiç yok
    r_img, r_cls, _ = repeat_factors(presence, threshold=16.0, aggregation="max", max_repeat=3.0)
    assert r_cls[0] == 3.0 and r_cls[1] == 1.0       # sqrt(16/0.25)=8 -> 3 ile sınırlanır; yok sınıf -> 1
    assert r_img.max() == 3.0 and r_img.min() == 1.0  # boş görüntü -> 1


def test_repeat_factor_arguments_are_validated():
    _expect(ValueError, lambda: repeat_factors(_presence(), threshold=0.0))
    _expect(ValueError, lambda: repeat_factors(_presence(), threshold=0.1, aggregation="prod"))
    _expect(ValueError, lambda: repeat_factors(_presence(), threshold=0.1, max_repeat=0.5))
    _expect(ValueError, lambda: repeat_factors(np.zeros((0, 3), dtype=bool), threshold=0.1))


def test_real_train_counts_reproduce_preanalysis_numbers():
    """Ön analizdeki t=0.1 sonuçları: 15 sınıf r>1, görüntülerin %47.65'i r>1, r_max 3.245."""
    if not ANALYSIS_COUNTS.is_file():
        print("  (analiz dosyası yok, atlandı)")
        return
    before = file_sha256(ANALYSIS_COUNTS)
    counts = np.load(ANALYSIS_COUNTS)["train_half"]
    r_img, r_cls, _ = repeat_factors(counts[:, 1:] > 0, threshold=0.1, aggregation="max", max_repeat=4.0)
    assert counts.shape == (config.EXPECTED_SPLIT_SIZES["train"], config.NUM_CLASSES)
    assert int((r_cls > 1).sum()) == 15
    assert abs(100 * (r_img > 1).mean() - 47.654) < 0.01
    assert abs(r_img.max() - 3.245) < 1e-3
    assert file_sha256(ANALYSIS_COUNTS) == before


# ---------------------------------------------------------------------------
# 2) Sabit bütçeli systematic resampling
# ---------------------------------------------------------------------------

def test_systematic_counts_sum_exactly_and_stay_within_floor_ceil():
    weights = np.array([1.0, 3.245, 1.7, 1.0, 2.2, 1.0, 1.0])
    expected = len(weights) * weights / weights.sum()
    for seed in range(200):
        counts = systematic_counts(weights, total=len(weights), rng=np.random.default_rng(seed))
        assert counts.sum() == len(weights)
        assert np.all(counts >= np.floor(expected)) and np.all(counts <= np.ceil(expected))


def test_systematic_counts_are_unbiased():
    weights = np.array([1.0, 3.0, 1.5, 1.0, 2.5])
    expected = 10 * weights / weights.sum()
    mean = np.mean([systematic_counts(weights, 10, np.random.default_rng(s)) for s in range(4000)], axis=0)
    np.testing.assert_allclose(mean, expected, atol=0.05)


def test_uniform_weights_select_every_image_exactly_once():
    counts = systematic_counts(np.ones(9), total=9, rng=np.random.default_rng(3))
    assert counts.tolist() == [1] * 9


# ---------------------------------------------------------------------------
# 3) Sampler: uzunluk, determinizm, frekanslar
# ---------------------------------------------------------------------------

R_SMALL = np.array([1.0, 1.0, 1.0, 3.0, 1.0, 2.0, 1.0, 1.0])


def _rfs_sampler(r=R_SMALL, crops=2, seed=42):
    return RepeatFactorCropSampler(r, crops_per_image=crops, seed=seed)


def _decoded_pass(sampler, epoch):
    sampler.set_epoch(epoch)
    return [decode_crop_index(i, len(sampler) // sampler.crops_per_image, sampler.crops_per_image)
            for i in sampler]


def test_index_encoding_round_trips_and_occurrence_zero_is_the_old_index():
    for occ in range(3):
        for img in range(5):
            for crop in range(2):
                idx = encode_crop_index(img, crop, occ, num_images=5, crops_per_image=2)
                assert decode_crop_index(idx, 5, 2) == (img, crop, occ)
    assert encode_crop_index(4, 1, 0, num_images=5, crops_per_image=2) == 4 * 2 + 1


def test_pass_length_equals_grouped_sampler_length():
    sampler = _rfs_sampler()
    grouped = ImageGroupedCropSampler(len(R_SMALL) * 2, 2)
    assert len(sampler) == len(grouped) == len(R_SMALL) * 2
    for epoch in range(1, 30):
        sampler.set_epoch(epoch)
        assert len(list(sampler)) == len(sampler)


def test_each_draw_yields_all_its_crops_consecutively():
    for epoch in range(1, 20):
        order = _decoded_pass(_rfs_sampler(), epoch)
        for k in range(0, len(order), 2):
            (img_a, crop_a, occ_a), (img_b, crop_b, occ_b) = order[k], order[k + 1]
            assert (img_a, occ_a) == (img_b, occ_b) and {crop_a, crop_b} == {0, 1}
        draws = Counter((img, occ) for img, _, occ in order)
        assert all(n == 2 for n in draws.values())                      # her çekimin 2 crop'u
        per_image = Counter(img for img, occ in draws)
        for img, n in per_image.items():
            assert sorted(occ for i, occ in draws if i == img) == list(range(n))  # occ = 0..n-1


def test_sampling_is_deterministic_per_seed_and_pass_and_changes_across_passes():
    a, b = _rfs_sampler(), _rfs_sampler()
    for epoch in (1, 2, 17):
        a.set_epoch(epoch); b.set_epoch(epoch)
        assert list(a) == list(b)
    a.set_epoch(1); first = list(a)
    a.set_epoch(2); assert list(a) != first
    c = _rfs_sampler(seed=7); c.set_epoch(1)
    assert list(c) != first


def test_virtual_epoch_indices_are_reproducible_for_resume():
    s1, s2 = _rfs_sampler(), _rfs_sampler()
    assert virtual_epoch_indices(s1, 5, 4) == virtual_epoch_indices(s2, 5, 4)


def test_selection_frequencies_follow_repeat_factors():
    r = np.array([1.0, 1.0, 3.0, 1.0, 2.0, 1.0, 1.5, 1.0, 1.0, 1.0])
    sampler = _rfs_sampler(r=r)
    draws = np.zeros(len(r))
    passes = 3000
    for epoch in range(1, passes + 1):
        for img, crop, occ in _decoded_pass(sampler, epoch):
            if crop == 0:
                draws[img] += 1
    expected = passes * len(r) * r / r.sum()
    np.testing.assert_allclose(draws / expected, 1.0, atol=0.03)


def test_uniform_factors_reduce_to_a_full_permutation_each_pass():
    sampler = _rfs_sampler(r=np.ones(6))
    for epoch in range(1, 10):
        sampler.set_epoch(epoch)
        order = list(sampler)
        assert sorted(order) == list(range(12))    # occ hep 0: eski indeks uzayı


def test_sampler_verify_pass_accepts_its_own_order_and_reports_summary():
    sampler = _rfs_sampler()
    sampler.set_epoch(3)
    summary = sampler.verify_pass()
    assert summary["draws"] == len(R_SMALL)
    assert summary["steps"] == len(sampler)
    assert summary["max_occurrence"] >= 1          # r=3 görüntüsü pass'te 2 veya 3 kez


def test_sampler_rejects_bad_repeat_factors():
    _expect(ValueError, lambda: RepeatFactorCropSampler(np.array([1.0, 0.5]), 2))
    _expect(ValueError, lambda: RepeatFactorCropSampler(np.array([1.0, np.nan]), 2))
    _expect(ValueError, lambda: RepeatFactorCropSampler(np.array([]), 2))


# ---------------------------------------------------------------------------
# 4) Dataset: tekrarlanan görüntü farklı crop/flip alır; occ=0 eskisiyle aynı
# ---------------------------------------------------------------------------

def test_crop_plan_with_occurrence_zero_is_bit_identical_to_old_call():
    for epoch in (1, 7):
        for pass_index in range(4):
            for img in range(20):
                old = light_geo_crop_plan(42, epoch, pass_index, 4, img, 1024, 512)
                new = light_geo_crop_plan(42, epoch, pass_index, 4, img, 1024, 512, occurrence=0)
                assert old == new


def test_repeated_occurrences_get_different_crops_and_grid_is_only_for_first_occurrence():
    from reefseg.training import grid_pass_for_image
    grid_like = 0
    differing = 0
    for img in range(40):
        grid_pass = grid_pass_for_image(42, 3, img, 4)
        first = light_geo_crop_plan(42, 3, grid_pass, 4, img, 1024, 512, occurrence=0)
        assert [left for left, _ in first] == [0, 512]                       # occ=0: ızgara geçişi korunur
        repeat = light_geo_crop_plan(42, 3, grid_pass, 4, img, 1024, 512, occurrence=1)
        grid_like += [left for left, _ in repeat] == [0, 512]
        for left, _ in repeat:
            assert 0 <= left <= 512
        p0 = light_geo_crop_plan(42, 3, 1, 4, img, 1024, 512, occurrence=0)
        p1 = light_geo_crop_plan(42, 3, 1, 4, img, 1024, 512, occurrence=1)
        p2 = light_geo_crop_plan(42, 3, 1, 4, img, 1024, 512, occurrence=2)
        differing += (p0 != p1) and (p1 != p2) and (p0 != p2)
        assert p1 == light_geo_crop_plan(42, 3, 1, 4, img, 1024, 512, occurrence=1)  # tekrar üretilebilir
    assert differing == 40
    assert grid_like == 0      # tekrarlar ızgara geçişinde bile rastgele crop alır (1/257² olasılık hariç)


def test_dataset_decodes_occurrence_and_returns_a_different_crop_for_repeats():
    dataset = geo_dataset(coordinate_split(3), passes=4)
    dataset.set_pass(2, 1)
    n, crops = 3, dataset.crops_per_image
    for img in range(n):
        base = dataset[encode_crop_index(img, 0, 0, n, crops)]
        old = dataset[img * crops + 0]
        assert torch.equal(base[0], old[0]) and torch.equal(base[1], old[1])   # occ=0: eski davranış
        rep = dataset[encode_crop_index(img, 0, 1, n, crops)]
        plan0 = light_geo_crop_plan(42, 2, 1, 4, img, 1024, 512, occurrence=0)[0]
        plan1 = light_geo_crop_plan(42, 2, 1, 4, img, 1024, 512, occurrence=1)[0]
        xs = decode_x(rep[0])[0]                                               # (H, W) -> ilk satır
        left, flip = plan1
        expected = np.arange(left, left + 512)[::-1] if flip else np.arange(left, left + 512)
        np.testing.assert_array_equal(xs, expected)                            # occ=1 kendi planını kullanır
        if plan0 != plan1:
            assert not torch.equal(base[0], rep[0])


def test_dataset_rejects_occurrence_without_augmentation():
    split = coordinate_split(2)
    dataset = ScaledCropDataset(split, synthetic_mapping(), crop_size=512, image_scale=1.0, augment=False)
    _expect(ValueError, lambda: dataset[encode_crop_index(0, 0, 1, 2, dataset.crops_per_image)])


# ---------------------------------------------------------------------------
# 5) Veri sızıntısı: RFS frekansı yalnızca train maskelerinden
# ---------------------------------------------------------------------------

def _label_split(class_columns, split="train", width=64, height=32):
    """Her görüntüde verilen fine ID'ler birer sütun şeridi olarak bulunur (geri kalan void)."""
    samples = []
    for ids in class_columns:
        mask = np.zeros((height, width), dtype=np.uint8)
        for k, fine_id in enumerate(ids):
            mask[:, 8 * k:8 * k + 8] = fine_id
        samples.append({"image": Image.fromarray(np.zeros((height, width, 3), dtype=np.uint8)),
                        "label": Image.fromarray(mask)})
    return FakeSplit(samples, split=split)


def test_class_presence_is_computed_from_train_masks_at_training_scale():
    split = _label_split([[1, 2], [1], [3], []])          # synthetic_mapping: fine k -> legacy k (k<=39)
    presence = compute_class_presence(split, synthetic_mapping(), image_scale=0.5)
    assert presence.shape == (4, config.NUM_SEMANTIC_CLASSES) and presence.dtype == bool
    assert presence[:, 0].tolist() == [True, True, False, False]
    assert presence[:, 1].tolist() == [True, False, False, False]
    assert presence[:, 2].tolist() == [False, False, True, False]
    assert presence[:, 3:].sum() == 0                     # void (ID 0) hiçbir sınıfa sayılmaz


def test_class_presence_rejects_validation_and_test_splits():
    for name in ("validation", "test"):
        _expect(PermissionError, lambda: compute_class_presence(_label_split([[1]], split=name),
                                                                synthetic_mapping(), image_scale=1.0))


def test_class_presence_rejects_wrong_train_size_when_expected_is_given():
    _expect(ValueError, lambda: compute_class_presence(_label_split([[1], [2]]), synthetic_mapping(), 1.0,
                                                       expected_images=1790))


def test_build_train_loader_rfs_uses_only_the_train_split_it_receives():
    cfg = _rfs_cfg_small()
    _expect(PermissionError, lambda: build_train_loader(cfg, coordinate_split(2, "validation"), synthetic_mapping()))
    dataset, sampler, loader = build_train_loader(cfg, coordinate_split(3), synthetic_mapping())
    assert isinstance(sampler, RepeatFactorCropSampler)
    assert len(loader) == 3 * 2


# ---------------------------------------------------------------------------
# 6) Konfigürasyon ve geriye dönük uyumluluk
# ---------------------------------------------------------------------------

def _rfs_cfg_small(**changes):
    base = TrainingConfig.from_json(RFS_CONFIG_PATH).to_dict()
    tmp = Path(tempfile.mkdtemp())
    base.update({"image_scale": 1.0, "expected_steps_per_epoch": 0, "amp_dtype": "none", "log_every": 0,
                 "validation_method": {**base["validation_method"], "input_scale": 1.0},
                 "checkpoint_dir": str(tmp / "ckpt"), "output_dir": str(tmp / "out"), "init_checkpoint": ""})
    base.update(changes)
    return TrainingConfig(**base).validate()


def test_default_config_keeps_grouped_sampler():
    for path in (config.HALF_RESOLUTION_CONFIG_PATH, config.CONFIGS_DIR / "half_res_geo_aug.json", CONTROL_CONFIG_PATH):
        cfg = TrainingConfig.from_json(path)
        assert cfg.sampler == "grouped"
        _, sampler, _ = build_train_loader(cfg.__class__(**{**cfg.to_dict(), "image_scale": 1.0,
                                                            "validation_method": {**cfg.validation_method,
                                                                                  "input_scale": 1.0}}),
                                           coordinate_split(2), synthetic_mapping())
        assert type(sampler) is ImageGroupedCropSampler


def test_rfs_config_matches_experiment_design_and_differs_from_control_only_in_sampler():
    rfs = TrainingConfig.from_json(RFS_CONFIG_PATH)
    control = TrainingConfig.from_json(CONTROL_CONFIG_PATH)
    assert rfs.sampler == "rfs" and rfs.rfs_threshold == 0.1 and rfs.rfs_aggregation == "max"
    assert rfs.rfs_max_repeat == 4.0 and rfs.rfs_min_pixels == 1
    assert rfs.init_checkpoint == "checkpoints_half_res_geo_aug/best_model.pth"   # E15 epoch 58
    assert rfs.expected_steps_per_epoch == 14320 and rfs.passes_per_epoch == 4
    assert rfs.augmentation and rfs.architecture == "unet"
    allowed = {"experiment_name", "checkpoint_dir", "output_dir", "notes",
               "sampler", "rfs_threshold", "rfs_aggregation", "rfs_max_repeat", "rfs_min_pixels"}
    a, b = rfs.to_dict(), control.to_dict()
    differing = {k for k in a if a[k] != b[k]}
    assert differing <= allowed, differing - allowed
    assert "sampler" in differing


def test_rfs_config_is_validated():
    _expect(ValueError, lambda: _rfs_cfg_small(sampler="weighted"))
    _expect(ValueError, lambda: _rfs_cfg_small(augmentation=False))        # tekrarlar aynı crop'u alırdı
    _expect(ValueError, lambda: _rfs_cfg_small(rfs_threshold=0.0))
    _expect(ValueError, lambda: _rfs_cfg_small(rfs_aggregation="mean"))
    _expect(ValueError, lambda: _rfs_cfg_small(rfs_max_repeat=0.9))
    _expect(ValueError, lambda: _rfs_cfg_small(rfs_min_pixels=0))


def test_old_grouped_checkpoint_without_sampler_fields_still_resumes():
    """E17 kontrolü gibi eski checkpoint'ler (sampler alanları yok) varsayılan 'grouped' ile sürer."""
    cfg = _rfs_cfg_small(sampler="grouped")
    model = PixelwiseModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=cfg.scheduler_factor,
                                                           patience=cfg.scheduler_patience, min_lr=cfg.min_lr)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    progress = {"epoch": 3, "data_steps": 0, "optimizer_steps": 0, "amp_skipped_steps": 0,
                "best_miou": 0.1, "best_epoch": 2, "patience_counter": 1, "history": []}
    state = build_checkpoint_state(model, optimizer, scheduler, scaler, cfg, cfg.build_validation_method(), progress)
    for key in ("sampler", "rfs_threshold", "rfs_aggregation", "rfs_max_repeat", "rfs_min_pixels"):
        state["config"].pop(key)
    state["sampler_state"].pop("kind", None)
    restored = restore_checkpoint_state(state, model, optimizer, scheduler, scaler, cfg)
    assert restored["epoch"] == 3


def test_e15_epoch58_checkpoint_is_a_valid_rfs_start_and_is_only_read():
    if not E15_CHECKPOINT.is_file():
        print("  (E15 checkpoint yok, atlandı)")
        return
    before = file_sha256(E15_CHECKPOINT)
    state = torch.load(E15_CHECKPOINT, map_location="cpu", weights_only=False)
    rfs = TrainingConfig.from_json(RFS_CONFIG_PATH)
    assert int(state["epoch"]) == 58
    for key in ("image_scale", "crop_size", "passes_per_epoch", "seed", "learning_rate", "weight_decay"):
        assert state["config"][key] == getattr(rfs, key), key
    del state
    assert file_sha256(E15_CHECKPOINT) == before


# ---------------------------------------------------------------------------
# 7) Uçtan uca: RFS ile eğitim, adım sayısı, checkpoint ve resume
# ---------------------------------------------------------------------------

def test_run_training_with_rfs_keeps_step_count_records_factors_and_resumes():
    split = coordinate_split(3)
    cfg = _rfs_cfg_small(max_epochs=2, passes_per_epoch=2, expected_steps_per_epoch=3 * 2 * 2,
                         early_stopping_patience=10)
    run_training(cfg, split, coordinate_split(1, "validation"), synthetic_mapping(), "cpu", model=PixelwiseModel())
    history = pd.read_csv(cfg.history_file)
    assert history["epoch_steps"].tolist() == [12, 12]

    factors = pd.read_csv(cfg.output_path / "rfs_image_repeat_factors.csv")
    assert len(factors) == 3 and (factors["repeat_factor"] >= 1).all()
    state = torch.load(cfg.latest_checkpoint_file, map_location="cpu", weights_only=False)
    assert state["sampler_state"]["kind"] == "rfs"
    assert len(state["sampler_state"]["repeat_factor_sha256"]) == 64

    # Aynı konfigürasyon ve aynı train maskeleriyle resume: faktör özeti tutar, hata yok
    run_training(cfg, split, coordinate_split(1, "validation"), synthetic_mapping(), "cpu",
                 resume=True, model=PixelwiseModel())
    assert pd.read_csv(cfg.history_file)["epoch"].tolist() == [1, 2]
    # Sampler türü değişirse resume reddedilir
    message = _error_message(ValueError, lambda: run_training(
        TrainingConfig(**{**cfg.to_dict(), "sampler": "grouped"}).validate(), split, coordinate_split(1, "validation"),
        synthetic_mapping(), "cpu", resume=True, model=PixelwiseModel()))
    assert "sampler" in message


def _error_message(error_type, fn):
    try:
        fn()
    except error_type as error:
        return str(error)
    raise AssertionError(f"{error_type.__name__} bekleniyordu.")


def test_resume_rejects_changed_training_masks():
    split = coordinate_split(3)
    cfg = _rfs_cfg_small(max_epochs=1, passes_per_epoch=1, early_stopping_patience=10)
    run_training(cfg, split, coordinate_split(1, "validation"), synthetic_mapping(), "cpu", model=PixelwiseModel())
    other = _label_split([[1, 2, 3]] * 3, width=1024, height=512)   # farklı maskeler -> farklı faktör özeti
    message = _error_message(ValueError, lambda: run_training(cfg, other, coordinate_split(1, "validation"),
                                                              synthetic_mapping(), "cpu", resume=True,
                                                              model=PixelwiseModel()))
    assert "RFS tekrar faktörleri" in message


if __name__ == "__main__":
    tests = [obj for name, obj in sorted(globals().items()) if name.startswith("test_") and callable(obj)]
    for test in tests:
        test()
        print("PASS", test.__name__)
    print(f"{len(tests)} test geçti.")
