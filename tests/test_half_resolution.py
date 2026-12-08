"""Half-resolution eğitim altyapısının CPU testleri (sentetik veri, gerçek veri seti ve GPU gerekmez).

Çalıştırma (proje kökünden, GPU'yu gizleyerek):
    PowerShell: $env:CUDA_VISIBLE_DEVICES=''; .venv\\Scripts\\python.exe tests\\test_half_resolution.py
veya pytest kuruluysa:
    .venv\\Scripts\\python.exe -m pytest tests -q
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from reefseg import config  # noqa: E402
from reefseg.data import (  # noqa: E402
    ClassMapping,
    assert_not_test_split,
    image_to_tensor,
    load_sample_tensors,
    load_split,
    mask_to_tensor,
    resize_image,
    resize_mask,
    scaled_size,
)
from reefseg.evaluation import evaluate_method  # noqa: E402
from reefseg.inference import InferenceMethod, predict_labels, upsample_probabilities  # noqa: E402
from reefseg.losses import combined_loss  # noqa: E402
from reefseg.model import GroupNormUNet  # noqa: E402
from reefseg.training import (  # noqa: E402
    ImageGroupedCropSampler,
    ScaledCropDataset,
    TrainingConfig,
    build_checkpoint_state,
    capture_rng_state,
    check_steps_per_epoch,
    crop_boxes,
    global_pass_index,
    optimizer_update_count,
    restore_checkpoint_state,
    run_training,
    steps_per_virtual_epoch,
    train_one_epoch,
    virtual_epoch_indices,
)

ORIGINAL_SIZE = (2048, 1024)  # PIL (genişlik, yükseklik)
HALF_SIZE = (1024, 512)
BLOCK = 8                      # maske 8x8 bloklardan oluşur -> 2x nearest küçültme kesin bilinir


# ---------------------------------------------------------------------------
# Sentetik veri
# ---------------------------------------------------------------------------

def synthetic_mapping():
    """95 fine ID -> 39 legacy ID (her legacy sınıf en az bir kez kullanılır)."""
    fine_to_legacy = {fine: ((fine - 1) % 39) + 1 for fine in range(1, 96)}
    lut = np.zeros(256, dtype=np.uint8)
    for fine, legacy in fine_to_legacy.items():
        lut[fine] = legacy
    return ClassMapping(fine_to_legacy, {i: f"class {i}" for i in range(1, 40)}, lut)


def synthetic_block_ids(seed):
    """(128, 256) blok ID'leri: 0 (void) ve 1..95 fine ID'ler."""
    rng = np.random.default_rng(seed)
    ids = rng.integers(1, 96, size=(ORIGINAL_SIZE[1] // BLOCK, ORIGINAL_SIZE[0] // BLOCK))
    ids[rng.random(ids.shape) < 0.1] = 0  # bloklerin ~%10'u void
    return ids.astype(np.uint8)


def synthetic_sample(seed):
    block_ids = synthetic_block_ids(seed)
    mask_array = np.kron(block_ids, np.ones((BLOCK, BLOCK), dtype=np.uint8))  # (1024, 2048)
    rng = np.random.default_rng(seed + 100)
    image_array = rng.integers(0, 256, size=(ORIGINAL_SIZE[1], ORIGINAL_SIZE[0], 3), dtype=np.uint8)
    return {"image": Image.fromarray(image_array), "label": Image.fromarray(mask_array)}, block_ids


class FakeSplit:
    """Hugging Face split'inin kullanılan arayüzü: len, indeksleme, .split adı."""

    def __init__(self, samples, split="train"):
        self.samples = samples
        self.split = split

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[int(index)]


def fake_split(num_images=2, split="train"):
    return FakeSplit([synthetic_sample(seed)[0] for seed in range(num_images)], split=split)


class PixelwiseModel(nn.Module):
    """1x1 konvolüsyon: bağlam kullanmaz, 40 kanal üretir."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.conv = nn.Conv2d(3, config.NUM_CLASSES, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


# ---------------------------------------------------------------------------
# 1-5) Yeniden boyutlandırma ve maske ID'leri
# ---------------------------------------------------------------------------

def test_scaled_size():
    assert scaled_size(ORIGINAL_SIZE, 0.5) == HALF_SIZE
    assert scaled_size(ORIGINAL_SIZE, 1.0) == ORIGINAL_SIZE
    try:
        scaled_size((1001, 1024), 0.5)
    except ValueError:
        pass
    else:
        raise AssertionError("Kesirli boyut hata vermeliydi.")


def test_image_resize_bilinear():
    sample, _ = synthetic_sample(0)
    resized = resize_image(sample["image"], HALF_SIZE)
    assert resized.size == HALF_SIZE and resized.mode == "RGB"

    constant = Image.new("RGB", ORIGINAL_SIZE, (40, 120, 200))
    resized_constant = np.asarray(resize_image(constant, HALF_SIZE))
    assert (resized_constant == np.array([40, 120, 200], dtype=np.uint8)).all(), "Sabit renk korunmalı"

    # Bilinear (antialias) ortalamayı korur: global ortalama 1 gri seviyeden az değişmeli
    original_mean = np.asarray(sample["image"], dtype=np.float64).mean(axis=(0, 1))
    resized_mean = np.asarray(resized, dtype=np.float64).mean(axis=(0, 1))
    assert np.abs(original_mean - resized_mean).max() < 1.0

    tensor = image_to_tensor(resized)
    assert tuple(tensor.shape) == (3, HALF_SIZE[1], HALF_SIZE[0]) and tensor.dtype == torch.float32


def test_mask_resize_nearest_is_exact_and_creates_no_new_ids():
    sample, block_ids = synthetic_sample(1)
    resized = resize_mask(sample["label"], HALF_SIZE)
    resized_array = np.asarray(resized)
    expected = np.kron(block_ids, np.ones((BLOCK // 2, BLOCK // 2), dtype=np.uint8))

    assert resized.size == HALF_SIZE and resized.mode == "L"
    assert np.array_equal(resized_array, expected), "Nearest küçültme blok ID'lerini birebir korumalı"
    assert set(np.unique(resized_array)) <= set(np.unique(np.asarray(sample["label"])))


def test_mapped_mask_contains_only_valid_ids():
    mapping = synthetic_mapping()
    sample, block_ids = synthetic_sample(2)
    mapped = mask_to_tensor(resize_mask(sample["label"], HALF_SIZE), mapping)
    values = set(torch.unique(mapped).tolist())
    assert mapped.dtype == torch.int64
    assert values <= set(range(0, 40)), f"Geçersiz ID: {values - set(range(40))}"
    expected = mapping.lut[np.kron(block_ids, np.ones((4, 4), dtype=np.uint8))]
    assert np.array_equal(mapped.numpy(), expected)


def test_void_id_zero_is_preserved():
    mapping = synthetic_mapping()
    sample, block_ids = synthetic_sample(3)
    mapped = mask_to_tensor(resize_mask(sample["label"], HALF_SIZE), mapping).numpy()
    void_expected = np.kron(block_ids == 0, np.ones((4, 4), dtype=bool))
    assert block_ids.min() == 0, "Sentetik maskede void bulunmalı"
    assert np.array_equal(mapped == 0, void_expected), "Void pikselleri birebir korunmalı"
    original_void_ratio = (np.asarray(sample["label"]) == 0).mean()
    assert abs((mapped == 0).mean() - original_void_ratio) < 1e-12


# ---------------------------------------------------------------------------
# 6-7) Crop boyutu ve kapsama
# ---------------------------------------------------------------------------

def test_crop_boxes_are_512_and_cover_image_exactly_once():
    for size, expected_count in [(HALF_SIZE, 2), (ORIGINAL_SIZE, 8)]:
        boxes = crop_boxes(size, 512)
        coverage = np.zeros((size[1], size[0]), dtype=np.int32)
        for left, top, right, bottom in boxes:
            assert (right - left, bottom - top) == (512, 512)
            coverage[top:bottom, left:right] += 1
        assert len(boxes) == expected_count
        assert (coverage == 1).all(), "Her piksel tam bir kez kapsanmalı"


def test_scaled_crop_dataset_shapes_and_reconstruction():
    mapping = synthetic_mapping()
    split = fake_split(2)
    dataset = ScaledCropDataset(split, mapping, crop_size=512, image_scale=0.5, cache_images=2)
    assert dataset.scaled_size == HALF_SIZE and dataset.crops_per_image == 2 and len(dataset) == 4

    image_rows, mask_rows = [], []
    for crop_index in range(dataset.crops_per_image):
        image, mask = dataset[crop_index]                      # görüntü 0'ın crop'ları
        assert tuple(image.shape) == (3, 512, 512) and tuple(mask.shape) == (512, 512)
        image_rows.append(image)
        mask_rows.append(mask)
    stitched_image = torch.cat(image_rows, dim=2)               # (3, 512, 1024)
    stitched_mask = torch.cat(mask_rows, dim=1)                 # (512, 1024)

    expected_image = image_to_tensor(resize_image(split[0]["image"], HALF_SIZE))
    expected_mask = mask_to_tensor(resize_mask(split[0]["label"], HALF_SIZE), mapping)
    assert torch.equal(stitched_image, expected_image)
    assert torch.equal(stitched_mask, expected_mask)


def test_full_resolution_dataset_matches_baseline_crop_layout():
    dataset = ScaledCropDataset(fake_split(1), synthetic_mapping(), crop_size=512, image_scale=1.0)
    assert dataset.crops_per_image == 8
    for crop_index, box in enumerate(dataset.boxes):            # 12. notebook: row=k//4, col=k%4
        row, col = divmod(crop_index, 4)
        assert box == (col * 512, row * 512, col * 512 + 512, row * 512 + 512)


def test_sampler_visits_every_crop_once_per_epoch():
    sampler = ImageGroupedCropSampler(dataset_size=10, crops_per_image=2, seed=42)
    for epoch in (1, 2):
        sampler.set_epoch(epoch)
        order = list(sampler)
        assert sorted(order) == list(range(10))
        for i in range(0, 10, 2):                               # aynı görüntünün crop'ları art arda
            assert order[i] // 2 == order[i + 1] // 2


# ---------------------------------------------------------------------------
# 7b) Sanal epoch: 4 geçiş × 3.580 crop = 14.320 adım
# ---------------------------------------------------------------------------

TRAIN_IMAGES, CROPS_PER_IMAGE, PASSES, EXPECTED_STEPS = 1790, 2, 4, 14320


def test_global_pass_index_is_unique_and_matches_baseline_for_one_pass():
    seen = [global_pass_index(e, p, PASSES) for e in range(1, 74) for p in range(PASSES)]
    assert seen == list(range(1, 73 * PASSES + 1))                    # her geçiş farklı tohum
    assert [global_pass_index(e, 0, 1) for e in range(1, 10)] == list(range(1, 10))  # nb12 ile aynı
    _expect(ValueError, lambda: global_pass_index(1, PASSES, PASSES))


def test_virtual_epoch_visits_every_crop_exactly_four_times():
    num_crops = TRAIN_IMAGES * CROPS_PER_IMAGE
    sampler = ImageGroupedCropSampler(num_crops, CROPS_PER_IMAGE, seed=42)
    for epoch in (1, 2, 73):
        passes = virtual_epoch_indices(sampler, epoch, PASSES)
        assert len(passes) == PASSES and sum(len(p) for p in passes) == EXPECTED_STEPS
        for order in passes:
            assert sorted(order) == list(range(num_crops))            # geçiş başına tam 1 kez
            assert all(order[i] // 2 == order[i + 1] // 2 for i in range(0, num_crops, 2))
        counts = np.bincount(np.concatenate(passes), minlength=num_crops)
        assert counts.min() == counts.max() == PASSES                 # sanal epoch başına tam 4 kez
        assert len({tuple(p) for p in passes}) == PASSES              # geçiş sıraları birbirinden farklı
    epoch1 = virtual_epoch_indices(sampler, 1, PASSES)
    assert all(a != b for a, b in zip(epoch1, virtual_epoch_indices(sampler, 2, PASSES)))


def test_steps_per_epoch_check():
    base = TrainingConfig.from_json(config.HALF_RESOLUTION_CONFIG_PATH).to_dict()
    loader = list(range(TRAIN_IMAGES * CROPS_PER_IMAGE))              # len() = 3.580 batch (bs=1)
    cfg = TrainingConfig(**base)
    assert steps_per_virtual_epoch(loader, cfg.passes_per_epoch) == EXPECTED_STEPS
    assert check_steps_per_epoch(cfg, loader) == EXPECTED_STEPS
    _expect(ValueError, lambda: check_steps_per_epoch(cfg, loader[:-1]))
    _expect(ValueError, lambda: check_steps_per_epoch(TrainingConfig(**{**base, "passes_per_epoch": 3}), loader))
    _expect(ValueError, lambda: TrainingConfig(**{**base, "passes_per_epoch": 0}).validate())


class _RecordingDataset(torch.utils.data.Dataset):
    """Küçük sentetik crop'lar; hangi indekslerin okunduğunu kaydeder."""

    def __init__(self, size):
        g = torch.Generator().manual_seed(0)
        self.images = torch.randn(size, 3, 16, 16, generator=g)
        self.masks = torch.randint(0, config.NUM_CLASSES, (size, 16, 16), generator=g)
        self.visits = []

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        self.visits.append(int(idx))
        return self.images[idx], self.masks[idx]


def _tiny_loop_parts(base, num_crops=12, amp_scaler=False, **overrides):
    """train_one_epoch'u CPU'da sayım/sıra açısından sınamak için minik parçalar (gerçek veri yok)."""
    cfg = TrainingConfig(**{**base, "log_every": 0, **overrides})
    dataset = _RecordingDataset(num_crops)
    sampler = ImageGroupedCropSampler(num_crops, CROPS_PER_IMAGE, seed=cfg.seed)
    loader = torch.utils.data.DataLoader(dataset, batch_size=1, sampler=sampler)
    model = nn.Conv2d(3, config.NUM_CLASSES, 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scaler = torch.amp.GradScaler("cpu", enabled=amp_scaler)
    return cfg, dataset, sampler, loader, model, optimizer, scaler


def test_train_one_epoch_runs_four_passes_and_counts_steps():
    base = TrainingConfig.from_json(config.HALF_RESOLUTION_CONFIG_PATH).to_dict()
    cfg, dataset, sampler, loader, model, optimizer, scaler = _tiny_loop_parts(base, expected_steps_per_epoch=48)
    out = train_one_epoch(model, loader, sampler, optimizer, scaler, cfg, torch.device("cpu"), epoch=3)
    assert out["epoch_steps"] == 48 and out["passes"] == PASSES and out["steps_per_pass"] == "12/12/12/12"
    assert out["amp_skipped_steps"] == 0 and out["optimizer_updates"] == 48 == optimizer_update_count(optimizer)
    assert dataset.visits == [i for p in virtual_epoch_indices(sampler, 3, PASSES) for i in p]  # aynı tohumlar
    assert np.bincount(dataset.visits).tolist() == [PASSES] * 12

    cfg_b, _, sampler_b, loader_b, model_b, optimizer_b, scaler_b = _tiny_loop_parts(base, expected_steps_per_epoch=47)
    _expect(RuntimeError, lambda: train_one_epoch(model_b, loader_b, sampler_b, optimizer_b, scaler_b,
                                                   cfg_b, torch.device("cpu"), epoch=1))


# ---------------------------------------------------------------------------
# 7c) Resume: optimizer, scheduler, early stopping, RNG ve sampler durumu
# ---------------------------------------------------------------------------

def _resume_objects(cfg):
    torch.manual_seed(0)
    model = nn.Linear(4, 3)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=cfg.scheduler_factor, patience=cfg.scheduler_patience, min_lr=cfg.min_lr)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    return model, optimizer, scheduler, scaler


def _rng_draws():
    import random
    return random.random(), float(np.random.rand()), float(torch.rand(1))


def test_resume_restores_optimizer_scheduler_early_stopping_rng_and_sampler():
    base = TrainingConfig.from_json(config.HALF_RESOLUTION_CONFIG_PATH).to_dict()
    cfg = TrainingConfig(**base)
    method = cfg.build_validation_method()
    model, optimizer, scheduler, scaler = _resume_objects(cfg)

    for step in range(5):                                             # birkaç Adam adımı
        optimizer.zero_grad()
        model(torch.randn(2, 4)).pow(2).sum().backward()
        optimizer.step()
    for miou in (0.10, 0.12, 0.11, 0.11, 0.11, 0.11, 0.11, 0.11):     # 6 kötü epoch -> LR yarıya iner
        scheduler.step(miou)
    assert optimizer.param_groups[0]["lr"] == cfg.learning_rate * cfg.scheduler_factor

    # 5 başarılı Adam güncellemesi + 2 AMP atlaması = 7 veri adımı (sayaçlar Adam durumuyla tutarlı olmalı)
    progress = {"epoch": 8, "data_steps": 7, "optimizer_steps": 5, "amp_skipped_steps": 2,
                "best_miou": 0.12, "best_epoch": 2,
                "patience_counter": 6, "history": [{"epoch": e, "optimizer_steps": e * EXPECTED_STEPS}
                                                   for e in range(1, 9)]}
    state = build_checkpoint_state(model, optimizer, scheduler, scaler, cfg, method, progress)
    assert "cuda" not in state["rng_state"]                           # CPU eğitiminde CUDA'ya dokunulmaz
    assert state["sampler_state"]["next_global_pass"] == global_pass_index(9, 0, PASSES) == 33

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "latest_model.pth"
        torch.save(state, path)
        expected_draws = _rng_draws()                                 # kayıttan hemen sonraki RNG çıktıları
        loaded = torch.load(path, map_location="cpu", weights_only=False)

    _rng_draws(); _rng_draws()                                        # RNG'yi bilerek ilerlet
    model2, optimizer2, scheduler2, scaler2 = _resume_objects(cfg)
    with torch.no_grad():
        model2.weight.add_(1.0)
    restored = restore_checkpoint_state(loaded, model2, optimizer2, scheduler2, scaler2, cfg)

    assert _rng_draws() == expected_draws                             # python / numpy / torch RNG
    assert restored == progress                                       # adım, best, early stopping, history
    for p, q in zip(model.parameters(), model2.parameters()):
        assert torch.equal(p, q)
    s1, s2 = optimizer.state_dict(), optimizer2.state_dict()
    assert s1["param_groups"] == s2["param_groups"]
    for k in s1["state"]:
        for name in ("exp_avg", "exp_avg_sq", "step"):
            assert torch.equal(torch.as_tensor(s1["state"][k][name]), torch.as_tensor(s2["state"][k][name]))
    assert scheduler.state_dict() == scheduler2.state_dict()
    assert scheduler2.num_bad_epochs == scheduler.num_bad_epochs and scheduler2.best == scheduler.best

    # Resume sonrası ilk geçiş, kesintisiz eğitimdeki 9. sanal epoch'un ilk geçişiyle aynı sırayı verir
    sampler = ImageGroupedCropSampler(20, CROPS_PER_IMAGE, seed=cfg.seed)
    sampler.set_epoch(restored_next := loaded["sampler_state"]["next_global_pass"])
    assert list(sampler) == virtual_epoch_indices(
        ImageGroupedCropSampler(20, CROPS_PER_IMAGE, seed=cfg.seed), restored["epoch"] + 1, PASSES)[0]
    assert restored_next == 33


def test_resume_rejects_changed_config_or_sampler_state():
    base = TrainingConfig.from_json(config.HALF_RESOLUTION_CONFIG_PATH).to_dict()
    cfg = TrainingConfig(**base)
    model, optimizer, scheduler, scaler = _resume_objects(cfg)
    progress = {"epoch": 3, "data_steps": 0, "optimizer_steps": 0, "amp_skipped_steps": 0,
                "best_miou": 0.1, "best_epoch": 3,
                "patience_counter": 0, "history": []}
    state = build_checkpoint_state(model, optimizer, scheduler, scaler, cfg, cfg.build_validation_method(), progress)

    for change in ({"passes_per_epoch": 2}, {"learning_rate": 2e-4}, {"image_scale": 0.75},
                   {"early_stopping_patience": 20}, {"seed": 7}):
        other = TrainingConfig(**{**base, **change})
        _expect(ValueError, lambda: restore_checkpoint_state(state, *_resume_objects(other), other))

    lying = {**state, "optimizer_steps": 3 * EXPECTED_STEPS}       # optimizer durumu 0 güncelleme diyor
    _expect(ValueError, lambda: restore_checkpoint_state(lying, *_resume_objects(cfg), cfg))
    broken = {**state, "sampler_state": {**state["sampler_state"], "next_global_pass": 5}}
    _expect(ValueError, lambda: restore_checkpoint_state(broken, *_resume_objects(cfg), cfg))
    # notes / log_every gibi deneyi etkilemeyen alanlar resume'u engellemez
    ok = TrainingConfig(**{**base, "notes": "farklı not", "log_every": 100})
    assert restore_checkpoint_state(state, *_resume_objects(ok), ok)["epoch"] == 3


def test_amp_skipped_steps_are_not_counted_as_optimizer_updates():
    """NaN üreten crop'larda GradScaler optimizer.step'i atlar; bu adımlar güncelleme sayılmaz."""
    base = TrainingConfig.from_json(config.HALF_RESOLUTION_CONFIG_PATH).to_dict()
    cfg, dataset, sampler, loader, model, optimizer, scaler = _tiny_loop_parts(
        base, amp_scaler=True, expected_steps_per_epoch=48)
    dataset.images[5] = float("nan")                                  # crop 5 -> NaN loss -> inf/NaN gradyan
    weight_before = model.weight.detach().clone()
    out = train_one_epoch(model, loader, sampler, optimizer, scaler, cfg, torch.device("cpu"), epoch=1)

    assert out["epoch_steps"] == 48                                   # veri adımı: her crop geçiş başına 1 kez
    assert out["amp_skipped_steps"] == PASSES                         # crop 5, 4 geçişte 4 kez atlandı
    assert out["optimizer_updates"] == 48 - PASSES == optimizer_update_count(optimizer)
    assert torch.isfinite(model.weight).all() and not torch.equal(model.weight, weight_before)

    # Her adım NaN ise hiçbir güncelleme yoktur -> eğitim hata ile durur
    cfg2, ds2, sampler2, loader2, model2, opt2, scaler2 = _tiny_loop_parts(
        base, amp_scaler=True, expected_steps_per_epoch=48)
    ds2.images[:] = float("nan")
    _expect(RuntimeError, lambda: train_one_epoch(model2, loader2, sampler2, opt2, scaler2, cfg2,
                                                   torch.device("cpu"), epoch=1))


def test_sampler_order_is_reproducible_after_resume_and_independent_of_global_rng():
    import random
    num_crops = TRAIN_IMAGES * CROPS_PER_IMAGE
    uninterrupted = [virtual_epoch_indices(ImageGroupedCropSampler(num_crops, CROPS_PER_IMAGE, seed=42), e, PASSES)
                     for e in (1, 2, 3)]
    # 2. sanal epoch'tan sonra "kesilip" yeni süreçte yeni sampler ile devam; global RNG bilerek bozulur
    random.seed(999); np.random.seed(999); torch.manual_seed(999)
    resumed_sampler = ImageGroupedCropSampler(num_crops, CROPS_PER_IMAGE, seed=42)
    assert virtual_epoch_indices(resumed_sampler, 3, PASSES) == uninterrupted[2]
    all_passes = [tuple(p) for epoch in uninterrupted for p in epoch]
    assert len(set(all_passes)) == len(all_passes) == 12               # 12 geçişin hepsi farklı sıra
    for order in all_passes:
        assert sorted(order) == list(range(num_crops))


def test_validation_for_model_selection_must_be_sliding_window():
    base = TrainingConfig.from_json(config.HALF_RESOLUTION_CONFIG_PATH).to_dict()
    for mode in ("full", "tiles"):
        cfg = TrainingConfig(**{**base, "validation_method": {**base["validation_method"], "mode": mode}})
        _expect(ValueError, cfg.validate)


# ---------------------------------------------------------------------------
# 8-9) Validation: orijinal maske ve tahminin orijinal çözünürlüğe taşınması
# ---------------------------------------------------------------------------

def test_validation_sample_keeps_original_resolution_mask():
    mapping = synthetic_mapping()
    split = fake_split(1, split="validation")
    image, mask = load_sample_tensors(split, 0, mapping, image_scale=0.5)
    assert tuple(image.shape) == (3, 512, 1024)
    assert tuple(mask.shape) == (1024, 2048)
    assert torch.equal(mask, mask_to_tensor(split[0]["label"], mapping)), "Maske küçültülmemeli"

    image_full, mask_full = load_sample_tensors(split, 0, mapping)       # varsayılan: önceki davranış
    assert tuple(image_full.shape) == (3, 1024, 2048) and torch.equal(mask_full, mask)


def test_upsample_probabilities_to_original_resolution():
    probs = torch.full((39, 512, 1024), 0.001)
    probs[2, :, :512] = 0.9      # sol yarı: sınıf 3
    probs[6, :, 512:] = 0.9      # sağ yarı: sınıf 7
    probs = probs / probs.sum(dim=0, keepdim=True)

    upsampled = upsample_probabilities(probs, (1024, 2048))
    labels = upsampled.argmax(dim=0) + 1
    assert tuple(upsampled.shape) == (39, 1024, 2048)
    assert torch.allclose(upsampled.sum(dim=0), torch.ones(1024, 2048), atol=1e-5)
    assert (labels[:, :1024] == 3).all() and (labels[:, 1024:] == 7).all()
    assert upsample_probabilities(probs, (512, 1024)) is probs, "Aynı boyutta değişiklik olmamalı"


def test_predict_labels_half_resolution_returns_original_size():
    model = PixelwiseModel().eval()
    method = InferenceMethod("half", "sliding", window=512, stride=256, input_scale=0.5)
    image_half = torch.randn(3, 512, 1024)
    labels, used_fallback = predict_labels(model, image_half, method, amp_dtype=None, output_size=(1024, 2048))
    assert tuple(labels.shape) == (1024, 2048) and not used_fallback
    assert labels.min() >= 1 and labels.max() <= 39


def test_half_resolution_evaluation_uses_original_masks():
    mapping = synthetic_mapping()
    split = fake_split(2, split="validation")
    method = InferenceMethod("half", "sliding", window=512, stride=256, input_scale=0.5)
    result = evaluate_method(PixelwiseModel().eval(), split, mapping, method, "cpu", amp_dtype=None, progress_every=0)

    expected_valid = sum(int((mask_to_tensor(split[i]["label"], mapping) > 0).sum()) for i in range(len(split)))
    metrics = result.metrics
    assert metrics["valid_pixels"] == expected_valid, "Metrik orijinal çözünürlükteki maske üzerinden hesaplanmalı"
    assert result.per_image_confusion.shape == (2, 39, 39)
    assert 0.0 <= metrics["mIoU"] <= 1.0


# ---------------------------------------------------------------------------
# 10) Model ve kayıp
# ---------------------------------------------------------------------------

def test_model_outputs_40_channels_for_512_crop():
    model = GroupNormUNet().eval()
    with torch.inference_mode():
        out = model(torch.randn(1, 3, 512, 512))
    assert tuple(out.shape) == (1, 40, 512, 512)
    assert sum(p.numel() for p in model.parameters()) == 7_764_328


def test_loss_ignores_void_pixels():
    torch.manual_seed(0)
    logits = torch.randn(1, 40, 16, 16)
    targets = torch.randint(1, 40, (1, 16, 16))
    targets[:, :4, :] = 0
    loss_a, _, _ = combined_loss(logits, targets)
    logits_b = logits.clone()
    logits_b[:, :, :4, :] = torch.randn(1, 40, 4, 16) * 10     # yalnızca void piksellerini değiştir
    loss_b, _, _ = combined_loss(logits_b, targets)
    assert torch.isfinite(loss_a) and torch.allclose(loss_a, loss_b)


# ---------------------------------------------------------------------------
# 11) Test split koruması ve konfigürasyon disiplini
# ---------------------------------------------------------------------------

def _expect(error_type, fn):
    try:
        fn()
    except error_type:
        return
    raise AssertionError(f"{error_type.__name__} bekleniyordu.")


def test_test_split_cannot_enter_training_or_validation():
    _expect(PermissionError, lambda: load_split("test"))  # veri seti yüklenmeden önce reddedilir
    _expect(PermissionError, lambda: assert_not_test_split(FakeSplit([], split="test")))

    base = TrainingConfig.from_json(config.HALF_RESOLUTION_CONFIG_PATH).to_dict()
    _expect(ValueError, lambda: TrainingConfig(**{**base, "train_split": "test"}).validate())
    _expect(ValueError, lambda: TrainingConfig(**{**base, "validation_split": "test"}).validate())


def test_half_resolution_config_keeps_baseline_settings():
    cfg = TrainingConfig.from_json(config.HALF_RESOLUTION_CONFIG_PATH)
    assert cfg.image_scale == 0.5 and cfg.crop_size == 512 and cfg.batch_size == 1
    assert cfg.learning_rate == 1e-4 and cfg.weight_decay == 1e-5
    assert cfg.ce_weight == 0.5 and cfg.dice_weight == 0.5
    assert cfg.scheduler_patience == 5 and cfg.early_stopping_patience == 15 and cfg.max_epochs == 73
    assert cfg.passes_per_epoch == 4 and cfg.expected_steps_per_epoch == 14320
    assert cfg.max_epochs * cfg.expected_steps_per_epoch == 1_045_360   # baseline'ın toplam adımı (73 × 14.320)
    assert not (cfg.augmentation or cfg.class_weights or cfg.pretrained)
    method = cfg.build_validation_method()
    assert (method.mode, method.window, method.stride, method.weighting, method.input_scale) == \
        ("sliding", 512, 256, "gaussian", 0.5)
    assert cfg.checkpoint_path == (config.PROJECT_ROOT / "checkpoints_half_resolution").resolve()
    assert cfg.output_path == (config.PROJECT_ROOT / "outputs" / "half_resolution").resolve()


def test_config_rejects_protected_dirs_and_unsupported_options():
    base = TrainingConfig.from_json(config.HALF_RESOLUTION_CONFIG_PATH).to_dict()
    _expect(PermissionError, lambda: TrainingConfig(**{**base, "checkpoint_dir": "checkpoints_groupnorm_full"}).validate())
    _expect(PermissionError, lambda: TrainingConfig(**{**base, "output_dir": "outputs/inference_comparison"}).validate())
    # augmentation artık destekleniyor (15. deney); sınıf ağırlığı ve pretrained hâlâ reddedilir
    _expect(NotImplementedError, lambda: TrainingConfig(**{**base, "class_weights": True}).validate())
    _expect(NotImplementedError, lambda: TrainingConfig(**{**base, "pretrained": True}).validate())
    mismatch = {**base, "validation_method": {**base["validation_method"], "input_scale": 1.0}}
    _expect(ValueError, lambda: TrainingConfig(**mismatch).validate())


def test_run_training_refuses_to_overwrite_existing_checkpoint():
    base = TrainingConfig.from_json(config.HALF_RESOLUTION_CONFIG_PATH).to_dict()
    with tempfile.TemporaryDirectory() as tmp:
        cfg = TrainingConfig(**{**base, "checkpoint_dir": str(Path(tmp) / "ckpt"),
                                "output_dir": str(Path(tmp) / "out")}).validate()
        cfg.checkpoint_path.mkdir(parents=True)
        cfg.best_checkpoint_file.write_bytes(b"onceki deney")
        # Eğitim başlamadan, ilk kontrolde reddedilmeli
        _expect(FileExistsError, lambda: run_training(cfg, fake_split(1), fake_split(1, "validation"),
                                                     synthetic_mapping(), "cpu", resume=False))
        assert cfg.best_checkpoint_file.read_bytes() == b"onceki deney"
        assert not cfg.history_file.exists()


if __name__ == "__main__":
    tests = [obj for name, obj in sorted(globals().items()) if name.startswith("test_") and callable(obj)]
    for test in tests:
        test()
        print("PASS", test.__name__)
    print(f"{len(tests)} test geçti.")
    print("CUDA başlatıldı mı:", torch.cuda.is_initialized())
