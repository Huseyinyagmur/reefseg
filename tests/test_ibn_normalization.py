"""19. deney (shallow IBN normalizasyonu) testleri.

CPU testleri sentetik veri kullanır. Gerçek E15 checkpoint'i varsa YALNIZCA OKUNUR ve
dosyanın değişmediği doğrulanır. GPU testleri (AMP, VRAM) CUDA yoksa atlanır.

Çalıştırma (proje kökünden):
    PowerShell: .venv\\Scripts\\python.exe tests\\test_ibn_normalization.py
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS_DIR.parent / "src"))
sys.path.insert(0, str(TESTS_DIR))

from reefseg import config  # noqa: E402
from reefseg.data import image_paths, site_of_path  # noqa: E402
from reefseg.evaluation import site_metrics  # noqa: E402
from reefseg.losses import combined_loss  # noqa: E402
from reefseg.metrics import metrics_from_confusion  # noqa: E402
from reefseg.model import (  # noqa: E402
    IBN_POSITIONS,
    NORMALIZATIONS,
    GroupNormUNet,
    GroupNormUNetASPP,
    ShallowIBNorm,
    build_model,
    count_parameters,
    file_sha256,
    load_model_from_checkpoint,
)
from reefseg.training import (  # noqa: E402
    TrainingConfig,
    build_checkpoint_state,
    build_optimizer,
    build_scheduler,
    initialize_from_checkpoint,
    reset_selection_state,
    restore_checkpoint_state,
    run_training,
)
from test_half_res_geo_aug import coordinate_sample  # noqa: E402
from test_half_resolution import FakeSplit, _expect, synthetic_mapping  # noqa: E402

IBN_CONFIG = config.CONFIGS_DIR / "half_res_ibn.json"
IBN_CONTROL_CONFIG = config.CONFIGS_DIR / "half_res_ibn_control.json"
OLD_CONTROL_CONFIG = config.CONFIGS_DIR / "half_res_aspp_control.json"
E15_CHECKPOINT = config.PROJECT_ROOT / "checkpoints_half_res_geo_aug" / "best_model.pth"
CUDA = torch.cuda.is_available()


class PathSplit(FakeSplit):
    """FakeSplit + Hugging Face 'image' sütunundaki dosya adları (site bilgisi için)."""

    def __init__(self, samples, paths, split="train"):
        super().__init__(samples, split=split)
        self.image_paths = list(paths)


def _norm_modules(model):
    return {name: m for name, m in model.named_modules() if isinstance(m, (nn.GroupNorm, ShallowIBNorm))}


def _gn_ibn_pair(seed=0):
    """Aynı ağırlıklara sahip (gn, ibn) U-Net çifti."""
    torch.manual_seed(seed)
    gn = build_model("unet").eval()
    ibn = build_model("unet", normalization="ibn").eval()
    ibn.load_state_dict(gn.state_dict(), strict=True)
    return gn, ibn


# ---------------------------------------------------------------------------
# 1. GN modu: eski modelle birebir aynı
# ---------------------------------------------------------------------------

def test_gn_is_default_and_identical_to_old_model():
    assert NORMALIZATIONS == ("gn", "ibn")
    torch.manual_seed(0)
    old = GroupNormUNet().eval()
    torch.manual_seed(0)
    new = build_model("unet", normalization="gn").eval()
    torch.manual_seed(0)
    default = build_model("unet").eval()
    for model in (new, default):
        assert list(model.state_dict()) == list(old.state_dict())
        for (k, a), b in zip(old.state_dict().items(), model.state_dict().values()):
            assert torch.equal(a, b), k
        assert all(type(m) is nn.GroupNorm and m.num_groups == config.GROUPS for m in _norm_modules(model).values())
    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        assert torch.equal(old(x), new(x)) and torch.equal(old(x), default(x))


# ---------------------------------------------------------------------------
# 2-3. IBN: kanal bölünmesi, parametre şekilleri, matematiksel eşdeğerlik
# ---------------------------------------------------------------------------

def test_ibn_replaces_only_enc1_first_norm_with_half_split():
    # İlk deney: IBN-a, yalnızca enc1 DoubleConv'unun ilk normu (enc1'in ikinci normu ve enc2..decoder GN)
    assert IBN_POSITIONS == (("enc1", "first"),)
    model = build_model("unet", normalization="ibn")
    norms = _norm_modules(model)
    ibn = {name: m for name, m in norms.items() if isinstance(m, ShallowIBNorm)}
    assert sorted(ibn) == ["encoder.enc1.double_conv.1"]
    m = ibn["encoder.enc1.double_conv.1"]
    assert m.num_channels == 32 and m.instance_channels == 16
    assert m.gn_groups == 16 // (32 // config.GROUPS) == 4
    assert m.weight.shape == m.bias.shape == (32,)
    assert type(model.encoder.enc1.double_conv[4]) is nn.GroupNorm
    assert all(type(x) is nn.GroupNorm for x in (model.encoder.enc2.double_conv[1], model.encoder.enc2.double_conv[4]))
    rest = {name: m for name, m in norms.items() if name not in ibn}
    assert len(rest) == len(_norm_modules(GroupNormUNet())) - 1
    assert all(type(m) is nn.GroupNorm and m.num_groups == config.GROUPS for m in rest.values())
    # Kanal sayıları ve topoloji değişmez
    gn = GroupNormUNet()
    assert [(n, tuple(p.shape)) for n, p in gn.named_parameters()] == \
           [(n, tuple(p.shape)) for n, p in model.named_parameters()]
    assert count_parameters(model) == count_parameters(gn) == 7_764_328


def test_shallow_ibn_matches_instance_norm_and_original_group_norm():
    torch.manual_seed(0)
    for channels in (32, 64):
        norm = ShallowIBNorm(channels)
        with torch.no_grad():
            norm.weight.uniform_(0.5, 1.5)
            norm.bias.uniform_(-0.5, 0.5)
        x = torch.randn(2, channels, 16, 24) * 3 + 1
        y = norm(x)
        h = channels // 2
        expected_in = F.instance_norm(x[:, :h], weight=norm.weight[:h], bias=norm.bias[:h], eps=norm.eps)
        assert torch.allclose(y[:, :h], expected_in, atol=1e-5)
        # İkinci yarı: orijinal GroupNorm(8, C) ile aynı gruplar -> aynı çıktı
        gn = nn.GroupNorm(config.GROUPS, channels)
        gn.load_state_dict({"weight": norm.weight.detach(), "bias": norm.bias.detach()})
        assert torch.allclose(y[:, h:], gn(x)[:, h:], atol=1e-5)
        # Instance yarısı (affine'siz) her görüntü ve kanal için ortalama 0, varyans 1
        plain = ShallowIBNorm(channels)
        z = plain(x)[:, :h]
        assert torch.allclose(z.mean(dim=(2, 3)), torch.zeros(2, h), atol=1e-5)
        assert torch.allclose(z.var(dim=(2, 3), unbiased=False), torch.ones(2, h), atol=1e-3)
    _expect(ValueError, lambda: ShallowIBNorm(36))     # 8 gruba bölünemez


def test_ibn_state_dict_keys_and_shapes_equal_gn():
    gn, ibn = GroupNormUNet().state_dict(), build_model("unet", normalization="ibn").state_dict()
    assert list(gn) == list(ibn)
    assert all(gn[k].shape == ibn[k].shape for k in gn)
    norm_sd = ShallowIBNorm(32).state_dict()
    assert sorted(norm_sd) == ["bias", "weight"] and sorted(nn.GroupNorm(8, 32).state_dict()) == ["bias", "weight"]


def test_ibn_works_with_aspp_architecture_too():
    model = build_model("unet_aspp", normalization="ibn")
    assert isinstance(model, GroupNormUNetASPP)
    assert sum(isinstance(m, ShallowIBNorm) for m in model.modules()) == 1
    _expect(ValueError, lambda: build_model("unet", normalization="bn"))


# ---------------------------------------------------------------------------
# 4. Strict checkpoint yükleme
# ---------------------------------------------------------------------------

def test_gn_state_loads_strictly_into_ibn_and_changes_only_shallow_statistics():
    gn, ibn = _gn_ibn_pair()
    result = ibn.load_state_dict(gn.state_dict(), strict=True)
    assert not result.missing_keys and not result.unexpected_keys
    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        out_gn, out_ibn = gn(x), ibn(x)
    assert out_ibn.shape == out_gn.shape == (1, config.NUM_CLASSES, 64, 64)
    assert torch.isfinite(out_ibn).all() and not torch.equal(out_gn, out_ibn)


def test_real_e15_checkpoint_strict_loads_into_ibn():
    if not E15_CHECKPOINT.is_file():
        print("    (atlandı: E15 checkpoint yok)")
        return
    hash_before = file_sha256(E15_CHECKPOINT)
    state = torch.load(E15_CHECKPOINT, map_location="cpu", weights_only=False)
    assert state["config"].get("normalization", "gn") == "gn" and state["epoch"] == 58
    model = build_model("unet", normalization="ibn")
    sd = state["model_state_dict"]
    assert list(sd) == list(model.state_dict())
    assert all(sd[k].shape == v.shape for k, v in model.state_dict().items())
    result = model.load_state_dict(sd, strict=True)
    assert not result.missing_keys and not result.unexpected_keys
    e15, _ = load_model_from_checkpoint(E15_CHECKPOINT)

    model.eval()
    torch.manual_seed(0)
    x = torch.randn(1, 3, 512, 512)
    with torch.no_grad():
        out_ibn, out_gn = model(x), e15(x)
    assert out_ibn.shape == (1, config.NUM_CLASSES, 512, 512) and out_ibn.dtype == torch.float32
    assert torch.isfinite(out_ibn).all()
    agree = (out_ibn[:, 1:].argmax(1) == out_gn[:, 1:].argmax(1)).float().mean().item()
    print(f"    E15 -> IBN, rastgele girdide argmax uyumu: {agree:.3f} (başlangıç sıçraması göstergesi)")

    # Eğitim başlatma yolu: strict yükleme, tek Adam grubu, LR/scheduler E15'ten
    cfg = TrainingConfig.from_json(IBN_CONFIG)
    model2 = build_model(cfg.architecture, normalization=cfg.normalization)
    optimizer = build_optimizer(model2, cfg)
    scheduler = build_scheduler(optimizer, cfg)
    progress = initialize_from_checkpoint(E15_CHECKPOINT, model2, optimizer, scheduler,
                                          torch.amp.GradScaler("cuda", enabled=False), cfg)
    assert progress["epoch"] == 58 and abs(progress["best_miou"] - 0.23781545797512796) < 1e-12
    assert len(optimizer.param_groups) == 1 and optimizer.param_groups[0]["lr"] == 5e-5
    assert len(optimizer.state_dict()["state"]) == len(list(model2.parameters()))
    for (name, p_ref), p in zip(e15.named_parameters(), model2.parameters()):
        assert torch.equal(p_ref, p), name
    assert file_sha256(E15_CHECKPOINT) == hash_before


def test_initialize_and_resume_reject_wrong_normalization_direction():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        cfg_gn = _small_cfg(tmp, "gn")
        cfg_ibn = _small_cfg(tmp, "ibn")
        model = build_model("unet", normalization="ibn")
        opt = build_optimizer(model, cfg_ibn)
        sch = build_scheduler(opt, cfg_ibn)
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        progress = {"epoch": 4, "data_steps": 4, "optimizer_steps": 0, "amp_skipped_steps": 4,
                    "best_miou": 0.1, "best_epoch": 2, "patience_counter": 0, "history": []}
        state = build_checkpoint_state(model, opt, sch, scaler, cfg_ibn, cfg_ibn.build_validation_method(), progress)
        assert state["config"]["normalization"] == "ibn"
        path = tmp / "ibn.pth"
        torch.save(state, path)
        # ibn -> gn başlatma reddedilir
        gn = build_model("unet")
        opt_gn = build_optimizer(gn, cfg_gn)
        _expect(ValueError, lambda: initialize_from_checkpoint(path, gn, opt_gn, build_scheduler(opt_gn, cfg_gn),
                                                               scaler, cfg_gn))
        # resume farklı normalizasyonla reddedilir, aynısıyla kabul edilir
        _expect(ValueError, lambda: restore_checkpoint_state(state, gn, opt_gn, build_scheduler(opt_gn, cfg_gn),
                                                             scaler, cfg_gn))
        model2 = build_model("unet", normalization="ibn")
        opt2 = build_optimizer(model2, cfg_ibn)
        restored = restore_checkpoint_state(state, model2, opt2, build_scheduler(opt2, cfg_ibn), scaler, cfg_ibn)
        assert restored["epoch"] == 4


def test_old_checkpoint_without_normalization_field_resumes_as_gn():
    cfg = TrainingConfig.from_json(OLD_CONTROL_CONFIG)
    assert cfg.normalization == "gn" and not cfg.site_metrics and not cfg.track_peak_vram
    assert not cfg.reset_selection_state and not cfg.save_final_epoch_snapshot
    model = build_model("unet")
    opt = build_optimizer(model, cfg)
    sch = build_scheduler(opt, cfg)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    progress = {"epoch": 70, "data_steps": 70 * 14320, "optimizer_steps": 0, "amp_skipped_steps": 70 * 14320,
                "best_miou": 0.24, "best_epoch": 65, "patience_counter": 5, "history": []}
    state = build_checkpoint_state(model, opt, sch, scaler, cfg, cfg.build_validation_method(), progress)
    for key in ("normalization", "site_metrics", "track_peak_vram", "reset_selection_state",
                "save_final_epoch_snapshot"):
        del state["config"][key]                     # 19. deneyden önce yazılmış checkpoint
    model2 = build_model("unet")
    opt2 = build_optimizer(model2, cfg)
    assert restore_checkpoint_state(state, model2, opt2, build_scheduler(opt2, cfg), scaler, cfg)["epoch"] == 70


def test_load_model_from_checkpoint_selects_normalization():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        ibn = build_model("unet", normalization="ibn")
        torch.save({"model_state_dict": ibn.state_dict(), "config": {"normalization": "ibn"}}, tmp / "i.pth")
        torch.save({"model_state_dict": GroupNormUNet().state_dict(), "config": {}}, tmp / "g.pth")
        loaded, info = load_model_from_checkpoint(tmp / "i.pth")
        assert info["normalization"] == "ibn" and sum(isinstance(m, ShallowIBNorm) for m in loaded.modules()) == 1
        loaded, info = load_model_from_checkpoint(tmp / "g.pth")
        assert info["normalization"] == "gn" and not any(isinstance(m, ShallowIBNorm) for m in loaded.modules())


# ---------------------------------------------------------------------------
# 5-6, 8. Forward/backward, NaN/Inf, batch size 1 ve örnekler arası bağımsızlık
# ---------------------------------------------------------------------------

def test_forward_backward_finite_including_constant_input():
    torch.manual_seed(0)
    model = build_model("unet", normalization="ibn").train()
    for x in (torch.randn(1, 3, 64, 64), torch.zeros(1, 3, 64, 64), torch.full((1, 3, 32, 32), 5.0)):
        target = torch.randint(0, config.NUM_CLASSES, x.shape[:1] + x.shape[2:])
        model.zero_grad(set_to_none=True)
        logits = model(x)
        loss, ce, dice = combined_loss(logits, target)
        loss.backward()
        assert logits.shape == (1, config.NUM_CLASSES) + tuple(x.shape[2:])
        assert torch.isfinite(logits).all() and torch.isfinite(loss)
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_batch_samples_are_normalized_independently():
    _, ibn = _gn_ibn_pair()
    a, b = torch.randn(1, 3, 64, 64), torch.randn(1, 3, 64, 64) * 4 + 2
    with torch.no_grad():
        joint = ibn(torch.cat([a, b]))
        assert torch.allclose(joint[:1], ibn(a), atol=1e-5) and torch.allclose(joint[1:], ibn(b), atol=1e-5)


# ---------------------------------------------------------------------------
# Konfigürasyonlar
# ---------------------------------------------------------------------------

def test_ibn_configs_differ_only_in_normalization_and_folders():
    ibn, ctrl, old = (TrainingConfig.from_json(p) for p in (IBN_CONFIG, IBN_CONTROL_CONFIG, OLD_CONTROL_CONFIG))
    a, c, o = ibn.to_dict(), ctrl.to_dict(), old.to_dict()
    assert {k for k in a if a[k] != c[k]} == {"experiment_name", "checkpoint_dir", "output_dir", "notes",
                                              "normalization"}
    # Yeni kontrol, E17/E18 kontrolüyle aynı eğitimdir; yalnızca izleme/seçim bayrakları ve klasörler farklı.
    # (reset_selection_state kontrolde scheduler'ı değiştirmez: ölçülen başlangıç = devralınan 0.2378.)
    assert {k for k in c if c[k] != o[k]} == {"experiment_name", "checkpoint_dir", "output_dir", "notes",
                                              "site_metrics", "track_peak_vram", "reset_selection_state",
                                              "save_final_epoch_snapshot"}
    assert (ibn.normalization, ctrl.normalization) == ("ibn", "gn")
    assert ibn.site_metrics and ibn.track_peak_vram and ibn.track_validation_loss
    assert ibn.reset_selection_state and ibn.save_final_epoch_snapshot
    assert ibn.init_checkpoint_path == E15_CHECKPOINT.resolve()
    assert (ibn.architecture, ibn.sampler, ibn.augmentation, ibn.batch_size) == ("unet", "grouped", True, 1)
    assert (ibn.learning_rate, ibn.ce_weight, ibn.dice_weight, ibn.seed, ibn.image_scale, ibn.crop_size) == \
           (5e-5, 0.5, 0.5, 42, 0.5, 512)
    method = ibn.build_validation_method()
    assert (method.mode, method.window, method.stride, method.weighting) == ("sliding", 512, 256, "gaussian")
    assert ibn.max_epochs == 90 and ibn.early_stopping_patience == 32
    assert ibn.checkpoint_path.name == "checkpoints_half_res_ibn" and ibn.output_path.name == "half_res_ibn"
    assert len({ibn.checkpoint_path, ctrl.checkpoint_path, old.checkpoint_path}) == 3
    assert len({ibn.output_path, ctrl.output_path, old.output_path}) == 3
    _expect(ValueError, lambda: TrainingConfig(**{**a, "normalization": "bn"}).validate())
    # Seçim durumunu sıfırlamak yalnızca bir başlangıç checkpoint'i varken anlamlıdır
    _expect(ValueError, lambda: TrainingConfig(**{**a, "init_checkpoint": ""}).validate())


# ---------------------------------------------------------------------------
# Scheduler / best seçim durumunun koşuya özel başlatılması
# ---------------------------------------------------------------------------

def test_reset_selection_state_keeps_scheduler_settings():
    cfg = TrainingConfig.from_json(IBN_CONFIG)
    model = build_model("unet", normalization="ibn")
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg)
    scheduler.best, scheduler.num_bad_epochs, scheduler.cooldown_counter = 0.2378, 3, 1   # devralınmış durum
    progress = {"epoch": 58, "best_miou": 0.2378, "best_epoch": 58, "patience_counter": 2}
    before = {k: getattr(scheduler, k) for k in ("patience", "factor", "min_lrs", "mode", "threshold",
                                                 "threshold_mode", "cooldown", "eps")}
    out = reset_selection_state(progress, scheduler, 0.085)
    assert scheduler.best == 0.085 and scheduler.num_bad_epochs == 0 and scheduler.cooldown_counter == 0
    assert {k: getattr(scheduler, k) for k in before} == before
    assert optimizer.param_groups[0]["lr"] == 5e-5
    assert out["best_miou"] == -1.0 and out["patience_counter"] == 0 and out["epoch"] == 58
    # Sonraki adım: 0.085'i geçen ilk epoch iyileşme sayılır; geçemeyen 6 epoch'ta LR yarıya iner
    scheduler.step(0.09)
    assert scheduler.num_bad_epochs == 0 and scheduler.best == 0.09
    _expect(ValueError, lambda: reset_selection_state(dict(progress), scheduler, float("nan")))


def _run_small(tmp, normalization, max_epochs=5, **overrides):
    cfg = _small_cfg(tmp, normalization, max_epochs=max_epochs, **overrides)
    if not cfg.init_checkpoint_path.is_file():
        cfg.init_checkpoint_path.parent.mkdir(exist_ok=True)
        torch.save(_gn_checkpoint(cfg), cfg.init_checkpoint_path)
    train, val = _splits()
    summary = run_training(cfg, train, val, synthetic_mapping(), "cpu", resume=False)
    return cfg, summary


def test_reset_run_saves_first_epoch_as_best_and_final_snapshot():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        cfg, summary = _run_small(tmp, "ibn", max_epochs=6)
        # Devralınan best 0.12; küçük model bunu geçemez ama koşunun kendi best'i bağımsız başlar
        assert cfg.best_checkpoint_file.is_file() and summary["best_epoch"] in (5, 6)
        best = torch.load(cfg.best_checkpoint_file, map_location="cpu", weights_only=False)
        history = pd.read_csv(cfg.history_file)
        assert np.isclose(best["best_miou"], history["mIoU"].max())
        assert (cfg.output_path / "best_validation").is_dir() and (cfg.output_path / "best_per_class_metrics.csv").is_file()

        initial = __import__("json").loads((cfg.output_path / "initial_validation.json").read_text(encoding="utf-8"))
        assert initial["epoch"] == 4 and initial["inherited_best_miou"] == 0.12
        assert 0 <= initial["mIoU"] <= 1 and "mIoU_unseen_sites" in initial
        assert (cfg.output_path / "initial_validation").is_dir()

        snapshot = cfg.checkpoint_path / "epoch_006_model.pth"
        assert snapshot.is_file() and cfg.latest_checkpoint_file.is_file()
        snap, latest = (torch.load(p, map_location="cpu", weights_only=False)
                        for p in (snapshot, cfg.latest_checkpoint_file))
        assert snap["epoch"] == latest["epoch"] == 6
        for k in snap["model_state_dict"]:
            assert torch.equal(snap["model_state_dict"][k], latest["model_state_dict"][k])
        assert not (cfg.checkpoint_path / "epoch_005_model.pth").exists()


def test_default_flags_keep_inherited_selection_state():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        cfg, summary = _run_small(tmp, "gn", reset_selection_state=False, save_final_epoch_snapshot=False,
                                  site_metrics=False, track_peak_vram=False)
        # Eski davranış: devralınan 0.12 geçilmediği için best checkpoint yazılmaz
        assert not cfg.best_checkpoint_file.exists() and summary["best_epoch"] == 2
        assert not (cfg.output_path / "initial_validation.json").exists()
        assert not list(cfg.checkpoint_path.glob("epoch_*_model.pth"))


def test_start_evaluation_does_not_change_training():
    # Başlangıç validation'ı RNG'yi ve ağırlıkları etkilememeli: aynı eğitim, bit düzeyinde aynı ağırlıklar
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        weights = {}
        for flag in (False, True):
            sub = tmp / str(flag)
            sub.mkdir()
            cfg, _ = _run_small(sub, "gn", max_epochs=5, reset_selection_state=flag, save_final_epoch_snapshot=False)
            weights[flag] = torch.load(cfg.latest_checkpoint_file, map_location="cpu",
                                       weights_only=False)["model_state_dict"]
        for k in weights[False]:
            assert torch.equal(weights[False][k], weights[True][k]), k


# ---------------------------------------------------------------------------
# Site metrikleri
# ---------------------------------------------------------------------------

def test_site_of_path_and_image_paths():
    assert site_of_path("site29_000001_010000_leftImg8bit.png") == "site29"
    assert site_of_path("some/dir/site6_000003_000100_leftImg8bit.png") == "site6"
    _expect(ValueError, lambda: site_of_path("image_0001.png"))
    split = PathSplit([None, None], ["site1_a.png", "site2_b.png"], split="validation")
    assert image_paths(split) == ["site1_a.png", "site2_b.png"]
    _expect(ValueError, lambda: image_paths(PathSplit([None, None], ["site1_a.png"])))


def test_site_metrics_groups_seen_and_unseen_sites():
    rng = np.random.default_rng(0)
    cm = rng.integers(0, 50, size=(5, 39, 39)).astype(np.int64)
    indices = np.array([4, 0, 1, 2, 3])
    val_sites = ["site30", "site30", "site6", "site29", "site6"]      # dataset index sırasıyla
    out = site_metrics(cm, indices, val_sites, train_sites={"site30", "site1"})
    sites = np.array(val_sites)[indices]
    for site in ("site30", "site6", "site29"):
        assert np.isclose(out[f"mIoU_{site}"], metrics_from_confusion(cm[sites == site].sum(0))["mIoU"])
    assert np.isclose(out["mIoU_seen_sites"], metrics_from_confusion(cm[sites == "site30"].sum(0))["mIoU"])
    assert np.isclose(out["mIoU_unseen_sites"], metrics_from_confusion(cm[sites != "site30"].sum(0))["mIoU"])
    assert out["images_unseen_sites"] == 3 and out["images_seen_sites"] == 2


# ---------------------------------------------------------------------------
# 7. Uçtan uca eğitim (CPU) ve GN varsayılanında history'nin değişmemesi
# ---------------------------------------------------------------------------

def _small_cfg(tmp, normalization, **overrides):
    """CPU'da hızlı çalışan, gerçek IBN config'inden türetilmiş küçük ayarlar (128x64 görüntü, 64 crop)."""
    base = TrainingConfig.from_json(IBN_CONFIG).to_dict()
    data = {**base, "normalization": normalization, "image_scale": 1.0, "crop_size": 64, "passes_per_epoch": 1,
            "expected_steps_per_epoch": 0, "amp_dtype": "none", "log_every": 0,
            "validation_method": {**base["validation_method"], "input_scale": 1.0, "window": 64, "stride": 32,
                                  "tile_size": 64, "fallback_window": 64, "fallback_stride": 32},
            "checkpoint_dir": str(tmp / f"ckpt_{normalization}"), "output_dir": str(tmp / f"out_{normalization}"),
            "init_checkpoint": str(tmp / "init" / "best_model.pth"), **overrides}
    return TrainingConfig(**data).validate()


def _gn_checkpoint(cfg, epoch=4, planned_steps=4):
    """Adam momentları dolu gerçek GN U-Net checkpoint'i (E15 benzeri, LR 5e-5)."""
    torch.manual_seed(3)
    model = build_model("unet")
    old_cfg = TrainingConfig(**{**cfg.to_dict(), "normalization": "gn", "init_checkpoint": ""})
    optimizer = build_optimizer(model, old_cfg)
    scheduler = build_scheduler(optimizer, old_cfg)
    for _ in range(3):
        optimizer.zero_grad()
        model(torch.randn(1, 3, 32, 32)).pow(2).mean().backward()
        optimizer.step()
    progress = {"epoch": epoch, "data_steps": epoch * planned_steps, "optimizer_steps": 3,
                "amp_skipped_steps": epoch * planned_steps - 3,
                "best_miou": 0.12, "best_epoch": 2, "patience_counter": 0, "history": []}
    return build_checkpoint_state(model, optimizer, scheduler, torch.amp.GradScaler("cuda", enabled=False),
                                  old_cfg, old_cfg.build_validation_method(), progress)


def _splits():
    train = PathSplit([coordinate_sample(128, 64) for _ in range(2)], ["site30_a.png", "site1_b.png"])
    val = PathSplit([coordinate_sample(128, 64) for _ in range(3)],
                    ["site30_c.png", "site6_d.png", "site29_e.png"], split="validation")
    return train, val


def test_run_training_ibn_end_to_end_with_site_metrics_and_resume_cpu():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        cfg = _small_cfg(tmp, "ibn", max_epochs=6)
        cfg.init_checkpoint_path.parent.mkdir()
        torch.save(_gn_checkpoint(cfg), cfg.init_checkpoint_path)
        init_hash = file_sha256(cfg.init_checkpoint_path)
        train, val = _splits()

        summary = run_training(cfg, train, val, synthetic_mapping(), "cpu", resume=False)
        assert summary["epochs_completed"] == 2 and file_sha256(cfg.init_checkpoint_path) == init_hash
        history = pd.read_csv(cfg.history_file)
        assert history["epoch"].tolist() == [5, 6]
        for column in ("mIoU", "mean_dice", "pixel_accuracy", "train_ce", "val_ce", "mIoU_site30", "mIoU_site6",
                       "mIoU_site29", "mIoU_seen_sites", "mIoU_unseen_sites"):
            assert column in history and np.isfinite(history[column]).all(), column
        assert (history["images_seen_sites"] == 1).all() and (history["images_unseen_sites"] == 2).all()
        saved = torch.load(cfg.latest_checkpoint_file, map_location="cpu", weights_only=False)
        assert saved["config"]["normalization"] == "ibn"
        model, info = load_model_from_checkpoint(cfg.latest_checkpoint_file)
        assert info["normalization"] == "ibn" and info["epoch"] == 6

        summary = run_training(cfg, train, val, synthetic_mapping(), "cpu", resume=True)
        assert summary["epochs_completed"] == 2


def test_gn_default_history_has_no_new_columns():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        cfg = _small_cfg(tmp, "gn", max_epochs=5, site_metrics=False, track_peak_vram=False)
        cfg.init_checkpoint_path.parent.mkdir()
        torch.save(_gn_checkpoint(cfg), cfg.init_checkpoint_path)
        train, val = _splits()
        run_training(cfg, train, val, synthetic_mapping(), "cpu", resume=False)
        columns = pd.read_csv(cfg.history_file).columns
        assert not any(c.startswith(("mIoU_site", "mIoU_seen", "mIoU_unseen", "images_", "peak_"))
                       for c in columns), list(columns)


# ---------------------------------------------------------------------------
# GPU: AMP ve VRAM (kısa, 3 adım)
# ---------------------------------------------------------------------------

def _peak_train_memory_mb(model, steps=3):
    model = model.cuda().train()
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-5)
    scaler = torch.amp.GradScaler("cuda")
    x = torch.randn(1, 3, 512, 512, device="cuda")
    target = torch.randint(0, config.NUM_CLASSES, (1, 512, 512), device="cuda")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(x)
        loss, _, _ = combined_loss(logits, target)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        assert torch.isfinite(logits).all() and torch.isfinite(loss)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() / 1024 ** 2
    del optimizer, model
    torch.cuda.empty_cache()
    return peak


def test_gpu_amp_and_vram():
    if not CUDA:
        print("    (atlandı: CUDA yok)")
        return
    _, ibn = _gn_ibn_pair()
    ibn = ibn.cuda()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        out = ibn(torch.randn(1, 3, 512, 512, device="cuda"))
    assert out.dtype == torch.float16 and torch.isfinite(out).all()
    total = torch.cuda.get_device_properties(0).total_memory / 1024 ** 2
    peaks = {n: _peak_train_memory_mb(build_model("unet", normalization=n)) for n in ("gn", "ibn")}
    print(f"    tepe ayrılan VRAM: gn {peaks['gn']:.0f} MB | ibn {peaks['ibn']:.0f} MB (GPU {total:.0f} MB)")
    assert peaks["ibn"] < 0.9 * total


if __name__ == "__main__":
    tests = [obj for name, obj in sorted(globals().items()) if name.startswith("test_") and callable(obj)]
    for test in tests:
        test()
        print("PASS", test.__name__)
    print(f"{len(tests)} test geçti.")
