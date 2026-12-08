"""17. deney (Residual ASPP) testleri.

CPU testleri sentetik veri kullanır. Gerçek E15 checkpoint'i varsa YALNIZCA OKUNUR ve
dosyanın değişmediği doğrulanır. GPU testleri (AMP eşdeğerliği, VRAM) CUDA yoksa atlanır.

Çalıştırma (proje kökünden):
    PowerShell: .venv\\Scripts\\python.exe tests\\test_residual_aspp.py
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS_DIR.parent / "src"))
sys.path.insert(0, str(TESTS_DIR))

from reefseg import config  # noqa: E402
from reefseg.evaluation import evaluate_method  # noqa: E402
from reefseg.inference import InferenceMethod  # noqa: E402
from reefseg.losses import combined_loss  # noqa: E402
from reefseg.model import (  # noqa: E402
    ASPP_PREFIX,
    GroupNormUNet,
    GroupNormUNetASPP,
    ResidualASPP,
    aspp_diagnostics,
    build_model,
    count_parameters,
    file_sha256,
    load_model_from_checkpoint,
    split_new_parameters,
)
from reefseg.training import (  # noqa: E402
    TrainingConfig,
    build_checkpoint_state,
    build_optimizer,
    build_scheduler,
    initialize_from_checkpoint,
    optimizer_update_count,
    restore_checkpoint_state,
    run_training,
)
from test_half_res_geo_aug import coordinate_sample  # noqa: E402
from test_half_resolution import FakeSplit, _expect, synthetic_mapping  # noqa: E402

ASPP_CONFIG = config.CONFIGS_DIR / "half_res_aspp.json"
CONTROL_CONFIG = config.CONFIGS_DIR / "half_res_aspp_control.json"
E15_CHECKPOINT = config.PROJECT_ROOT / "checkpoints_half_res_geo_aug" / "best_model.pth"
CUDA = torch.cuda.is_available()


def _pair(seed=0):
    """Aynı taban ağırlıklarına sahip (GroupNormUNet, GroupNormUNetASPP) çifti."""
    torch.manual_seed(seed)
    base = GroupNormUNet().eval()
    torch.manual_seed(seed + 100)
    aspp = GroupNormUNetASPP().eval()
    missing, unexpected = aspp.load_state_dict(base.state_dict(), strict=False)
    assert not unexpected and all(k.startswith(ASPP_PREFIX) for k in missing)
    return base, aspp


# ---------------------------------------------------------------------------
# Mimari ve sıfır başlangıç
# ---------------------------------------------------------------------------

def test_residual_aspp_keeps_shape_and_is_exact_identity_at_init():
    torch.manual_seed(0)
    module = ResidualASPP(channels=512)
    for shape in ((1, 512, 32, 32), (2, 512, 4, 4)):
        x = torch.randn(*shape)
        y = module(x)
        assert y.shape == x.shape and torch.equal(y, x)
    assert torch.count_nonzero(module.project.weight) == 0 and torch.count_nonzero(module.project.bias) == 0
    dilations = [b[0].dilation[0] for b in module.branches]
    assert dilations == [1, 3, 6, 12]
    assert all(isinstance(b[1], torch.nn.GroupNorm) for b in module.branches)


def test_aspp_model_output_equals_unet_output_at_init():
    base, aspp = _pair()
    for shape in ((1, 3, 128, 128), (2, 3, 64, 128)):
        x = torch.randn(*shape)
        with torch.no_grad():
            out_base, out_aspp = base(x), aspp(x)
        assert out_aspp.shape == (shape[0], config.NUM_CLASSES, shape[2], shape[3])
        assert torch.equal(out_base, out_aspp)


def test_decoder_receives_bottleneck_shaped_tensor():
    _, aspp = _pair()
    seen = {}
    aspp.decoder.up4.register_forward_hook(lambda m, inp, out: seen.update(inp=inp[0].shape))
    with torch.no_grad():
        aspp(torch.randn(1, 3, 512, 512))
    assert seen["inp"] == (1, 512, 32, 32)    # 512 crop -> /16 -> 32x32, 512 kanal


def test_parameter_order_and_counts():
    base, aspp = _pair()
    base_params, new_params = split_new_parameters(aspp)
    assert [p.shape for p in base_params] == [p.shape for p in base.parameters()]
    assert [n for n, _ in aspp.named_parameters()][:len(base_params)] == [n for n, _ in base.named_parameters()]
    n_base, n_new = count_parameters(base), sum(p.numel() for p in new_params)
    assert count_parameters(aspp) == n_base + n_new
    # 1x1: 512*128 ; 3 x (3x3): 3*512*128*9 ; GN: 4*2*128 ; proje: 512*512 + 512
    assert n_new == 512 * 128 + 3 * 512 * 128 * 9 + 4 * 2 * 128 + 512 * 512 + 512
    print(f"    parametre: U-Net {n_base:,} | ASPP +{n_new:,} | toplam {n_base + n_new:,} "
          f"(+%{100 * n_new / n_base:.1f})")


def test_forward_backward_at_init_matches_unet_gradients():
    base, aspp = _pair()
    base.train(); aspp.train()
    x = torch.randn(1, 3, 64, 64)
    target = torch.randint(0, config.NUM_CLASSES, (1, 64, 64))
    for model in (base, aspp):
        model.zero_grad()
        loss, _, _ = combined_loss(model(x), target)
        loss.backward()
    base_params, new_params = split_new_parameters(aspp)
    for p_ref, p in zip(base.parameters(), base_params):
        assert torch.allclose(p_ref.grad, p.grad, rtol=0, atol=1e-7)
    named = dict(aspp.aspp.named_parameters())
    assert named["project.weight"].grad.abs().sum() > 0          # projeksiyon hemen öğrenir
    for name, p in named.items():
        if not name.startswith("project"):
            assert torch.count_nonzero(p.grad) == 0, name        # dallar ilk adımda sıfır gradyan alır


def test_aspp_diagnostics_reports_projection_norms():
    assert aspp_diagnostics(GroupNormUNet()) == {}
    model = GroupNormUNetASPP()
    diag = aspp_diagnostics(model)
    assert diag == {"aspp_project_weight_norm": 0.0, "aspp_project_bias_norm": 0.0}
    with torch.no_grad():
        model.aspp.project.weight.fill_(0.5)
        model.aspp.project.bias.fill_(2.0)
    diag = aspp_diagnostics(model)
    assert np.isclose(diag["aspp_project_weight_norm"], 0.5 * np.sqrt(model.aspp.project.weight.numel()))
    assert np.isclose(diag["aspp_project_bias_norm"], 2.0 * np.sqrt(512))


def test_build_model_and_unknown_architecture():
    assert type(build_model("unet")) is GroupNormUNet
    assert type(build_model("unet_aspp")) is GroupNormUNetASPP
    _expect(ValueError, lambda: build_model("deeplab"))


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def test_control_and_aspp_configs_differ_only_in_architecture_and_folders():
    aspp, control = TrainingConfig.from_json(ASPP_CONFIG), TrainingConfig.from_json(CONTROL_CONFIG)
    a, c = aspp.to_dict(), control.to_dict()
    differing = {k for k in a if a[k] != c[k]}
    assert differing == {"experiment_name", "checkpoint_dir", "output_dir", "notes", "architecture"}, differing
    assert (aspp.architecture, control.architecture) == ("unet_aspp", "unet")
    assert aspp.init_checkpoint_path == E15_CHECKPOINT.resolve()
    assert aspp.augmentation and aspp.learning_rate == 5e-5 and aspp.image_scale == 0.5
    # 32 sanal epoch'luk sabit bütçe: E15 epoch 58'den 90'a; erken durdurma bütçeden önce tetiklenemez
    assert aspp.max_epochs == control.max_epochs == 90
    assert aspp.early_stopping_patience == control.early_stopping_patience == 32
    assert aspp.early_stopping_patience >= aspp.max_epochs - 58
    assert aspp.checkpoint_path != control.checkpoint_path and aspp.output_path != control.output_path
    _expect(ValueError, lambda: TrainingConfig(**{**a, "architecture": "x"}).validate())


# ---------------------------------------------------------------------------
# Optimizer ve checkpoint'ten başlatma
# ---------------------------------------------------------------------------

def test_build_optimizer_groups():
    cfg_u, cfg_a = TrainingConfig.from_json(CONTROL_CONFIG), TrainingConfig.from_json(ASPP_CONFIG)
    unet, aspp = GroupNormUNet(), GroupNormUNetASPP()
    opt_u = build_optimizer(unet, cfg_u)
    assert len(opt_u.param_groups) == 1 and len(opt_u.param_groups[0]["params"]) == len(list(unet.parameters()))
    opt_a = build_optimizer(aspp, cfg_a)
    base_params, new_params = split_new_parameters(aspp)
    assert len(opt_a.param_groups) == 2
    assert opt_a.param_groups[0]["params"] == base_params and opt_a.param_groups[1]["params"] == new_params
    ids = [id(p) for g in opt_a.param_groups for p in g["params"]]
    assert sorted(ids) == sorted(id(p) for p in aspp.parameters()) and len(set(ids)) == len(ids)
    assert all(g["lr"] == 5e-5 and g["weight_decay"] == cfg_a.weight_decay for g in opt_a.param_groups)
    _expect(ValueError, lambda: build_optimizer(aspp, cfg_u))
    _expect(ValueError, lambda: build_optimizer(unet, cfg_a))


def _small_cfg(tmp, architecture, **overrides):
    """CPU'da hızlı çalışan, gerçek config'ten türetilmiş küçük ayarlar (128x64 görüntü, 64 crop)."""
    base = TrainingConfig.from_json(ASPP_CONFIG).to_dict()
    data = {**base, "architecture": architecture, "image_scale": 1.0, "crop_size": 64, "passes_per_epoch": 1,
            "expected_steps_per_epoch": 0, "amp_dtype": "none", "log_every": 0,
            "validation_method": {**base["validation_method"], "input_scale": 1.0, "window": 64, "stride": 32,
                                  "tile_size": 64, "fallback_window": 64, "fallback_stride": 32},
            "checkpoint_dir": str(tmp / f"ckpt_{architecture}"), "output_dir": str(tmp / f"out_{architecture}"),
            "init_checkpoint": str(tmp / "init" / "best_model.pth"), **overrides}
    return TrainingConfig(**data).validate()


def _unet_checkpoint(cfg, epoch=4, planned_steps=4):
    """Adam momentları dolu, LR'si 5e-5'e inmiş, gerçek GroupNormUNet checkpoint'i (E15 benzeri)."""
    torch.manual_seed(3)
    model = GroupNormUNet()
    old_cfg = TrainingConfig(**{**cfg.to_dict(), "architecture": "unet", "learning_rate": 1e-4, "init_checkpoint": ""})
    optimizer = build_optimizer(model, old_cfg)
    scheduler = build_scheduler(optimizer, old_cfg)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    for _ in range(3):
        optimizer.zero_grad()
        model(torch.randn(1, 3, 32, 32)).pow(2).mean().backward()
        optimizer.step()
    for miou in (0.10, 0.12, 0.11, 0.11, 0.11, 0.11, 0.11, 0.11):   # 6 kötü epoch -> LR 5e-5
        scheduler.step(miou)
    assert optimizer.param_groups[0]["lr"] == 5e-5
    # Sayaçlar run_training'in tutarlılık kontrolüne uyar: veri adımı = epoch x planlanan adım
    progress = {"epoch": epoch, "data_steps": epoch * planned_steps, "optimizer_steps": 3,
                "amp_skipped_steps": epoch * planned_steps - 3,
                "best_miou": 0.12, "best_epoch": 2, "patience_counter": 0, "history": []}
    state = build_checkpoint_state(model, optimizer, scheduler, scaler, old_cfg,
                                   old_cfg.build_validation_method(), progress)
    return state, model, optimizer, scheduler


def test_initialize_aspp_from_unet_checkpoint_transfers_everything_explicitly():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        cfg = _small_cfg(tmp, "unet_aspp")
        state, src_model, src_opt, src_sched = _unet_checkpoint(cfg)
        cfg.init_checkpoint_path.parent.mkdir()
        torch.save(state, cfg.init_checkpoint_path)
        hash_before = file_sha256(cfg.init_checkpoint_path)

        model = build_model("unet_aspp")
        optimizer = build_optimizer(model, cfg)
        scheduler = build_scheduler(optimizer, cfg)
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        progress = initialize_from_checkpoint(cfg.init_checkpoint_path, model, optimizer, scheduler, scaler, cfg)
        assert file_sha256(cfg.init_checkpoint_path) == hash_before
        assert progress["epoch"] == 4 and progress["optimizer_steps"] == 3 and progress["best_miou"] == 0.12

        # Model: taban birebir, ASPP projeksiyonu sıfır
        for (name, p_src), p in zip(src_model.named_parameters(), split_new_parameters(model)[0]):
            assert torch.equal(p_src, p), name
        assert torch.count_nonzero(model.aspp.project.weight) == 0
        x = torch.randn(1, 3, 64, 64)
        with torch.no_grad():
            assert torch.equal(src_model.eval()(x), model.eval()(x))

        # Optimizer: taban Adam durumu aynen, ASPP grubu durumsuz ve aynı hiperparametrelerle
        base_params, new_params = split_new_parameters(model)
        for p_src, p in zip(src_model.parameters(), base_params):
            s_src, s = src_opt.state[p_src], optimizer.state[p]
            for key in ("exp_avg", "exp_avg_sq"):
                assert torch.equal(s_src[key], s[key])
            assert float(s["step"]) == 3
        assert all(len(optimizer.state[p]) == 0 for p in new_params)
        g0, g1 = optimizer.param_groups
        assert {k: v for k, v in g0.items() if k != "params"} == {k: v for k, v in g1.items() if k != "params"}
        assert g0["lr"] == g1["lr"] == 5e-5
        assert optimizer_update_count(optimizer) == 3

        # Scheduler: durum aynen, min_lrs iki gruba genişletilmiş
        assert scheduler.best == src_sched.best and scheduler.num_bad_epochs == src_sched.num_bad_epochs
        assert scheduler.min_lrs == [cfg.min_lr, cfg.min_lr] and scheduler._last_lr == [5e-5, 5e-5]

        # Bir eğitim adımı: ASPP parametreleri ilk kez güncellenir, taban sayaç 4'e çıkar
        model.train()
        optimizer.zero_grad()
        loss, _, _ = combined_loss(model(x), torch.randint(1, config.NUM_CLASSES, (1, 64, 64)))
        loss.backward()
        optimizer.step()
        assert optimizer_update_count(optimizer) == 4
        assert all(float(optimizer.state[p]["step"]) == 1 for p in new_params)
        assert torch.count_nonzero(model.aspp.project.weight) > 0

        # Scheduler azaltması iki gruba da uygulanır (IndexError yok)
        for _ in range(cfg.scheduler_patience + 1):
            scheduler.step(0.0)
        assert [g["lr"] for g in optimizer.param_groups] == [2.5e-5, 2.5e-5]

        # ASPP koşusunun kendi checkpoint'inden resume: iki gruplu durum birebir geri gelir
        progress.update(epoch=5, optimizer_steps=4, data_steps=progress["data_steps"] + 1)
        saved = build_checkpoint_state(model, optimizer, scheduler, scaler, cfg, cfg.build_validation_method(), progress)
        model2 = build_model("unet_aspp")
        opt2 = build_optimizer(model2, cfg)
        sched2 = build_scheduler(opt2, cfg)
        restore_checkpoint_state(saved, model2, opt2, sched2, torch.amp.GradScaler("cuda", enabled=False), cfg)
        for p, p2 in zip(model.parameters(), model2.parameters()):
            assert torch.equal(p, p2)
        assert [g["lr"] for g in opt2.param_groups] == [2.5e-5, 2.5e-5] and optimizer_update_count(opt2) == 4


def test_initialize_rejects_unsupported_architecture_direction():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        cfg_unet = _small_cfg(tmp, "unet")
        torch.manual_seed(0)
        aspp = GroupNormUNetASPP()
        opt = build_optimizer(aspp, _small_cfg(tmp, "unet_aspp"))
        state = {"config": {**cfg_unet.to_dict(), "architecture": "unet_aspp"},
                 "model_state_dict": aspp.state_dict(), "optimizer_state_dict": opt.state_dict()}
        path = tmp / "aspp.pth"
        torch.save(state, path)
        model = GroupNormUNet()
        _expect(ValueError, lambda: initialize_from_checkpoint(
            path, model, build_optimizer(model, cfg_unet), build_scheduler(build_optimizer(model, cfg_unet), cfg_unet),
            torch.amp.GradScaler("cuda", enabled=False), cfg_unet))


def test_control_initialization_is_unchanged_strict_path():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        cfg = _small_cfg(tmp, "unet")
        state, src_model, src_opt, _ = _unet_checkpoint(cfg)
        cfg.init_checkpoint_path.parent.mkdir()
        torch.save(state, cfg.init_checkpoint_path)
        model = GroupNormUNet()
        optimizer = build_optimizer(model, cfg)
        scheduler = build_scheduler(optimizer, cfg)
        initialize_from_checkpoint(cfg.init_checkpoint_path, model, optimizer, scheduler,
                                   torch.amp.GradScaler("cuda", enabled=False), cfg)
        assert len(optimizer.param_groups) == 1
        assert optimizer.state_dict()["state"].keys() == src_opt.state_dict()["state"].keys()
        for p_src, p in zip(src_model.parameters(), model.parameters()):
            assert torch.equal(p_src, p)


def test_real_configs_resume_only_with_same_90_epoch_budget():
    """Gerçek config'lerle (max_epochs=90) yazılmış bir ara checkpoint aynı config'le devam eder;
    eski 74'lük bütçeyle devam etme girişimi reddedilir."""
    for path in (CONTROL_CONFIG, ASPP_CONFIG):
        cfg = TrainingConfig.from_json(path)
        model = build_model(cfg.architecture)
        optimizer = build_optimizer(model, cfg)
        scheduler = build_scheduler(optimizer, cfg)
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        progress = {"epoch": 70, "data_steps": 70 * 14320, "optimizer_steps": 0, "amp_skipped_steps": 70 * 14320,
                    "best_miou": 0.24, "best_epoch": 65, "patience_counter": 5, "history": [{"epoch": 70}]}
        state = build_checkpoint_state(model, optimizer, scheduler, scaler, cfg, cfg.build_validation_method(), progress)
        assert state["config"]["max_epochs"] == 90

        model2 = build_model(cfg.architecture)
        opt2 = build_optimizer(model2, cfg)
        restored = restore_checkpoint_state(state, model2, opt2, build_scheduler(opt2, cfg),
                                            torch.amp.GradScaler("cuda", enabled=False), cfg)
        assert restored["epoch"] == 70 and restored["patience_counter"] == 5
        assert len(range(restored["epoch"] + 1, cfg.max_epochs + 1)) == 20      # kalan 20 epoch (71..90)

        old_budget = TrainingConfig(**{**cfg.to_dict(), "max_epochs": 74, "early_stopping_patience": 16})
        model3 = build_model(cfg.architecture)
        opt3 = build_optimizer(model3, old_budget)
        _expect(ValueError, lambda: restore_checkpoint_state(state, model3, opt3, build_scheduler(opt3, old_budget),
                                                             torch.amp.GradScaler("cuda", enabled=False), old_budget))


# ---------------------------------------------------------------------------
# Gerçek E15 checkpoint'i (yalnızca okunur)
# ---------------------------------------------------------------------------

def test_real_e15_checkpoint_initializes_aspp_with_identical_output():
    if not E15_CHECKPOINT.is_file():
        print("    (atlandı: E15 checkpoint yok)")
        return
    hash_before = file_sha256(E15_CHECKPOINT)
    cfg = TrainingConfig.from_json(ASPP_CONFIG)
    e15, info = load_model_from_checkpoint(E15_CHECKPOINT)
    assert info["architecture"] == "unet" and info["epoch"] == 58

    model = build_model("unet_aspp")
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    progress = initialize_from_checkpoint(E15_CHECKPOINT, model, optimizer, scheduler, scaler, cfg)
    assert progress["epoch"] == 58 and abs(progress["best_miou"] - 0.23781545797512796) < 1e-12
    assert [g["lr"] for g in optimizer.param_groups] == [5e-5, 5e-5]
    assert scheduler.min_lrs == [1e-6, 1e-6] and abs(scheduler.best - progress["best_miou"]) < 1e-12

    for (name, p_ref), p in zip(e15.named_parameters(), split_new_parameters(model)[0]):
        assert torch.equal(p_ref, p), name
    torch.manual_seed(0)
    x = torch.randn(1, 3, 512, 512)
    with torch.no_grad():
        assert torch.equal(e15(x), model.eval()(x))
    assert file_sha256(E15_CHECKPOINT) == hash_before


# ---------------------------------------------------------------------------
# Çıkarım / değerlendirme hattı
# ---------------------------------------------------------------------------

def test_load_model_from_checkpoint_selects_architecture():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        aspp = GroupNormUNetASPP()
        torch.save({"model_state_dict": aspp.state_dict(), "config": {"architecture": "unet_aspp"}}, tmp / "a.pth")
        torch.save({"model_state_dict": GroupNormUNet().state_dict(), "config": {}}, tmp / "u.pth")
        loaded, info = load_model_from_checkpoint(tmp / "a.pth")
        assert type(loaded) is GroupNormUNetASPP and info["architecture"] == "unet_aspp"
        loaded, info = load_model_from_checkpoint(tmp / "u.pth")
        assert type(loaded) is GroupNormUNet and info["architecture"] == "unet"


def test_evaluation_pipeline_gives_identical_confusions_at_init():
    base, aspp = _pair()
    split = FakeSplit([coordinate_sample(128, 64) for _ in range(2)], split="validation")
    method = InferenceMethod(name="t", mode="sliding", window=64, stride=32, weighting="gaussian",
                             tile_size=64, fallback_window=64, fallback_stride=32, input_scale=0.5)
    r_base = evaluate_method(base, split, synthetic_mapping(), method, "cpu", amp_dtype=None, progress_every=0)
    r_aspp = evaluate_method(aspp, split, synthetic_mapping(), method, "cpu", amp_dtype=None, progress_every=0)
    assert np.array_equal(r_base.per_image_confusion, r_aspp.per_image_confusion)


def test_run_training_aspp_end_to_end_and_resume_cpu():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        cfg = _small_cfg(tmp, "unet_aspp", max_epochs=6, track_validation_loss=True)
        state, _, _, _ = _unet_checkpoint(cfg, epoch=4)
        cfg.init_checkpoint_path.parent.mkdir()
        torch.save(state, cfg.init_checkpoint_path)
        init_hash = file_sha256(cfg.init_checkpoint_path)
        train = FakeSplit([coordinate_sample(128, 64) for _ in range(2)])
        val = FakeSplit([coordinate_sample(128, 64)], split="validation")

        summary = run_training(cfg, train, val, synthetic_mapping(), "cpu", resume=False)
        assert summary["epochs_completed"] == 2 and file_sha256(cfg.init_checkpoint_path) == init_hash
        history = pd.read_csv(cfg.history_file)
        assert history["epoch"].tolist() == [5, 6] and np.isfinite(history[["mIoU", "val_loss"]]).all().all()
        saved = torch.load(cfg.latest_checkpoint_file, map_location="cpu", weights_only=False)
        assert saved["config"]["architecture"] == "unet_aspp"
        assert len(saved["optimizer_state_dict"]["param_groups"]) == 2
        assert any(k.startswith(ASPP_PREFIX) for k in saved["model_state_dict"])
        model, info = load_model_from_checkpoint(cfg.latest_checkpoint_file)
        assert type(model) is GroupNormUNetASPP and info["epoch"] == 6
        assert torch.count_nonzero(model.aspp.project.weight) > 0        # ASPP gerçekten eğitildi
        for column in ("train_loss", "val_loss", "mIoU", "aspp_project_weight_norm", "aspp_project_bias_norm"):
            assert column in history and np.isfinite(history[column]).all(), column
        assert (history["aspp_project_weight_norm"] > 0).all()
        assert np.isclose(history["aspp_project_weight_norm"].iloc[-1],
                          aspp_diagnostics(model)["aspp_project_weight_norm"], rtol=1e-6)

        # Resume, farklı max_epochs ile reddedilir (yarım koşu sessizce başka bütçeyle sürdürülemez)
        other = TrainingConfig(**{**cfg.to_dict(), "max_epochs": 7})
        _expect(ValueError, lambda: run_training(other, train, val, synthetic_mapping(), "cpu", resume=True))

        # Resume yolu: iki gruplu optimizer/scheduler durumu kendi checkpoint'inden geri yüklenir
        summary = run_training(cfg, train, val, synthetic_mapping(), "cpu", resume=True)
        assert summary["epochs_completed"] == 2 and summary["optimizer_steps"] == saved["optimizer_steps"]


# ---------------------------------------------------------------------------
# GPU: AMP eşdeğerliği ve VRAM
# ---------------------------------------------------------------------------

def test_amp_fp16_output_identical_on_gpu():
    if not CUDA:
        print("    (atlandı: CUDA yok)")
        return
    base, aspp = _pair()
    base, aspp = base.cuda(), aspp.cuda()
    x = torch.randn(1, 3, 512, 512, device="cuda")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        out_base, out_aspp = base(x), aspp(x)
    assert out_aspp.dtype == torch.float16 and torch.equal(out_base, out_aspp)


def _peak_train_memory_mb(model, steps=3):
    model = model.cuda().train()
    cfg = TrainingConfig.from_json(ASPP_CONFIG if isinstance(model, GroupNormUNetASPP) else CONTROL_CONFIG)
    optimizer = build_optimizer(model, cfg)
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
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() / 1024 ** 2
    reserved = torch.cuda.max_memory_reserved() / 1024 ** 2
    del optimizer, model
    torch.cuda.empty_cache()
    return peak, reserved


def test_training_step_fits_6gb_vram():
    if not CUDA:
        print("    (atlandı: CUDA yok)")
        return
    total = torch.cuda.get_device_properties(0).total_memory / 1024 ** 2
    for name, model in (("unet", GroupNormUNet()), ("unet_aspp", GroupNormUNetASPP())):
        peak, reserved = _peak_train_memory_mb(model)
        print(f"    {name}: tepe ayrılan {peak:.0f} MB, tepe rezerve {reserved:.0f} MB (GPU {total:.0f} MB)")
        assert reserved < 0.9 * total


if __name__ == "__main__":
    tests = [obj for name, obj in sorted(globals().items()) if name.startswith("test_") and callable(obj)]
    for test in tests:
        test()
        print("PASS", test.__name__)
    print(f"{len(tests)} test geçti.")
