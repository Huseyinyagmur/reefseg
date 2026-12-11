"""notebooks/18_repeat_factor_sampling.ipynb dosyasını üretir (çıktısız)."""
import json
import sys
from pathlib import Path

OUT = Path(sys.argv[1])


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


cells = [
md(r"""
# ReefSeg – Deney 18: Repeat Factor Sampling (kontrollü karşılaştırma)

**Soru.** Görüntü düzeyi Repeat Factor Sampling (LVIS), E15 GroupNorm U-Net'in nadir sınıflarını iyileştirir mi? Bunu sık sınıflarda kabul edilemez bir kayıp ve mIoU kaybı olmadan yapabilir mi?

**Tasarım.** İki koşu aynı E15 epoch 58 durumundan başlar ve 59–90 arası 32 sanal epoch boyunca eğitilir (14.320 adım/epoch). Veri, augmentation (hafif geometrik), loss, LR, scheduler, seed, mimari ve validation hattı iki koşuda aynıdır. **Tek fark sampler'dır.**

| Koşu | Config | Sampler | Durum |
|---|---|---|---|
| Kontrol | `configs/half_res_aspp_control.json` | grouped (her görüntü pass başına 1 kez) | Epoch 71'de durdu → **resume** ile 90'a tamamlanacak |
| RFS | `configs/half_res_rfs.json` | rfs, t=0.1, max, r≤4 | Yeni koşu (E15 ep58'den) |

**RFS:**
- f_c, sınıfın geçtiği **train** görüntülerinin oranıdır. Yarım çözünürlükte ≥1 piksel varlık sayılır.
- r_c = max(1, √(0.1/f_c)) ve r_i = min(4, max_{c∈i} r_c).
- Her pass'te tam 1790 çekim yapılır (systematic resampling); görüntü i, ⌊λ_i⌋ veya ⌈λ_i⌉ kez seçilir (λ_i = 1790·r_i/Σr).
- Aynı pass'te tekrar seçilen görüntü farklı bir crop ve flip alır. Izgara crop'u yalnızca ilk çekime aittir.

**Ön analiz** (`outputs/half_res_rfs/analysis/`):
- 15 sınıf r>1 alır; görüntülerin %47.7'si r>1; r_max 3.245.
- En nadir 13 sınıfta görüntü maruziyeti ×1.51.
- `other coral dead` ve `branching alive` RFS ile hedeflenmiyor (f_img 0.145 ve 0.43). `other coral dead`'in validation pikselinin %94.6'sı train'de olmayan site6'da.

**Ön-kayıtlı ölçütler:**
- **Birincil:** son 8 epoch'un ortalama mIoU'su (RFS − kontrol).
- **İkincil:**
  - En iyi checkpoint'lerin eşleştirilmiş görüntü bootstrap'i.
  - Yükseltilen 15 sınıfın ortalama IoU'su ve diğer sınıfların kaybı (kabul: < 0.005).
  - Site bazında mIoU (site30 / site6).
  - Validation'da ≤3 görüntüde bulunan sınıflar hariç mIoU.
- Validation gürültüsü: std ≈ 0.0056 (kontrol ep59–71). Bu mertebedeki farklar anlamlı sayılmaz.
"""),
md(r"""
### Eğitimi başlatma (manuel)

Kernel: `.venv (3.11.9)`. Eğitim yalnızca **Bölüm 7** hücresinde ve `START_TRAINING = True` iken başlar. Varsayılan `False`'tur; notebook'u açıp Run All yapmak eğitim başlatmaz.

**1. oturum – kontrol koşusunu tamamla (epoch 72→90, ~10.5 saat):**
1. Aşağıdaki hücrede `RUN = "control"` ve `START_TRAINING = True` yap. `RESUME` otomatik olarak `True` olur.
2. **Run All.** Bölüm 1–6 kontrolleri yapar (~3–4 dk, testler dahil), Bölüm 7 eğitimi başlatır.

**2. oturum – RFS koşusu (epoch 59→90, ~17 saat):**
1. `RUN = "rfs"`, `START_TRAINING = True` yap. `RESUME` otomatik olarak `False` olur.
2. **Run All.**

**Kesilirse:** aynı `RUN` ile `RESUME_RFS = True` (yalnızca RFS için) yapıp yeniden çalıştır. Son tamamlanan sanal epoch'tan devam eder; yarım kalan epoch baştan tekrarlanır. Config'i (özellikle `max_epochs`) değiştirme; resume farklı config'i reddeder.

Uzun koşu boyunca uyku/hazırda bekleme modunu kapat ve şarj kablosunu takılı tut. Bölüm 7; testler geçmezse, korunan checkpoint'lerin hash'i değişmişse veya kontrol checkpoint'i beklenen durumda değilse eğitimi **başlatmaz**.

İki koşu sırası sonucu etkilemez: başlangıç durumu aynıdır, crop planı ve sampler sırası deterministiktir.
"""),
code(r"""
import json, subprocess, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path.cwd().resolve().parent if Path.cwd().name == "notebooks" else Path.cwd().resolve()
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from reefseg import config
from reefseg.data import load_class_mapping, load_split
from reefseg.metrics import metrics_from_confusion, paired_bootstrap_difference
from reefseg.model import file_sha256
from reefseg.sampling import repeat_factors
from reefseg.training import (TrainingConfig, build_train_loader, check_steps_per_epoch, global_pass_index,
                              run_training)

# ---- Çalıştırma bayrakları -------------------------------------------------
RUN = "control"          # "control" (epoch 71'den resume) veya "rfs" (E15 ep58'den yeni koşu)
START_TRAINING = False   # True yapılmadıkça Bölüm 7 eğitim BAŞLATMAZ
RESUME_RFS = False       # Yalnızca kesilen bir RFS koşusunu sürdürmek için True

CONFIGS = {"control": PROJECT_ROOT / "configs" / "half_res_aspp_control.json",
           "rfs": PROJECT_ROOT / "configs" / "half_res_rfs.json"}
cfgs = {name: TrainingConfig.from_json(path) for name, path in CONFIGS.items()}
RESUME = True if RUN == "control" else RESUME_RFS   # kontrol her zaman epoch 71 checkpoint'inden sürer
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
E15_BEST = PROJECT_ROOT / "checkpoints_half_res_geo_aug" / "best_model.pth"
CONTROL_SNAPSHOT = cfgs["control"].checkpoint_path / "snapshot_ep71"
ANALYSIS = PROJECT_ROOT / "outputs" / "half_res_rfs" / "analysis"
assert RUN in cfgs and all(c.init_checkpoint_path == E15_BEST.resolve() for c in cfgs.values())
print("Cihaz:", DEVICE, torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "")
print("Seçili koşu:", RUN, "| START_TRAINING:", START_TRAINING, "| RESUME:", RESUME)
"""),
md("## 1. Korunan dosyalar (yalnızca okunur)"),
code(r"""
PROTECTED_FILES = [E15_BEST,
                   PROJECT_ROOT / "checkpoints_half_res_geo_aug" / "latest_model.pth",
                   PROJECT_ROOT / "checkpoints_half_resolution" / "best_model.pth",
                   CONTROL_SNAPSHOT / "best_model.pth", CONTROL_SNAPSHOT / "latest_model.pth",
                   ANALYSIS / "train_val_class_pixel_counts.npz"]
if RUN == "rfs":   # RFS koşusu sırasında kontrolün checkpoint'leri de değişmemeli
    PROTECTED_FILES += [cfgs["control"].best_checkpoint_file, cfgs["control"].latest_checkpoint_file]
hashes_before = {str(p.relative_to(PROJECT_ROOT)): file_sha256(p) for p in PROTECTED_FILES if p.is_file()}
missing = [str(p.relative_to(PROJECT_ROOT)) for p in PROTECTED_FILES if not p.is_file()]
assert not missing, f"Eksik korunan dosya: {missing}"
for k, v in hashes_before.items():
    print(f"{k:62s} {v[:16]}…")
for name, c in cfgs.items():
    print(f"{name:8s} yazma klasörü: {c.checkpoint_path.relative_to(PROJECT_ROOT)} | {c.output_path.relative_to(PROJECT_ROOT)} "
          f"(mevcut checkpoint: {[f.name for f in c.checkpoint_path.glob('*.pth')] if c.checkpoint_path.exists() else 'yok'})")
"""),
md("## 2. Konfigürasyon farkı (yalnızca sampler, ad, klasörler ve notlar farklı olmalı)"),
code(r"""
r, c = cfgs["rfs"].to_dict(), cfgs["control"].to_dict()
diff = {k: (c[k], r[k]) for k in r if r[k] != c[k] and k != "notes"}
display(pd.DataFrame(diff, index=["control", "rfs"]).T)
ALLOWED = {"experiment_name", "checkpoint_dir", "output_dir", "sampler"}
assert set(diff) <= ALLOWED, set(diff) - ALLOWED
rfs_cfg = cfgs["rfs"]
assert (rfs_cfg.rfs_threshold, rfs_cfg.rfs_aggregation, rfs_cfg.rfs_max_repeat, rfs_cfg.rfs_min_pixels) == (0.1, "max", 4.0, 1)
print("RFS ayarları:", rfs_cfg.rfs_threshold, rfs_cfg.rfs_aggregation, rfs_cfg.rfs_max_repeat, rfs_cfg.rfs_min_pixels)
"""),
md(r"""
## 3. Kontrol koşusunun durumu

Kontrolün `latest_model.pth` dosyası, RFS koşusu başlamadan önce epoch 90'a ulaşmış olmalı; en azından resume edilebilir durumda olmalı. Epoch 71 anlık görüntüsü `snapshot_ep71/` altında saklanır.
"""),
code(r"""
ctrl = cfgs["control"]
state = torch.load(ctrl.latest_checkpoint_file, map_location="cpu", weights_only=False)
ctrl_epoch, ctrl_best = int(state["epoch"]), (float(state["best_miou"]), int(state["best_epoch"]))
ctrl_lr = state["optimizer_state_dict"]["param_groups"][0]["lr"]
ctrl_patience = int(state["patience_counter"])
del state
print(f"Kontrol latest: epoch {ctrl_epoch} | best mIoU {ctrl_best[0]:.4f} (epoch {ctrl_best[1]}) | LR {ctrl_lr:.2e} "
      f"| early stop {ctrl_patience}/{ctrl.early_stopping_patience} | max_epochs {ctrl.max_epochs}")
snap_same = file_sha256(ctrl.latest_checkpoint_file) == file_sha256(CONTROL_SNAPSHOT / "latest_model.pth")
print("latest == snapshot_ep71:", snap_same)
hist = pd.read_csv(ctrl.history_file)
display(hist[["epoch", "mIoU", "learning_rate", "best_miou", "early_stopping_counter"]].tail(6).round(4)
        .assign(learning_rate=hist["learning_rate"].tail(6).map("{:.1e}".format)))
assert hist["epoch"].iloc[-1] == ctrl_epoch, "history ile checkpoint epoch'u tutarsız"
CONTROL_STATE_OK = ctrl_epoch >= 71 and (RUN != "control" or ctrl_epoch < ctrl.max_epochs)
if RUN == "rfs" and ctrl_epoch < ctrl.max_epochs:
    print(f"UYARI: kontrol henüz {ctrl_epoch}/{ctrl.max_epochs}. RFS yine başlatılabilir, ama karşılaştırma iki koşu da 90'a ulaşınca yapılmalı.")
print("CONTROL_STATE_OK:", CONTROL_STATE_OK)
"""),
md(r"""
## 4. RFS sampler – gerçek train verisiyle kuru kontrol (eğitim değil)

- Train maskelerinden faktörler yeniden hesaplanır (~20 sn) ve ön analizle karşılaştırılır.
- Epoch 59'un 4 pass'i doğrulanır: her pass 1790 çekim ve 3580 adım.
- Validation ve test bu hesaba girmez; `compute_class_presence` 'train' dışındaki split'leri reddeder.
"""),
code(r"""
mapping = load_class_mapping()
train_hf = load_split("train")
t0 = time.time()
rfs_dataset, rfs_sampler, rfs_loader = build_train_loader(rfs_cfg, train_hf, mapping)
print(f"Sampler kuruldu: {time.time() - t0:.0f} sn | adım/sanal epoch: {check_steps_per_epoch(rfs_cfg, rfs_loader):,}")

counts = np.load(ANALYSIS / "train_val_class_pixel_counts.npz")
r_ref, _, _ = repeat_factors(counts["train_half"][:, 1:] > 0, 0.1, "max", 4.0)
SAMPLER_OK = (np.array_equal(rfs_sampler.presence, counts["train_half"][:, 1:] > 0)
              and np.allclose(rfs_sampler.repeat_factors, r_ref))
print("Presence ve faktörler ön analizle aynı:", SAMPLER_OK, "| özet", rfs_sampler.fingerprint[:16])

class_table = pd.DataFrame({"sınıf": [mapping.name(c) for c in range(1, 40)],
                            "train görüntü": rfs_sampler.presence.sum(0),
                            "f_img": rfs_sampler.class_frequency, "r_c": rfs_sampler.class_factors,
                            "val görüntü": (counts["val_half"][:, 1:] > 0).sum(0)})
display(class_table[class_table["r_c"] > 1].sort_values("f_img").round(3))
r = rfs_sampler.repeat_factors
print(f"r>1 görüntü: %{100 * (r > 1).mean():.1f} | r_max {r.max():.3f} | r yüzdelikleri (50/90/99): "
      f"{np.percentile(r, [50, 90, 99]).round(2)}")
pass_rows = []
for p in range(4):
    rfs_sampler.set_epoch(global_pass_index(59, p, 4))
    pass_rows.append({"pass": p, **rfs_sampler.verify_pass()})
display(pd.DataFrame(pass_rows))
"""),
md("## 5. Tekrarlanan çekimler farklı crop alır (gerçek görüntü)"),
code(r"""
from reefseg.sampling import decode_crop_index
rfs_dataset.set_pass(59, 0)
rfs_sampler.set_epoch(global_pass_index(59, 0, 4))
n, k = len(train_hf), rfs_dataset.crops_per_image
repeats = [i for i in rfs_sampler if decode_crop_index(i, n, k)[2] > 0][:4]
rows = []
for i in repeats:
    img, crop, occ = decode_crop_index(i, n, k)
    x_rep, y_rep = rfs_dataset[i]
    x_first, _ = rfs_dataset[img * k + crop]
    rows.append({"görüntü": img, "crop": crop, "occ": occ, "plan occ0": rfs_dataset.crop_plan(img, 0)[crop],
                 f"plan occ": rfs_dataset.crop_plan(img, occ)[crop], "farklı piksel": not torch.equal(x_rep, x_first),
                 "maske ID aralığı": (int(y_rep.min()), int(y_rep.max())), "şekil": tuple(x_rep.shape)})
display(pd.DataFrame(rows))
REPEATS_OK = all(row["farklı piksel"] for row in rows) and len(rows) > 0
del rfs_dataset, rfs_loader
"""),
md("## 6. Testler (eğitim için ön koşul)"),
code(r"""
TEST_FILES = ["test_repeat_factor_sampling.py", "test_residual_aspp.py", "test_reefseg_core.py",
              "test_half_resolution.py", "test_half_res_geo_aug.py", "test_logit_adjustment.py"]
test_results = {}
for name in TEST_FILES:
    t0 = time.perf_counter()
    proc = subprocess.run([sys.executable, str(PROJECT_ROOT / "tests" / name)], cwd=PROJECT_ROOT,
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    test_results[name] = {"returncode": proc.returncode, "passed": proc.stdout.count("PASS "),
                          "seconds": round(time.perf_counter() - t0)}
    if proc.returncode != 0:
        print(proc.stdout[-3000:], proc.stderr[-3000:])
display(pd.DataFrame(test_results).T)
TESTS_PASSED = all(r["returncode"] == 0 for r in test_results.values())
print("TESTS_PASSED:", TESTS_PASSED, "| toplam test:", sum(r["passed"] for r in test_results.values()))
"""),
md(r"""
## 7. Eğitim (yalnızca `START_TRAINING = True` ile)

- Bir oturumda **tek koşu** eğitilir (`RUN`).
- Kontrol `RESUME=True` ile epoch 72'den devam eder.
- RFS ilk kez `RESUME=False` ile başlar. Hedef klasörde checkpoint varsa hata verir, üzerine yazmaz.
- Model seçimi validation sliding-window mIoU ile yapılır.
"""),
code(r"""
hashes_now = {str(p.relative_to(PROJECT_ROOT)): file_sha256(p) for p in PROTECTED_FILES if p.is_file()}
READY_TO_TRAIN = (TESTS_PASSED and hashes_now == hashes_before and CONTROL_STATE_OK and SAMPLER_OK and REPEATS_OK
                  and DEVICE.type == "cuda")
print({"TESTS_PASSED": TESTS_PASSED, "hash aynı": hashes_now == hashes_before, "CONTROL_STATE_OK": CONTROL_STATE_OK,
       "SAMPLER_OK": SAMPLER_OK, "REPEATS_OK": REPEATS_OK, "CUDA": DEVICE.type == "cuda"})
print("READY_TO_TRAIN:", READY_TO_TRAIN, "| RUN:", RUN, "| RESUME:", RESUME)
if START_TRAINING and READY_TO_TRAIN:
    val_hf = load_split("validation")
    summary = run_training(cfgs[RUN], train_hf, val_hf, mapping, DEVICE, resume=RESUME)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
else:
    print("Eğitim başlatılmadı (START_TRAINING=False veya ön koşullar sağlanmadı).")
"""),
md(r"""
## 8. Karşılaştırma (iki koşu da bittiğinde çalışır)

- **Birincil:** son 8 epoch'un ortalama mIoU'su.
- **İkincil:**
  - En iyi checkpoint'lerin eşleştirilmiş bootstrap'i.
  - Site bazında mIoU (site30 train'de de var; site6 ve site29 train'de yok).
  - Sınıf grupları: RFS'nin yükselttiği 15 sınıf ve diğerleri.
  - Validation'da ≤3 görüntüde bulunan sınıflar hariç mIoU.
- LR izleri de gösterilir: ReduceLROnPlateau validation mIoU'ya bağlı olduğundan iki kolun LR takvimi ayrışabilir.
"""),
code(r"""
histories = {n: c.history_file for n, c in cfgs.items()}
if all(p.is_file() for p in histories.values()):
    h = {n: pd.read_csv(p) for n, p in histories.items()}
    h["control"] = h["control"][h["control"]["epoch"] >= 59]
    cols = ["mIoU", "mean_dice", "pixel_accuracy", "train_loss", "val_loss", "learning_rate"]
    wide = pd.concat({n: d.set_index("epoch")[[c for c in cols if c in d]] for n, d in h.items()}, axis=1)
    for n in h:   # LR, yuvarlamadan önce biçimlenir (5e-05 -> 0.0 olmasın)
        wide[(n, "learning_rate")] = wide[(n, "learning_rate")].map("{:.1e}".format)
    display(wide.round(4))
    summary_rows = {n: {"epoch sayısı": len(d), "son epoch": int(d["epoch"].iloc[-1]),
                        "son 8 ort. mIoU": d["mIoU"].tail(8).mean(), "son 8 std": d["mIoU"].tail(8).std(),
                        "en iyi mIoU": d["mIoU"].max(), "en iyi epoch": int(d.loc[d["mIoU"].idxmax(), "epoch"]),
                        "LR düşüş epoch'ları": d.loc[d["learning_rate"].diff() < 0, "epoch"].tolist()}
                    for n, d in h.items()}
    display(pd.DataFrame(summary_rows))
    both_done = all(int(d["epoch"].iloc[-1]) == cfgs[n].max_epochs for n, d in h.items())
    print("İki koşu da 90'a ulaştı:", both_done, "| son-8 farkı (RFS − kontrol): "
          f"{summary_rows['rfs']['son 8 ort. mIoU'] - summary_rows['control']['son 8 ort. mIoU']:+.4f}")
else:
    print("Karşılaştırma için iki koşunun da training_history.csv dosyası gerekli:",
          {n: p.is_file() for n, p in histories.items()})
"""),
code(r"""
paired = {n: c.output_path / "best_validation" / "half_res_sliding512_s256_gauss_confusions.npz" for n, c in cfgs.items()}
if all(p.is_file() for p in paired.values()):
    data = {n: np.load(p) for n, p in paired.items()}
    assert np.array_equal(data["control"]["image_indices"], data["rfs"]["image_indices"])
    conf = {n: d["per_image_confusion"] for n, d in data.items()}
    diff = paired_bootstrap_difference(conf["control"], conf["rfs"], n_boot=2000)
    print(f"En iyi checkpoint'ler, RFS − kontrol: {diff['point_difference']:+.4f} "
          f"[%95 {diff['low']:+.4f}, {diff['high']:+.4f}], P(RFS daha iyi) = {diff['probability_b_better']:.3f}")

    sites = pd.read_csv(ANALYSIS / "train_val_stem_site.csv")
    # Site satırları HF "instances" config sırasındadır; "default" ile aynı sıra label byte hash'leriyle
    # doğrulandı (170/170, bkz. analysis/README.md). Burada boyut ve indeks aralığı da kontrol edilir.
    val_site_rows = sites[sites["split"] == "validation"]["site"].to_numpy()
    assert len(val_site_rows) == config.EXPECTED_SPLIT_SIZES["validation"]
    assert np.array_equal(np.sort(data["rfs"]["image_indices"]), np.arange(len(val_site_rows)))
    val_sites = val_site_rows[data["rfs"]["image_indices"]]
    val_images = (counts["val_half"][:, 1:] > 0).sum(0)
    boosted = rfs_sampler.class_factors > 1
    reliable = val_images > 3
    rows = {}
    for n, cm in conf.items():
        m = metrics_from_confusion(cm.sum(0))
        iou = np.asarray(m["iou"], dtype=float)
        row = {"mIoU": m["mIoU"],
               "mIoU (val ≤3 görüntü sınıfları hariç)": np.nanmean(iou[reliable]),
               "yükseltilen 15 sınıf ort. IoU": np.nanmean(iou[boosted]),
               "diğer sınıflar ort. IoU": np.nanmean(iou[~boosted])}
        for site in ("site30", "site6"):
            row[f"mIoU {site}"] = metrics_from_confusion(cm[val_sites == site].sum(0))["mIoU"]
        rows[n] = row
    table = pd.DataFrame(rows)
    table["RFS − kontrol"] = table["rfs"] - table["control"]
    display(table.round(4))

    FOCUS = ["other coral dead", "branching alive", "sea urchin", "hard substrate", "algae covered substrate",
             "meandering bleached", "massive/meandering bleached", "dead clam", "clam"]
    names = mapping.legacy_names
    per_class = pd.DataFrame({n: metrics_from_confusion(cm.sum(0))["iou"] for n, cm in conf.items()},
                             index=[names[i] for i in range(1, 40)])
    per_class["Δ"] = per_class["rfs"] - per_class["control"]
    per_class["r_c"] = rfs_sampler.class_factors
    per_class["val görüntü"] = val_images
    display(per_class.loc[FOCUS].round(4))
    display(per_class.sort_values("Δ").round(4))
else:
    print("En az bir koşuda 'best_validation' yok (E15'in 0.2378 değerini geçen epoch olmamış olabilir); "
          "karşılaştırma epoch geçmişine dayanır.", {n: p.is_file() for n, p in paired.items()})
"""),
md("## 9. Son koruma kontrolü"),
code(r"""
hashes_after = {str(p.relative_to(PROJECT_ROOT)): file_sha256(p) for p in PROTECTED_FILES if p.is_file()}
assert hashes_after == hashes_before, "Korunan bir dosya değişti!"
print("Korunan dosyalar değişmedi:", len(hashes_after))
"""),
]

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": ".venv (3.11.9)", "language": "python", "name": "python3"},
                   "language_info": {"name": "python", "version": "3.11.9"}},
      "nbformat": 4, "nbformat_minor": 5}
for i, cell in enumerate(nb["cells"]):
    cell["id"] = f"e18-{i:02d}"
OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print("yazıldı", OUT)
