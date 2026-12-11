"""RFS ön analizi: görüntü düzeyi frekans, odak sınıflar, site kayması, eşik karşılaştırması.

Girdi: rfs_counts.npz (train/val görüntü x sınıf piksel sayıları), hf_meta/instances_stem_site.csv.
RFS hesabı YALNIZCA train_half sayımlarını kullanır. Validation yalnızca kayma tanımı içindir.
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
OUT = HERE / "rfs_report"
OUT.mkdir(exist_ok=True)
z = np.load(HERE / "rfs_counts.npz")
names = z["names"]
tr, va = z["train_half"], z["val_half"]          # yarım çözünürlük (eğitimin gördüğü)
trf, vaf = z["train_full"], z["val_full"]
meta = pd.read_csv(HERE / "hf_meta" / "instances_stem_site.csv")
site_tr = meta[meta.split == "train"].site.to_numpy()
site_va = meta[meta.split == "validation"].site.to_numpy()
assert len(site_tr) == len(tr) == 1790 and len(site_va) == len(va) == 170
C = np.arange(1, 40)
N = len(tr)
pd.set_option("display.width", 250)

# ---------------------------------------------------------------- 1. görüntü düzeyi frekans
pres = tr[:, C] > 0
pres_full = trf[:, C] > 0
f_img = pres.mean(0)
pix = tr[:, C].sum(0)
f_pix = pix / pix.sum()
freq = pd.DataFrame({
    "class_id": C, "class_name": names[C],
    "train_images": pres.sum(0), "f_img": f_img,
    "train_images_fullres": pres_full.sum(0),
    "train_images_ge1pct": (tr[:, C] >= 0.01 * 512 * 1024).sum(0),
    "f_pix": f_pix,
    "median_px_when_present": [np.median(tr[pres[:, k], c]) if pres[:, k].any() else 0 for k, c in enumerate(C)],
    "train_sites": [len(set(site_tr[pres[:, k]])) for k in range(len(C))],
    "val_images": (va[:, C] > 0).sum(0),
    "val_f_pix": va[:, C].sum(0) / va[:, C].sum(),
})
freq["val_over_train_pix"] = freq.val_f_pix / freq.f_pix
freq = freq.sort_values("f_img")
freq.to_csv(OUT / "image_level_frequency.csv", index=False)
print("=== Görüntü düzeyi frekans (half-res, en nadirden) ===")
print(freq.round(4).to_string(index=False))

# ---------------------------------------------------------------- 2-3. odak sınıflar + site
FOCUS = {"other coral dead": 18, "branching alive": 11, "sea urchin": 30,
         "algae covered substrate": 5, "hard substrate": 21}
print("\n=== Site düzeyi ===")
print("train sites", len(set(site_tr)), "val sites", len(set(site_va)),
      "ortak", len(set(site_tr) & set(site_va)), "yalnızca val:", sorted(set(site_va) - set(site_tr)))
rows = []
for name, c in FOCUS.items():
    for split, cnt, sites in (("train", tr, site_tr), ("val", va, site_va)):
        df = pd.DataFrame({"site": sites, "px": cnt[:, c], "valid": cnt[:, 1:].sum(1), "has": cnt[:, c] > 0})
        g = df.groupby("site").agg(images=("px", "size"), images_with=("has", "sum"), px=("px", "sum"), valid=("valid", "sum"))
        g["site_frac"] = g.px / g.valid
        g["share_of_class"] = g.px / max(g.px.sum(), 1)
        g = g.reset_index(); g.insert(0, "split", split); g.insert(0, "class", name)
        rows.append(g)
site_tab = pd.concat(rows)
site_tab.to_csv(OUT / "focus_class_site_distribution.csv", index=False)

for name, c in FOCUS.items():
    t = site_tab[site_tab["class"] == name]
    trs, vas = t[t.split == "train"], t[t.split == "val"]
    v_img = va[:, c] > 0
    top_val_img = np.sort(va[:, c])[::-1]
    share_top5 = top_val_img[:5].sum() / max(top_val_img.sum(), 1)
    print(f"\n--- {name} (id {c}) ---")
    print(f"train: {int((tr[:, c] > 0).sum())} görüntü / {trs[trs.px > 0].shape[0]} site, piksel oranı {tr[:, c].sum() / tr[:, 1:].sum():.4f}")
    print(f"val:   {int(v_img.sum())} görüntü / {vas[vas.px > 0].shape[0]} site, piksel oranı {va[:, c].sum() / va[:, 1:].sum():.4f}; "
          f"en büyük 5 val görüntüsü sınıf pikselinin %{100 * share_top5:.1f}'i")
    print("val siteleri (sınıf pikseline göre):")
    vv = vas[vas.px > 0].sort_values("px", ascending=False).head(8)
    vv = vv.merge(trs[["site", "images", "images_with", "site_frac"]], on="site", how="left", suffixes=("", "_train"))
    print(vv[["site", "images", "images_with", "share_of_class", "site_frac", "images_train", "images_with_train", "site_frac_train"]]
          .round(4).to_string(index=False))
    print("train'de sınıfın en yoğun siteleri:")
    print(trs[trs.px > 0].sort_values("px", ascending=False).head(5)[["site", "images", "images_with", "share_of_class", "site_frac"]]
          .round(4).to_string(index=False))

# ---------------------------------------------------------------- 5-6. RFS eşik karşılaştırması
def repeat_factors(presence, t, agg="max"):
    f = presence.mean(0)
    r_c = np.maximum(1.0, np.sqrt(t / np.maximum(f, 1e-12)))
    r_c[f == 0] = 1.0
    m = np.where(presence, r_c[None, :], 1.0)
    if agg == "max":
        return m.max(1), r_c
    if agg == "mean_present":
        s = np.where(presence, r_c[None, :], 0).sum(1); k = presence.sum(1)
        return np.where(k > 0, s / np.maximum(k, 1), 1.0), r_c
    if agg == "prod":
        return m.prod(1), r_c
    raise ValueError(agg)


def exposure(r):
    """Sabit bütçe (epoch başına N görüntü çekimi) altında beklenen maruziyetler."""
    p = r / r.sum()
    exp_draws = N * p                                     # görüntü başına beklenen çekim
    img_exp = (exp_draws[:, None] * pres).sum(0)           # sınıfı içeren beklenen çekim
    pix_exp = (exp_draws[:, None] * tr[:, C]).sum(0)
    pix_share = pix_exp / pix_exp.sum()
    return exp_draws, img_exp, pix_share


base_draws, base_img, base_pix = exposure(np.ones(N))
summary, per_class = [], []
for agg in ("max", "mean_present", "prod"):
    for t in (0.05, 0.1, 0.2, 0.3):
        r, r_c = repeat_factors(pres, t, agg)
        draws, img_exp, pix_share = exposure(r)
        lam = draws
        p_unseen = np.exp(-lam)                            # Poisson yaklaşımı (çekim/pass)
        head = np.argsort(-f_img)[:13]; tail = np.argsort(f_img)[:13]
        summary.append({
            "agg": agg, "t": t,
            "classes_r>1": int((r_c > 1).sum()),
            "images_r>1_pct": 100 * (r > 1).mean(),
            "r_mean": r.mean(), "r_max": r.max(),
            "max_draws_per_image_per_pass": draws.max(),
            "min_draws": draws.min(),
            "head_img_prob_unseen_per_pass": p_unseen[r == 1].mean() if (r == 1).any() else 0,
            "tail_img_exposure_gain": (img_exp[tail] / base_img[tail]).mean(),
            "tail_pix_share_gain": (pix_share[tail] / base_pix[tail]).mean(),
            "head_pix_share_ratio": pix_share[head].sum() / base_pix[head].sum(),
            "hard_substrate_pix_ratio": pix_share[20] / base_pix[20],
            "other_coral_dead_img_gain": img_exp[17] / base_img[17],
            "other_coral_dead_pix_gain": pix_share[17] / base_pix[17],
            "branching_alive_img_gain": img_exp[10] / base_img[10],
            "sea_urchin_img_gain": img_exp[29] / base_img[29],
            "unique_images_per_pass_pct": 100 * (1 - p_unseen).mean(),
        })
        if agg == "max":
            per_class.append(pd.DataFrame({"t": t, "class_name": names[C], "f_img": f_img, "r_c": r_c,
                                           "img_exposure_gain": img_exp / base_img,
                                           "pix_share_base": base_pix, "pix_share_rfs": pix_share}))
summ = pd.DataFrame(summary)
summ.to_csv(OUT / "rfs_threshold_comparison.csv", index=False)
pd.concat(per_class).to_csv(OUT / "rfs_per_class_exposure.csv", index=False)
print("\n=== RFS eşik karşılaştırması (sabit bütçe: pass başına 1790 görüntü çekimi) ===")
print(summ.round(3).to_string(index=False))

pc = pd.concat(per_class)
print("\n=== agg=max, sınıf başına görüntü maruziyet kazancı (en nadir 15) ===")
piv = pc.pivot_table(index="class_name", columns="t", values="img_exposure_gain")
piv.insert(0, "f_img", pc[pc.t == 0.1].set_index("class_name").f_img)
print(piv.sort_values("f_img").head(15).round(3).to_string())
print("\nen çok azalan (agg=max):")
print(piv.sort_values(0.1).head(6).round(3).to_string())

# co-occurrence: nadir görüntülerde baskın sınıf payı
r, _ = repeat_factors(pres, 0.1, "max")
hi = r > 1
print(f"\nt=0.1, r>1 görüntülerde piksel payı: hard substrate {tr[hi, 21].sum() / tr[hi, 1:].sum():.3f} "
      f"(tüm train {tr[:, 21].sum() / tr[:, 1:].sum():.3f}), background {tr[hi, 7].sum() / tr[hi, 1:].sum():.3f} "
      f"(tüm {tr[:, 7].sum() / tr[:, 1:].sum():.3f})")
print("r dağılımı (t=0.1,max):", np.percentile(r, [50, 75, 90, 95, 99, 100]).round(2))
print("site başına beklenen çekim payı değişimi (t=0.1, en çok artan 5):")
sp = pd.DataFrame({"site": site_tr, "base": 1 / N, "rfs": r / r.sum()}).groupby("site").sum()
sp["ratio"] = sp.rfs / sp.base
print(sp.sort_values("ratio", ascending=False).head(5).round(3).to_string())
print(sp.sort_values("ratio").head(3).round(3).to_string())
