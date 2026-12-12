"""Görsel veri denetimi (yalnızca train ve validation; test kullanılmaz). Eğitim yapmaz.

1) Site6 etiket incelemesi: other coral dead / algae covered substrate / hard substrate.
   - Genel bakış sayfaları: RGB | GT (odak sınıflar renkli) | kontrol modeli tahmini (ss050).
   - Saf sınıf yamaları: her sınıf için site6-val, site30-val ve train (site6 hariç tüm train) kaynaklarından
     GT'de sınıf saflığı >= %90 olan 256x256 yamalar. Aynı görsel yapının farklı sitelerde farklı etiket alıp
     almadığını görmek için.
2) Site30 yakın kare incelemesi: validation dosya adındaki kare numarası, aynı site'taki bir train karesine
   <= 25 olan görüntüler, en yakın train karesiyle yan yana; benzerlik ölçüsü ve rastgele çift tabanı.

Kullanım: .venv\\Scripts\\python.exe scripts\\data_audit.py --out outputs/data_audit
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reefseg import config  # noqa: E402
from reefseg.data import (image_paths, load_class_mapping, load_sample_tensors, load_split,  # noqa: E402
                          site_of_path)
from reefseg.inference import InferenceMethod, predict_labels  # noqa: E402
from reefseg.model import build_model  # noqa: E402

FOCUS = {18: ("other coral dead", (230, 40, 40)), 5: ("algae covered substrate", (40, 200, 60)),
         21: ("hard substrate", (240, 220, 40))}
OTHER_COLOR, VOID_COLOR = (90, 90, 90), (0, 0, 0)
COUNTS = ROOT / "outputs" / "half_res_rfs" / "analysis" / "train_val_class_pixel_counts.npz"
PATCH, PURITY = 256, 0.9


def stem(path):
    return Path(str(path)).name.replace("_leftImg8bit.png", "").rsplit(".", 1)[0]


def colorize(legacy):
    out = np.empty(legacy.shape + (3,), np.uint8)
    out[:] = OTHER_COLOR
    out[legacy == 0] = VOID_COLOR
    for cid, (_, color) in FOCUS.items():
        out[legacy == cid] = color
    return out


def legacy_mask(split, index, mapping):
    return mapping.lut[np.asarray(split[int(index)]["label"])]


def overview_sheets(val, mapping, model, device, indices, title, path_prefix, per_sheet=6):
    method = InferenceMethod(name="ss050", mode="sliding", window=512, stride=256, weighting="gaussian",
                             input_scale=0.5)
    files = []
    for start in range(0, len(indices), per_sheet):
        chunk = indices[start:start + per_sheet]
        fig, axes = plt.subplots(len(chunk), 3, figsize=(15, 2.6 * len(chunk)))
        axes = np.atleast_2d(axes)
        for row, idx in enumerate(chunk):
            image, mask = load_sample_tensors(val, idx, mapping, image_scale=0.5)
            with torch.inference_mode():
                pred, _ = predict_labels(model, image.to(device), method, output_size=tuple(mask.shape))
            pred = pred.cpu().numpy()
            gt = mask.numpy()
            rgb = np.asarray(val[int(idx)]["image"].convert("RGB"))
            pred_vis = pred.copy()
            pred_vis[gt == 0] = 0                    # void bölgeler tahminde de siyah gösterilir
            shares = {FOCUS[c][0]: (gt == c).sum() / max((gt > 0).sum(), 1) for c in FOCUS}
            axes[row, 0].imshow(rgb)
            axes[row, 0].set_title(f"val #{idx} {stem(image_paths_cache[idx])}", fontsize=8)
            axes[row, 1].imshow(colorize(gt))
            axes[row, 1].set_title("GT  " + "  ".join(f"{k[:12]} {v:.0%}" for k, v in shares.items()), fontsize=8)
            axes[row, 2].imshow(colorize(pred_vis))
            axes[row, 2].set_title("kontrol tahmini (ss050)", fontsize=8)
            for ax in axes[row]:
                ax.axis("off")
        fig.suptitle(f"{title}  |  kırmızı: other coral dead, yeşil: algae covered substrate, "
                     "sarı: hard substrate, gri: diğer, siyah: void", fontsize=10)
        fig.tight_layout()
        name = f"{path_prefix}_{start // per_sheet + 1}.png"
        fig.savefig(OUT / name, dpi=80)
        plt.close(fig)
        files.append(name)
    return files


def pure_patches(split, mapping, candidates, class_id, n, rng, stride=128):
    """Adaylardan GT saflığı >= PURITY olan PATCH x PATCH yamalar (görüntü başına en fazla 2)."""
    patches = []
    for idx in candidates:
        if len(patches) >= n:
            break
        legacy = legacy_mask(split, idx, mapping)
        hit = (legacy == class_id).astype(np.float32)
        valid = (legacy > 0).astype(np.float32)
        found = []
        for top in range(0, legacy.shape[0] - PATCH + 1, stride):
            for left in range(0, legacy.shape[1] - PATCH + 1, stride):
                v = valid[top:top + PATCH, left:left + PATCH].sum()
                if v > 0.8 * PATCH * PATCH and hit[top:top + PATCH, left:left + PATCH].sum() / v >= PURITY:
                    found.append((top, left))
        if not found:
            continue
        rng.shuffle(found)
        rgb = np.asarray(split[int(idx)]["image"].convert("RGB"))
        for top, left in found[:2]:
            patches.append((rgb[top:top + PATCH, left:left + PATCH], idx))
    return patches[:n]


def patch_grid(sources, mapping, rng, n=8):
    """Satır: (sınıf, kaynak); sütun: yamalar."""
    rows = [(cid, src) for cid in FOCUS for src in sources]
    fig, axes = plt.subplots(len(rows), n, figsize=(2 * n, 2.1 * len(rows)))
    counts = []
    for r, (cid, (src_name, split, cands)) in enumerate(zip([c for c, _ in rows], [s for _, s in rows])):
        cand = cands(cid)
        patches = pure_patches(split, mapping, cand, cid, n, rng)
        counts.append({"class": FOCUS[cid][0], "source": src_name, "candidate_images": len(cand),
                       "patches_found": len(patches)})
        for c in range(n):
            ax = axes[r, c]
            ax.axis("off")
            if c < len(patches):
                ax.imshow(patches[c][0])
                ax.set_title(f"#{patches[c][1]}", fontsize=6)
        axes[r, 0].text(-0.1, 0.5, f"{FOCUS[cid][0][:18]}\n{src_name}", transform=axes[r, 0].transAxes,
                        ha="right", va="center", fontsize=8)
    fig.suptitle(f"GT saflığı >= %{int(PURITY * 100)} olan {PATCH}x{PATCH} yamalar (tam çözünürlük)", fontsize=10)
    fig.tight_layout(rect=(0.08, 0, 1, 0.97))
    fig.savefig(OUT / "class_patches_site6_vs_site30_vs_train.png", dpi=80)
    plt.close(fig)
    return counts


def thumb(img, size=(256, 128)):
    return np.asarray(img.convert("L").resize(size, Image.Resampling.BILINEAR), dtype=np.float32)


def ncc(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-9))


def near_frame_audit(val, train, val_stems, train_stems, max_gap=25):
    def parts(s):
        site, seq, frame = s.split("_")[:3]
        return site, int(seq), int(frame)
    tr = [(i, *parts(s)) for i, s in enumerate(train_stems) if s.startswith("site30_")]
    va = [(i, *parts(s)) for i, s in enumerate(val_stems) if s.startswith("site30_")]
    tr_frames = np.array([t[3] for t in tr])
    rows = []
    for vi, _, vseq, vframe in va:
        j = int(np.argmin(np.abs(tr_frames - vframe)))
        gap = int(abs(tr_frames[j] - vframe))
        if gap <= max_gap:
            rows.append({"val_index": vi, "val_stem": val_stems[vi], "train_index": tr[j][0],
                         "train_stem": train_stems[tr[j][0]], "frame_gap": gap})
    table = pd.DataFrame(rows)
    thumbs_val = {r.val_index: thumb(val[r.val_index]["image"]) for r in table.itertuples()}
    thumbs_tr = {r.train_index: thumb(train[r.train_index]["image"]) for r in table.itertuples()}
    table["ncc_gray_256x128"] = [ncc(thumbs_val[r.val_index], thumbs_tr[r.train_index]) for r in table.itertuples()]
    table["mean_abs_diff_0_255"] = [float(np.abs(thumbs_val[r.val_index] - thumbs_tr[r.train_index]).mean())
                                    for r in table.itertuples()]
    # Taban: aynı validation görüntüsü ile rastgele 20 site30 train görüntüsü arasındaki en yüksek NCC
    rng = np.random.default_rng(0)
    base = []
    for r in table.itertuples():
        others = rng.choice([t[0] for t in tr if t[0] != r.train_index], size=20, replace=False)
        base.append(max(ncc(thumbs_val[r.val_index], thumb(train[int(o)]["image"])) for o in others))
    table["baseline_max_ncc_20_random_site30_train"] = base

    files = []
    per_sheet = 4
    for start in range(0, len(table), per_sheet):
        chunk = table.iloc[start:start + per_sheet]
        fig, axes = plt.subplots(len(chunk), 3, figsize=(15, 2.7 * len(chunk)))
        axes = np.atleast_2d(axes)
        for row, r in enumerate(chunk.itertuples()):
            v = np.asarray(val[r.val_index]["image"].convert("RGB"))
            t = np.asarray(train[r.train_index]["image"].convert("RGB"))
            axes[row, 0].imshow(v)
            axes[row, 0].set_title(f"VAL {r.val_stem}", fontsize=8)
            axes[row, 1].imshow(t)
            axes[row, 1].set_title(f"TRAIN {r.train_stem} (kare farkı {r.frame_gap})", fontsize=8)
            axes[row, 2].imshow(np.abs(v.astype(np.int16) - t.astype(np.int16)).mean(2), cmap="magma", vmin=0, vmax=120)
            axes[row, 2].set_title(f"|fark|  NCC {r.ncc_gray_256x128:.2f} (rastgele taban {r.baseline_max_ncc_20_random_site30_train:.2f})",
                                   fontsize=8)
            for ax in axes[row]:
                ax.axis("off")
        fig.tight_layout()
        name = f"site30_near_frames_{start // per_sheet + 1}.png"
        fig.savefig(OUT / name, dpi=80)
        plt.close(fig)
        files.append(name)
    table.to_csv(OUT / "site30_near_frame_pairs.csv", index=False)
    return table, files


def main():
    global OUT, image_paths_cache
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="outputs/data_audit")
    args = parser.parse_args()
    OUT = ROOT / args.out
    if (OUT / "audit_meta.json").exists():
        raise FileExistsError(f"{OUT} zaten var; üzerine yazılmaz.")
    OUT.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mapping = load_class_mapping()
    val, train = load_split("validation"), load_split("train")
    val_paths, train_paths = image_paths(val), image_paths(train)
    image_paths_cache = val_paths
    val_stems, train_stems = [stem(p) for p in val_paths], [stem(p) for p in train_paths]
    val_sites = np.array([site_of_path(p) for p in val_paths])
    train_sites = np.array([site_of_path(p) for p in train_paths])

    counts = np.load(COUNTS)
    vf, tf = counts["val_full"], counts["train_full"]
    # Satır sırası denetimi: kayıtlı sayımlar bu split sırasına ait mi (ilk 3 görüntüde yeniden say)
    for i in range(3):
        lm = legacy_mask(val, i, mapping)
        assert np.array_equal(np.bincount(lm.ravel(), minlength=40), vf[i]), "val sayım sırası uyuşmuyor"
        lm = legacy_mask(train, i, mapping)
        assert np.array_equal(np.bincount(lm.ravel(), minlength=40), tf[i]), "train sayım sırası uyuşmuyor"

    state = torch.load(ROOT / "checkpoints_half_res_aspp_control" / "best_model.pth", map_location="cpu",
                       weights_only=False)
    model = build_model("unet", num_classes=config.NUM_CLASSES, normalization="gn")
    model.load_state_dict(state["model_state_dict"])
    model.to(device).eval()

    # --- 1) site6 ---
    s6 = np.flatnonzero(val_sites == "site6")
    valid6 = vf[s6, 1:].sum(1)
    table = pd.DataFrame({"val_index": s6, "stem": [val_stems[i] for i in s6]})
    for cid, (name, _) in FOCUS.items():
        table[f"share_{name}"] = vf[s6, cid] / valid6
    table.to_csv(OUT / "site6_focus_class_shares.csv", index=False)
    ocd_sorted = table.sort_values("share_other coral dead", ascending=False)
    top_ocd = ocd_sorted[ocd_sorted["share_other coral dead"] > 0]["val_index"].tolist()[:12]
    acs_only = table[(table["share_other coral dead"] < 0.02) & (table["share_algae covered substrate"] > 0.05)]
    files = overview_sheets(val, mapping, model, device, top_ocd, "site6: other coral dead en yüksek 12 görüntü",
                            "site6_overview_ocd")
    files += overview_sheets(val, mapping, model, device, acs_only["val_index"].tolist()[:6],
                             "site6: other coral dead < %2, algae covered substrate > %5", "site6_overview_acs")

    rng = np.random.default_rng(0)

    def cands(split_counts, idx_pool):
        def f(cid):
            pool = idx_pool[np.argsort(-split_counts[idx_pool, cid] / np.maximum(split_counts[idx_pool, 1:].sum(1), 1))]
            return [int(i) for i in pool if split_counts[i, cid] > 0][:40]
        return f
    sources = [("val site6", val, cands(vf, s6)),
               ("val site30", val, cands(vf, np.flatnonzero(val_sites == "site30"))),
               ("train (tüm siteler)", train, cands(tf, np.arange(len(train))))]
    patch_counts = patch_grid(sources, mapping, rng)

    # Train'deki OCD/ACS/HS piksel payı site bazında (etiket konvansiyonu karşılaştırması)
    site_share = []
    for site in sorted(set(train_sites) | {"site6", "site30"}, key=lambda s: int(s[4:])):
        for split_name, sites_arr, arr in (("train", train_sites, tf), ("val", val_sites, vf)):
            m = sites_arr == site
            if m.any():
                tot = arr[m, 1:].sum()
                site_share.append({"split": split_name, "site": site, "images": int(m.sum()),
                                   **{FOCUS[c][0]: arr[m, c].sum() / tot for c in FOCUS}})
    pd.DataFrame(site_share).to_csv(OUT / "focus_class_share_by_site.csv", index=False)

    # --- 2) site30 yakın kareler ---
    near, near_files = near_frame_audit(val, train, val_stems, train_stems)

    meta = {"test_used": False, "overview_files": files, "patch_counts": patch_counts,
            "near_frame_files": near_files, "near_frame_pairs": len(near),
            "model_for_predictions": "checkpoints_half_res_aspp_control/best_model.pth (epoch 72), ss050"}
    with open(OUT / "audit_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(json.dumps(meta, indent=1, ensure_ascii=False))
    print(near.round(3).to_string())


if __name__ == "__main__":
    main()
