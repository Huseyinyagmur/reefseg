"""TTA değerlendirmesi (yalnızca validation): her model x 4 varyant, metrikler ve paired bootstrap.

Kullanım (proje kökünden):
    .venv\\Scripts\\python.exe scripts\\eval_tta.py --out outputs/tta_validation \
        --model control=checkpoints_half_res_aspp_control/best_model.pth:gn:outputs/half_res_aspp_control \
        --model rfs=checkpoints_half_res_rfs/best_model.pth:gn:outputs/half_res_rfs \
        --model ibn=checkpoints_half_res_ibn/best_model.pth:ibn:outputs/half_res_ibn

--model ad=checkpoint:normalizasyon[:kayıtlı_deney_klasörü]. Kayıtlı deney klasörü verilirse
ss050 sonucunun eğitim sırasında kaydedilen best_validation confusion'larıyla birebir aynı olduğu doğrulanır
(yalnızca checkpoint best_model.pth ise).

Çıktılar (--out altında): confusions/<model>__<varyant>.npz, summary.csv, paired_vs_ss050.csv,
paired_vs_reference_model.csv, per_class_iou.csv, site_class_iou.csv, run_meta.json.
Mevcut dosyaların üzerine yazmaz (--out klasöründe summary.csv varsa durur).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reefseg import config  # noqa: E402
from reefseg.data import image_paths, load_class_mapping, load_split, site_of_path  # noqa: E402
from reefseg.metrics import metrics_from_confusion, paired_bootstrap_difference, robust_metrics  # noqa: E402
from reefseg.model import build_model, file_sha256  # noqa: E402
from reefseg.tta import TTA_VARIANTS, evaluate_tta_variants  # noqa: E402

SAVED_METHOD = "half_res_sliding512_s256_gauss"


def parse_model(spec):
    name, rest = spec.split("=", 1)
    parts = rest.split(":")
    # Windows sürücü harfi (C:\...) yolu bölmesin
    if len(parts[0]) == 1 and len(parts) > 1:
        parts = [parts[0] + ":" + parts[1]] + parts[2:]
    path, norm = parts[0], parts[1]
    saved_dir = parts[2] if len(parts) > 2 else ""
    return name, Path(path) if Path(path).is_absolute() else ROOT / path, norm, saved_dir


def summarize(conf, sites):
    m = metrics_from_confusion(conf.sum(0))
    r = robust_metrics(conf)
    row = {"mIoU": m["mIoU"], "mean_dice": m["mean_dice"], "pixel_accuracy": m["pixel_accuracy"],
           "robust_mIoU": r["robust_mIoU"], "classes_in_metric": m["classes_in_metric"],
           "robust_classes_in_metric": r["robust_classes_in_metric"]}
    for site in ("site30", "site6", "site29"):
        row[f"mIoU_{site}"] = metrics_from_confusion(conf[sites == site].sum(0))["mIoU"]
    row["mIoU_unseen"] = metrics_from_confusion(conf[sites != "site30"].sum(0))["mIoU"]
    return row


def paired_row(a, b, sites, label):
    row = {"comparison": label}
    for scope, mask in (("all", np.ones(len(sites), bool)), ("site30", sites == "site30"), ("site6", sites == "site6")):
        if not mask.any():
            continue
        d =paired_bootstrap_difference(a[mask], b[mask])
        row.update({f"{scope}_diff": d["point_difference"], f"{scope}_low": d["low"], f"{scope}_high": d["high"],
                    f"{scope}_P_better": d["probability_b_better"]})
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--model", action="append", required=True)
    parser.add_argument("--reference-model", default=None, help="Modeller arası karşılaştırmada referans (varsayılan: ilk model)")
    parser.add_argument("--variants", default=",".join(TTA_VARIANTS))
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    out = Path(args.out) if Path(args.out).is_absolute() else ROOT / args.out
    if (out / "summary.csv").exists():
        raise FileExistsError(f"{out / 'summary.csv'} zaten var; üzerine yazılmaz.")
    (out / "confusions").mkdir(parents=True, exist_ok=True)
    variants = {k: TTA_VARIANTS[k] for k in args.variants.split(",")}
    models = [parse_model(s) for s in args.model]
    reference = args.reference_model or models[0][0]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mapping = load_class_mapping()
    val = load_split("validation")
    sites = np.array([site_of_path(p) for p in image_paths(val)])
    if args.limit:
        sites = sites[: args.limit]
    names = [mapping.name(c) for c in range(1, config.NUM_SEMANTIC_CLASSES + 1)]

    meta = {"variants": {k: {"scales": list(v[0]), "hflip": v[1]} for k, v in variants.items()},
            "fusion": "probability averaging (softmax), flip geri çevrilir, bilinear -> 1024x2048, eşit ağırlık",
            "sliding_window": {"window": 512, "stride": 256, "weighting": "gaussian"}, "amp_dtype": "float16",
            "test_used": False, "site_counts": pd.Series(sites).value_counts().to_dict(), "models": {}}
    confs = {}
    for name, path, norm, saved_dir in models:
        state = torch.load(path, map_location="cpu", weights_only=False)
        model = build_model(state["config"].get("architecture", "unet"), num_classes=config.NUM_CLASSES,
                            normalization=norm)
        model.load_state_dict(state["model_state_dict"])
        model.to(device)
        info = {"checkpoint": str(path.relative_to(ROOT)), "sha256": file_sha256(path), "epoch": int(state["epoch"]),
                "best_miou_in_checkpoint": float(state.get("best_miou", float("nan"))),
                "experiment": state["config"].get("experiment_name"), "normalization": norm,
                "config_normalization": state["config"].get("normalization", "gn")}
        if info["config_normalization"] != norm:
            raise ValueError(f"{name}: checkpoint normalizasyonu {info['config_normalization']} != {norm}")
        del state
        print(f"\n=== {name}: {info['checkpoint']} (epoch {info['epoch']}) ===", flush=True)
        t0 = time.time()
        result = evaluate_tta_variants(model, val, mapping, variants, device, limit=args.limit, progress_every=34)
        info["seconds"] = round(time.time() - t0, 1)
        if saved_dir and "ss050" in result and path.name == "best_model.pth" and not args.limit:
            saved = np.load(ROOT / saved_dir / "best_validation" / f"{SAVED_METHOD}_confusions.npz")
            info["ss050_matches_saved_best_validation"] = bool(np.array_equal(saved["per_image_confusion"],
                                                                              result["ss050"]))
            info["ss050_max_abs_pixel_diff_vs_saved"] = int(np.abs(saved["per_image_confusion"]
                                                                   - result["ss050"]).max())
        meta["models"][name] = info
        for variant, conf in result.items():
            confs[(name, variant)] = conf
            np.savez_compressed(out / "confusions" / f"{name}__{variant}.npz", per_image_confusion=conf,
                                image_indices=np.arange(len(conf)))
        del model
        torch.cuda.empty_cache()

    rows = []
    for (name, variant), conf in confs.items():
        rows.append({"model": name, "variant": variant, **summarize(conf, sites)})
    summary = pd.DataFrame(rows)

    paired = []
    for (name, variant), conf in confs.items():
        if variant != "ss050" and (name, "ss050") in confs:
            paired.append({"model": name, **paired_row(confs[(name, "ss050")], conf, sites, f"{variant} - ss050")})
    paired_models = []
    for variant in variants:
        for name, *_ in models:
            if name != reference:
                paired_models.append({"variant": variant, **paired_row(confs[(reference, variant)],
                                                                       confs[(name, variant)], sites,
                                                                       f"{name} - {reference}")})

    per_class = pd.DataFrame({"class_id": range(1, 40), "class_name": names})
    keep_info = robust_metrics(next(iter(confs.values())))
    per_class["val_images"] = keep_info["images_with_class"]
    per_class["in_robust_mIoU"] = per_class["val_images"] > 3
    site_rows = []
    for (name, variant), conf in confs.items():
        per_class[f"{name}__{variant}"] = metrics_from_confusion(conf.sum(0))["iou"]
        for site in ("site30", "site6", "site29"):
            iou = metrics_from_confusion(conf[sites == site].sum(0))["iou"]
            for c in range(39):
                site_rows.append({"model": name, "variant": variant, "site": site, "class_id": c + 1,
                                  "class_name": names[c], "IoU": iou[c]})

    meta["robust_excluded_classes"] = [{"class_id": c, "class_name": names[c - 1],
                                        "val_images": int(keep_info["images_with_class"][c - 1])}
                                       for c in keep_info["excluded_class_ids"]]
    meta["absent_in_validation"] = [names[c] for c in range(39) if keep_info["images_with_class"][c] == 0]
    summary.to_csv(out / "summary.csv", index=False)
    pd.DataFrame(paired).to_csv(out / "paired_vs_ss050.csv", index=False)
    pd.DataFrame(paired_models).to_csv(out / "paired_vs_reference_model.csv", index=False)
    per_class.to_csv(out / "per_class_iou.csv", index=False)
    pd.DataFrame(site_rows).to_csv(out / "site_class_iou.csv", index=False)
    with open(out / "run_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False, default=str)
    pd.set_option("display.width", 250)
    print(summary.round(4).to_string())
    print(pd.DataFrame(paired).round(4).to_string())
    print(json.dumps(meta["models"], indent=1))


if __name__ == "__main__":
    main()
