"""Bir deneyi kontrolle önceden kaydedilmiş başarı kriterlerine göre karşılaştırır (yalnızca validation).

Girdiler: eval_tta.py çıktı klasörleri (confusions/<model>__<varyant>.npz) ve training_history.csv dosyaları.

Kriterler (20. deney planı):
1. Birincil: epoch 90 checkpoint'leri, sabit protokol ms_flip: Δ mIoU >= +0.005 ve paired bootstrap %95 CI > 0.
2. Site30'da belirgin kötüleşme yok: site30 Δ'nın CI üst sınırı >= 0 (anlamlı düşüş yok).
3. Tek ölçek (ss050) son-10 epoch ortalaması, aynı epoch penceresinde kontrolle karşılaştırılır (bilgi amaçlı).
4. Best checkpoint karşılaştırması da raporlanır ama başarı kararı ona dayanmaz.

Kullanım:
    .venv\\Scripts\\python.exe scripts\\compare_experiment.py --name half_res_scale_jitter \
        --exp-eval outputs/half_res_scale_jitter/tta_eval --exp-history outputs/half_res_scale_jitter/training_history.csv \
        --out outputs/half_res_scale_jitter/comparison_vs_control.json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reefseg.data import image_paths, load_split, site_of_path  # noqa: E402
from reefseg.metrics import metrics_from_confusion, paired_bootstrap_difference, robust_metrics  # noqa: E402

CONTROL_EVAL_BEST = ROOT / "outputs" / "tta_validation"
CONTROL_EVAL_EP90 = ROOT / "outputs" / "tta_validation_control_ep90"
CONTROL_HISTORY = ROOT / "outputs" / "half_res_aspp_control" / "training_history.csv"


def load(folder, model, variant):
    return np.load(Path(folder) / "confusions" / f"{model}__{variant}.npz")["per_image_confusion"]


def compare(a, b, sites):
    out = {}
    for scope, mask in (("all", np.ones(len(sites), bool)), ("site30", sites == "site30"), ("site6", sites == "site6"),
                        ("unseen", sites != "site30")):
        d = paired_bootstrap_difference(a[mask], b[mask])
        out[scope] = {"control": metrics_from_confusion(a[mask].sum(0))["mIoU"],
                      "experiment": metrics_from_confusion(b[mask].sum(0))["mIoU"],
                      "diff": d["point_difference"], "low": d["low"], "high": d["high"],
                      "P_better": d["probability_b_better"]}
    out["robust"] = {"control": robust_metrics(a)["robust_mIoU"], "experiment": robust_metrics(b)["robust_mIoU"]}
    out["dice"] = {"control": metrics_from_confusion(a.sum(0))["mean_dice"],
                   "experiment": metrics_from_confusion(b.sum(0))["mean_dice"]}
    out["pixel_accuracy"] = {"control": metrics_from_confusion(a.sum(0))["pixel_accuracy"],
                             "experiment": metrics_from_confusion(b.sum(0))["pixel_accuracy"]}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--exp-eval", required=True, help="eval_tta.py klasörü; modeller '<name>_best' ve '<name>_ep90'")
    p.add_argument("--exp-history", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    sites = np.array([site_of_path(x) for x in image_paths(load_split("validation"))])
    result = {"experiment": args.name, "test_used": False}
    for tag, ctrl_folder, ctrl_model in (("ep90", CONTROL_EVAL_EP90, "control_ep90"),
                                         ("best", CONTROL_EVAL_BEST, "control")):
        for variant in ("ss050", "ms_flip"):
            a = load(ctrl_folder, ctrl_model, variant)
            b = load(args.exp_eval, f"{args.name}_{tag}", variant)
            result[f"{tag}__{variant}"] = compare(a, b, sites)

    hc, he = pd.read_csv(CONTROL_HISTORY).set_index("epoch"), pd.read_csv(args.exp_history).set_index("epoch")
    common = sorted(set(hc.index) & set(he.index))
    window = common[-10:]
    result["history"] = {
        "common_epochs": [int(common[0]), int(common[-1])], "last10_window": [int(window[0]), int(window[-1])],
        "control_last10_mIoU": float(hc.loc[window, "mIoU"].mean()),
        "experiment_last10_mIoU": float(he.loc[window, "mIoU"].mean()),
        "control_last10_std": float(hc.loc[window, "mIoU"].std()),
        "experiment_last10_std": float(he.loc[window, "mIoU"].std()),
        "control_best": [float(hc["mIoU"].max()), int(hc["mIoU"].idxmax())],
        "experiment_best": [float(he["mIoU"].max()), int(he["mIoU"].idxmax())],
        "paired_epoch_diff_mean": float((he.loc[window, "mIoU"] - hc.loc[window, "mIoU"]).mean()),
    }
    primary = result["ep90__ms_flip"]
    result["criteria"] = {
        "1_primary_ep90_msflip_diff_ge_0.005_and_CI_gt_0": bool(primary["all"]["diff"] >= 0.005 and primary["all"]["low"] > 0),
        "2_no_significant_site30_drop": bool(primary["site30"]["high"] >= 0),
        "3_single_scale_last10_diff": result["history"]["experiment_last10_mIoU"] - result["history"]["control_last10_mIoU"],
    }
    result["criteria"]["SUCCESS"] = bool(result["criteria"]["1_primary_ep90_msflip_diff_ge_0.005_and_CI_gt_0"]
                                         and result["criteria"]["2_no_significant_site30_drop"])
    out = ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)
    if out.exists():
        raise FileExistsError(f"{out} zaten var.")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps(result, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
