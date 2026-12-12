"""Bir eğitim deneyini konfigürasyondan başlatır veya devam ettirir (yalnızca train + validation).

Kullanım (proje kökünden):
    .venv\\Scripts\\python.exe -u scripts\\train.py --config configs\\half_res_scale_jitter.json
    .venv\\Scripts\\python.exe -u scripts\\train.py --config configs\\half_res_scale_jitter.json --resume

- Hedef klasörde checkpoint varsa ve --resume verilmemişse run_training hata verir (üzerine yazmaz).
- Sanal epoch sonunda latest_model.pth yazılır; kesilen eğitim --resume ile kaldığı epoch'tan sürer.
"""

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reefseg.data import load_class_mapping, load_split  # noqa: E402
from reefseg.training import TrainingConfig, run_training  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    cfg = TrainingConfig.from_json(args.config)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA bulunamadı; uzun eğitim CPU'da başlatılmaz.")
    print(f"Konfigürasyon: {args.config} | deney: {cfg.experiment_name} | resume={args.resume}", flush=True)
    mapping = load_class_mapping()
    train_hf, val_hf = load_split("train"), load_split("validation")
    summary = run_training(cfg, train_hf, val_hf, mapping, "cuda", resume=args.resume)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
