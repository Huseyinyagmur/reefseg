"""Train/validation maskelerinden görüntü x sınıf piksel sayıları (tam ve yarım çözünürlük).

Test split'i yüklenmez. Çıktı: rfs_counts.npz (scratchpad).
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "C:/ReefSeg/src")
from reefseg import config  # noqa: E402
from reefseg.data import convert_mask, load_class_mapping, load_split, resize_mask, scaled_size  # noqa: E402

OUT = Path(__file__).with_name("rfs_counts.npz")
K = config.NUM_CLASSES  # 40 (0 = void)


def counts_for(split_name, mapping):
    split = load_split(split_name).select_columns(["label"])
    n = len(split)
    full = np.zeros((n, K), dtype=np.int64)
    half = np.zeros((n, K), dtype=np.int64)
    t0 = time.time()
    for i in range(n):
        mask = split[i]["label"]
        full[i] = np.bincount(convert_mask(mask, mapping).ravel(), minlength=K)
        small = resize_mask(mask, scaled_size(mask.size, 0.5))
        half[i] = np.bincount(convert_mask(small, mapping).ravel(), minlength=K)
        if i % 200 == 0:
            print(split_name, i, n, f"{time.time() - t0:.0f}s", flush=True)
    return full, half


def main():
    mapping = load_class_mapping()
    tr_full, tr_half = counts_for("train", mapping)
    va_full, va_half = counts_for("validation", mapping)
    names = np.array([mapping.name(c) if c else "void" for c in range(K)])
    np.savez(OUT, train_full=tr_full, train_half=tr_half, val_full=va_full, val_half=va_half, names=names)
    print("saved", OUT)


if __name__ == "__main__":
    main()
