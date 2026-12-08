"""16. deney (eğitimsiz logit düzeltmesi) için CPU testleri.

Gerçek veri seti ve GPU gerekmez; yalnızca sentetik veri kullanılır.

Çalıştırma (proje kökünden):
    PowerShell: $env:CUDA_VISIBLE_DEVICES=''; .venv\\Scripts\\python.exe tests\\test_logit_adjustment.py
"""

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS_DIR.parent / "src"))
sys.path.insert(0, str(TESTS_DIR))

from reefseg import config  # noqa: E402
from reefseg.inference import InferenceMethod, predict_labels  # noqa: E402
from reefseg.logit_adjustment import (  # noqa: E402
    LogitAdjustedModel,
    class_table,
    count_train_pixels,
    cross_fit_tau,
    fold_miou,
    log_priors_from_counts,
    logit_offset,
    parameter_digest,
    two_fold_indices,
)
from test_half_resolution import synthetic_mapping  # noqa: E402

C = config.NUM_SEMANTIC_CLASSES


class FakeSplit:
    def __init__(self, samples, split="train"):
        self.samples, self.split = samples, split

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


class FixedLogits(nn.Module):
    """Girdiden bağımsız, sabit uzamsal logit haritası döndüren model (parametresi 1 adet)."""

    def __init__(self, logits):
        super().__init__()
        self.register_buffer("logits", logits)
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        b, _, h, w = x.shape
        return self.logits[:, :h, :w].unsqueeze(0).expand(b, -1, -1, -1) + 0 * self.dummy


def random_counts(seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(1, 10_000, size=C).astype(np.int64)


# --- prior ve offset -------------------------------------------------------

def test_log_priors_are_normalized_log_frequencies():
    counts = random_counts()
    log_p = log_priors_from_counts(counts)
    assert log_p.shape == (C,)
    assert np.isclose(np.exp(log_p).sum(), 1.0)
    assert np.allclose(log_p, np.log(counts / counts.sum()))


def test_log_priors_reject_zero_or_wrong_shape():
    counts = random_counts()
    counts[5] = 0
    for bad in (counts, random_counts()[:10]):
        try:
            log_priors_from_counts(bad)
        except ValueError:
            continue
        raise AssertionError("Geçersiz sayım kabul edildi")


def test_offset_leaves_void_channel_and_is_zero_for_tau_zero():
    log_p = log_priors_from_counts(random_counts())
    zero = logit_offset(log_p, 0.0)
    assert zero.shape == (config.NUM_CLASSES,) and torch.all(zero == 0)
    off = logit_offset(log_p, 0.5)
    assert off[0] == 0                                     # kanal 0 (void) hiç değişmez
    assert torch.allclose(off[1:], torch.tensor(-0.5 * log_p, dtype=torch.float32))
    assert off[1:].argmax() == int(np.argmin(log_p))       # en nadir sınıf en çok yükseltilir


# --- wrapper ---------------------------------------------------------------

def test_wrapper_tau_zero_is_identity_and_adds_no_parameters():
    torch.manual_seed(0)
    base = nn.Conv2d(3, config.NUM_CLASSES, 1)
    x = torch.randn(2, 3, 8, 8)
    log_p = log_priors_from_counts(random_counts())
    wrapped = LogitAdjustedModel(base, logit_offset(log_p, 0.0)).eval()
    assert torch.equal(wrapped(x), base(x))
    assert sum(1 for _ in wrapped.parameters()) == sum(1 for _ in base.parameters())
    assert "offset" in dict(wrapped.named_buffers())


def test_wrapper_shifts_semantic_channels_by_offset():
    torch.manual_seed(1)
    base = nn.Conv2d(3, config.NUM_CLASSES, 1)
    x = torch.randn(1, 3, 4, 4)
    log_p = log_priors_from_counts(random_counts())
    wrapped = LogitAdjustedModel(base, logit_offset(log_p, 0.75)).eval()
    diff = wrapped(x) - base(x)
    assert torch.allclose(diff[0, 0], torch.zeros(4, 4))
    expected = torch.tensor(-0.75 * log_p, dtype=torch.float32).view(C, 1, 1).expand(C, 4, 4)
    assert torch.allclose(diff[0, 1:], expected, atol=1e-6)


def test_wrapper_does_not_change_model_parameters():
    base = nn.Conv2d(3, config.NUM_CLASSES, 1)
    before = parameter_digest(base)
    wrapped = LogitAdjustedModel(base, logit_offset(log_priors_from_counts(random_counts()), 1.0)).eval()
    with torch.inference_mode():
        wrapped(torch.randn(1, 3, 4, 4))
    assert parameter_digest(base) == before
    assert parameter_digest(wrapped) == before      # buffer'lar özete girmez, yalnızca parametreler


def test_adjustment_flips_prediction_toward_rare_class_through_pipeline():
    """Uçtan uca: sliding window + upsample + argmax hattı offset'i gerçekten uygular."""
    h, w = 32, 64
    logits = torch.full((config.NUM_CLASSES, h, w), -10.0)
    logits[1] = 1.0   # sınıf 1 (yaygın) hafif önde
    logits[2] = 0.5   # sınıf 2 (nadir)
    counts = np.full(C, 1000, dtype=np.int64)
    counts[0], counts[1] = 1_000_000, 10                 # sınıf 1 çok yaygın, sınıf 2 nadir
    log_p = log_priors_from_counts(counts)
    method = InferenceMethod(name="t", mode="sliding", window=32, stride=16, weighting="gaussian", input_scale=0.5)
    image = torch.zeros(3, h, w)
    for tau, expected in ((0.0, 1), (0.25, 2)):
        model = LogitAdjustedModel(FixedLogits(logits), logit_offset(log_p, tau)).eval()
        labels, _ = predict_labels(model, image, method, amp_dtype=None, output_size=(2 * h, 2 * w))
        assert labels.shape == (2 * h, 2 * w)
        assert torch.all(labels == expected), (tau, labels.unique())


# --- train piksel sayımı -----------------------------------------------------

def test_count_train_pixels_uses_nearest_half_resolution_masks():
    mapping = synthetic_mapping()
    raw = np.zeros((4, 8), dtype=np.uint8)
    raw[:, :4] = 1            # fine 1 -> legacy 1
    raw[:, 4:6] = 40          # fine 40 -> legacy 1 ((40-1)%39+1)
    raw[:, 6:] = 0            # void
    sample = {"image": Image.new("RGB", (8, 4)), "label": Image.fromarray(raw, mode="L")}
    counts = count_train_pixels(FakeSplit([sample, sample]), mapping, image_scale=0.5, progress_every=0)
    assert counts.shape == (config.NUM_CLASSES,)
    # 0.5 ölçek: 2x4 maske; nearest sütunlar 0,2,4,6'yı örnekler -> [1,1,40,0]
    assert counts[1] == 2 * 2 * 3 and counts[0] == 2 * 2 * 1
    assert counts.sum() == 2 * 8


def test_count_train_pixels_refuses_test_split():
    sample = {"image": Image.new("RGB", (8, 4)), "label": Image.fromarray(np.ones((4, 8), np.uint8), mode="L")}
    try:
        count_train_pixels(FakeSplit([sample], split="test"), synthetic_mapping(), progress_every=0)
    except PermissionError:
        return
    raise AssertionError("Test split'i reddedilmedi")


# --- 2-fold ----------------------------------------------------------------

def test_two_fold_indices_are_disjoint_complete_and_deterministic():
    a, b = two_fold_indices(170, seed=42)
    assert len(a) == 85 and len(b) == 85
    assert set(a).isdisjoint(b) and set(a) | set(b) == set(range(170))
    a2, b2 = two_fold_indices(170, seed=42)
    assert np.array_equal(a, a2) and np.array_equal(b, b2)
    assert not np.array_equal(a, np.arange(85))      # karıştırılmış


def _diag_confusion(n_images, correct, wrong, cls=0, other=1):
    conf = np.zeros((n_images, C, C), dtype=np.int64)
    conf[:, cls, cls] = correct
    conf[:, cls, other] = wrong
    conf[:, other, other] = 100
    return conf


def test_fold_miou_uses_only_given_images():
    conf = _diag_confusion(4, 100, 0)
    conf[2, 0, 0], conf[2, 0, 1] = 0, 100              # görüntü 2 tamamen yanlış
    assert np.isclose(fold_miou(conf, [0, 1]), 1.0)
    assert fold_miou(conf, [2]) < 1.0


def test_cross_fit_selects_on_other_fold_only():
    """Fold A'da tau=1 iyi, fold B'de tau=0 iyi -> her fold diğerinin seçtiği tau ile değerlendirilir."""
    n = 4
    folds = (np.array([0, 1]), np.array([2, 3]))
    good, bad = _diag_confusion(n, 100, 0), _diag_confusion(n, 50, 50)
    per_tau = {0.0: good.copy(), 1.0: good.copy()}
    per_tau[0.0][[0, 1]] = bad[[0, 1]]      # fold A: tau=0 kötü
    per_tau[1.0][[2, 3]] = bad[[2, 3]]      # fold B: tau=1 kötü
    rows, pooled = cross_fit_tau(per_tau, folds)
    by_fold = {r["held_out_fold"]: r for r in rows}
    assert by_fold[0]["selected_tau"] == 0.0     # seçim fold B'de yapıldı -> tau=0
    assert by_fold[1]["selected_tau"] == 1.0     # seçim fold A'da yapıldı -> tau=1
    assert by_fold[0]["heldout_miou_selected"] < by_fold[0]["heldout_miou_tau0"] + 1e-12
    assert pooled.shape == (n, C, C)
    assert np.array_equal(pooled[[0, 1]], per_tau[0.0][[0, 1]])
    assert np.array_equal(pooled[[2, 3]], per_tau[1.0][[2, 3]])


def test_cross_fit_breaks_ties_with_smallest_tau():
    conf = _diag_confusion(4, 100, 0)
    rows, _ = cross_fit_tau({0.0: conf, 0.5: conf.copy()}, (np.array([0, 1]), np.array([2, 3])))
    assert all(r["selected_tau"] == 0.0 for r in rows)


# --- sınıf tablosu ---------------------------------------------------------

def test_class_table_precision_recall_and_absent_classes():
    conf = np.zeros((C, C), dtype=np.int64)
    conf[0, 0], conf[0, 1], conf[1, 0] = 60, 40, 20     # sınıf 1: TP 60, FN 40, FP 20
    conf[1, 1] = 80
    names = {i: f"c{i}" for i in range(1, C + 1)}
    table = class_table(conf, names)
    row = table.set_index("class_id").loc[1]
    assert np.isclose(row["recall"], 0.6) and np.isclose(row["precision"], 0.75)
    assert np.isclose(row["IoU"], 60 / 120) and np.isclose(row["Dice"], 120 / 180)
    absent = table.set_index("class_id").loc[5]
    assert absent["gt_pixels"] == 0 and np.isnan(absent["IoU"]) and not absent["in_metric"]


if __name__ == "__main__":
    tests = [obj for name, obj in sorted(globals().items()) if name.startswith("test_") and callable(obj)]
    for test in tests:
        test()
        print("PASS", test.__name__)
    print(f"{len(tests)} test geçti.")
