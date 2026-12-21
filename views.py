"""Matched center and border ablations for RGB clips and frozen frame embeddings."""
import numpy as np
from context import predict, threshold_for_recall, auc


def views(crops, fill_rgb, bounds=(24, 200)):
    """Use an RGB fill estimated on the fit partition only."""
    if crops.ndim != 4 or crops.shape[-1] != 3 or crops.dtype != np.uint8:
        raise ValueError("Expected uint8 [frames, height, width, 3] crops")
    lo, hi = bounds
    if not 0 <= lo < hi <= min(crops.shape[1:3]):
        raise ValueError("Mask exceeds image dimensions")
    fill = np.asarray(fill_rgb, dtype=np.uint8)
    if fill.shape != (3,):
        raise ValueError("Expected three RGB values")
    central = np.empty_like(crops)
    central[:] = fill
    central[:, lo:hi, lo:hi] = crops[:, lo:hi, lo:hi]
    border = crops.copy()
    border[:, lo:hi, lo:hi] = fill
    return {"full": crops.copy(), "central": central, "border": border}


def compare(model, embeddings, labels, split, groups, target=0.95, batch_size=128):
    """Measure a fixed model and a fixed full-view threshold across matched inputs."""
    y, split, groups = map(np.asarray, (labels, split, groups))
    if not 0 < target <= 1 or batch_size <= 0:
        raise ValueError("Invalid threshold or batch size")
    if y.ndim != 1 or y.shape != groups.shape or split.shape != y.shape:
        raise ValueError("Expected one label, split and group per clip")
    cal, test = split == "calibration", split == "evaluation"
    if not (cal | test).all() or any(set(y[s]) != {0, 1} for s in (cal, test)):
        raise ValueError("Both classes are required for calibration and evaluation")
    if set(groups[cal]) & set(groups[test]):
        raise ValueError("Source groups overlap")
    result = {}
    for name in ("full", "central", "border"):
        x = embeddings[name]
        if x.ndim != 3 or len(x) != len(y) or x.shape != embeddings["full"].shape:
            raise ValueError("Expected aligned [clips, frames, features] tensors")
        p = predict(model, x, batch_size)["mean"]
        if not np.isfinite(p).all():
            raise ValueError("Invalid probabilities")
        if name == "full":
            cutoff = threshold_for_recall(y[cal], p[cal], target)
            reference = p[test] >= cutoff
        pred = p[test] >= cutoff
        result[name] = dict(auc=auc(y[test], p[test]), threshold=cutoff,
                            recall=float(pred[y[test] == 1].mean()),
                            false_positive_rate=float(pred[y[test] == 0].mean()),
                            flips=int(np.sum(pred != reference)))
    return result
