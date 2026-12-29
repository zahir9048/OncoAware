"""Compare the baseline and stain-augmented checkpoints on official hospital 1."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
import torch
from torch import nn
from torchvision import transforms
from torchvision.models import resnet18

from evaluate import CHECKPOINT, OUTPUT, choose_threshold, labels_for, metrics, score_hospital, write_json


HOSPITAL = 1


def read_json(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def threshold_at_fp_limit(scores, labels, fp_limit):
    fpr, sensitivity, thresholds = roc_curve(labels, scores, drop_intermediate=False)
    negatives = int((labels == 0).sum())
    false_positives = np.rint(fpr * negatives).astype(np.int64)
    candidates = np.flatnonzero(false_positives <= fp_limit)
    # ROC order prefers higher specificity and higher cutoffs when sensitivity ties.
    threshold = thresholds[candidates[np.argmax(sensitivity[candidates])]]
    return float(threshold if np.isfinite(threshold) else np.nextafter(scores.max(), np.inf))


def report_line(row):
    return (f"threshold {row['threshold']:.6f} | balanced accuracy {row['balanced_accuracy']:.2%} | "
            f"sensitivity {row['sensitivity']:.2%} | specificity {row['specificity']:.2%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    run = parser.parse_args().run_dir.resolve()
    out = run / "hospital1_comparison.json"
    if out.exists():
        raise FileExistsError(out)
    previous = read_json(OUTPUT / "hospital1_threshold_entropy" / "results.json")
    frozen = read_json(OUTPUT / "threshold_frozen.json")
    with CHECKPOINT.open("rb") as stream:
        baseline_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    if (
        previous["hospital"] != HOSPITAL or frozen["validation_hospital"] != HOSPITAL
        or previous["checkpoint_sha256"] != baseline_hash or frozen["checkpoint_sha256"] != baseline_hash
    ):
        raise ValueError("Baseline provenance does not match the previous hospital 1 analysis.")

    aug_path = run / "checkpoints" / "best.pt"
    with aug_path.open("rb") as stream:
        aug_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    checkpoint = torch.load(aug_path, map_location="cpu", weights_only=True)
    augmented = checkpoint["stain_augmentation"]
    if not augmented or checkpoint["split_scheme"] != "official" or checkpoint["checkpoint_selection_split"] != "id_val":
        raise ValueError("Expected an augmented checkpoint selected on the official ID validation split.")

    device = torch.device("cuda:0")
    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    normal = checkpoint["normalization"]
    transform = transforms.Compose([
        transforms.ToTensor(), transforms.Normalize(normal["mean"], normal["std"]),
    ])
    print(f"Hospital 1 evaluation | best augmented checkpoint from epoch {checkpoint['epoch']}", flush=True)
    ids, scores = score_hospital(model, device, HOSPITAL, transform, "Stain augmentation evaluation only")
    labels = labels_for(HOSPITAL, ids)
    if len(ids) != previous["validation_patches"]:
        raise ValueError("Hospital 1 patch count differs from baseline.")

    original_thresholds = previous["thresholds"]
    frozen_row = original_thresholds["original_frozen"]
    sensitive_row = original_thresholds["sensitivity_focused"]
    negatives = int((labels == 0).sum())
    standard_limit = frozen_row["classifier"]["confusion_matrix"]["fp"]
    sensitivity_limit = (15 * negatives) // 100
    methods = (
        ("default_0_5", original_thresholds["default_0_5"], 0.5),
        ("original_frozen_cutoff", frozen_row, frozen["threshold"]),
        ("each_model_max_balanced_accuracy", frozen_row, choose_threshold(scores, labels)),
        ("specificity_at_least_baseline_frozen", frozen_row, threshold_at_fp_limit(scores, labels, standard_limit)),
        ("specificity_at_least_85pct", sensitive_row, threshold_at_fp_limit(scores, labels, sensitivity_limit)),
    )
    comparison = {}
    for name, baseline, cutoff in methods:
        a = {"threshold": baseline["threshold"], **baseline["classifier"]}
        b = {"threshold": cutoff, **metrics(scores >= cutoff, labels)}
        comparison[name] = {"baseline": a, "stain_augmented": b}
        print(f"{name}\n  baseline: {report_line(a)}\n  stain:    {report_line(b)}", flush=True)
    if comparison["specificity_at_least_baseline_frozen"]["stain_augmented"]["confusion_matrix"]["fp"] > standard_limit:
        raise ValueError("Matched-specificity comparison exceeded the baseline false-positive count.")
    auc = float(roc_auc_score(labels, scores))
    ap = float(average_precision_score(labels, scores))
    result = {
        "hospital": HOSPITAL, "partition": "official out-of-distribution validation",
        "patches": len(ids), "positives": int(labels.sum()), "negatives": negatives,
        "baseline_checkpoint_sha256": baseline_hash, "stain_checkpoint_sha256": aug_hash,
        "stain_checkpoint_epoch": checkpoint["epoch"], "stain_augmentation": augmented,
        "stain_checkpoint_id_val_balanced_accuracy": checkpoint["id_val_balanced_accuracy"],
        "baseline_auroc": previous["validation_auroc"], "stain_augmented_auroc": auc,
        "baseline_average_precision": previous["validation_average_precision"],
        "stain_augmented_average_precision": ap,
        "operating_points": comparison,
    }
    write_json(out, result)
    with (run / "hospital1_stain_predictions.npz").open("xb") as stream:
        np.savez_compressed(stream, patch_id=ids, tumor_probability=scores)
    print(f"AUROC baseline {result['baseline_auroc']:.4f} | stain {auc:.4f}", flush=True)
    print(f"Average precision baseline {result['baseline_average_precision']:.4f} | stain {ap:.4f}", flush=True)
    print(f"Complete. Saved {out}", flush=True)


if __name__ == "__main__":
    main()
