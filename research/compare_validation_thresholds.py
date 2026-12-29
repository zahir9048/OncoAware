"""Compare classification thresholds and predicted-normal referral on hospital 1."""

import hashlib
import json

import numpy as np
from scipy.special import xlogy
from scipy.stats import hypergeom
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
import torch
from torch import nn
from torchvision import transforms
from torchvision.models import resnet18

from compare_hybrids import brief
from evaluate import CHECKPOINT, OUTPUT, labels_for, metrics, score_hospital, write_json


HOSPITAL = 1
MIN_SPECIFICITY_PERCENT = 85
REVIEW_PERCENT = 10
RANDOM_SEED = 42
RUN_DIR = OUTPUT / "hospital1_threshold_entropy"


def select_sensitive_threshold(scores, labels):
    fpr, sensitivity, thresholds = roc_curve(labels, scores, drop_intermediate=False)
    negatives = int((labels == 0).sum())
    fp = np.rint(fpr * negatives).astype(np.int64)
    feasible = np.flatnonzero(100 * (negatives - fp) >= MIN_SPECIFICITY_PERCENT * negatives)
    # ROC points are ordered by descending threshold. Ties favor higher specificity,
    # then the higher threshold, by taking the first maximum among feasible points.
    index = feasible[np.argmax(sensitivity[feasible])]
    selected = thresholds[index]
    if not np.isfinite(selected):
        selected = np.nextafter(scores.max(), np.inf)
    return float(selected)


def compare_referrals(ids, scores, labels, threshold, budget):
    predicted_tumor = scores >= threshold
    normal = np.flatnonzero(~predicted_tumor)
    count = min(budget, len(normal))
    normal_scores = scores[normal]
    distance = np.abs(normal_scores - threshold)
    entropy = -(xlogy(normal_scores, normal_scores) + xlogy(1 - normal_scores, 1 - normal_scores))
    ranked_distance = normal[np.lexsort((ids[normal], distance))][:count]
    ranked_entropy = normal[np.lexsort((ids[normal], -entropy))][:count]
    random = np.random.default_rng(RANDOM_SEED).choice(normal, size=count, replace=False)
    rows = {
        name: brief(name, selected, predicted_tumor, labels)
        for name, selected in (("distance", ranked_distance), ("entropy", ranked_entropy), ("random", random))
    }
    baseline_misses = int((labels[normal] == 1).sum())
    miss_distribution = hypergeom(len(normal), baseline_misses, count)
    expected_captured = float(miss_distribution.mean())
    lower, upper = miss_distribution.ppf([0.025, 0.975])
    return {
        "pool_size": len(normal), "reviewed_per_policy": count,
        "actual_review_rate": count / len(ids), "automatic_coverage": 1 - count / len(ids),
        "distance_entropy_common_referrals": int(np.intersect1d(ranked_distance, ranked_entropy).size),
        "policies": rows,
        "random_baseline": {
            "seed": RANDOM_SEED, "expected_misses_referred": expected_captured,
            "expected_misses_remaining": baseline_misses - expected_captured,
            "central_95pct_randomization_interval_for_remaining_misses": [
                baseline_misses - int(upper), baseline_misses - int(lower),
            ],
        },
    }


def main():
    with (OUTPUT / "threshold_frozen.json").open(encoding="utf-8") as stream:
        manifest = json.load(stream)
    if manifest["validation_hospital"] != HOSPITAL or manifest["split_scheme"] != "official":
        raise ValueError("Expected the official hospital 1 validation split.")
    with CHECKPOINT.open("rb") as stream:
        checkpoint_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    if checkpoint_hash != manifest["checkpoint_sha256"]:
        raise ValueError("Checkpoint does not match the frozen threshold manifest.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable.")

    device = torch.device("cuda:0")
    print(f"Validation hospital {HOSPITAL} | {torch.cuda.get_device_name(device)}", flush=True)
    print(f"Sensitivity-focused rule: maximum sensitivity at specificity >= {MIN_SPECIFICITY_PERCENT}%.", flush=True)
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    normalization = checkpoint["normalization"]
    transform = transforms.Compose([
        transforms.ToTensor(), transforms.Normalize(normalization["mean"], normalization["std"]),
    ])
    ids, scores = score_hospital(model, device, HOSPITAL, transform, "Threshold and entropy validation only")
    labels = labels_for(HOSPITAL, ids)
    frozen = manifest["threshold"]
    if metrics(scores >= frozen, labels) != manifest["ood_validation"]:
        raise ValueError("The original hospital 1 baseline did not reproduce.")
    print("Original hospital 1 baseline reproduced.", flush=True)

    thresholds = {
        "default_0_5": 0.5,
        "original_frozen": frozen,
        "sensitivity_focused": select_sensitive_threshold(scores, labels),
    }
    target = REVIEW_PERCENT * len(ids) // 100
    print(f"{len(ids):,} validation patches | {target:,} target review slots per comparison", flush=True)
    outcomes = {}
    for name, threshold in thresholds.items():
        classifier = metrics(scores >= threshold, labels)
        print(f"{name} ({threshold:.8f}) | accuracy {classifier['accuracy']:.2%} | "
              f"balanced accuracy {classifier['balanced_accuracy']:.2%} | "
              f"sensitivity {classifier['sensitivity']:.2%} | specificity {classifier['specificity']:.2%}", flush=True)
        referrals = compare_referrals(ids, scores, labels, threshold, target)
        for policy, record in referrals["policies"].items():
            print(f"  {policy}: {record['baseline_missed_tumor_patches_referred']:,} misses referred, "
                  f"{record['missed_tumor_patches_remaining']:,} misses left, "
                  f"{record['false_positive_patches_remaining']:,} false positives left", flush=True)
        print(f"  Random expected misses left: {referrals['random_baseline']['expected_misses_remaining']:,.1f} | "
              f"distance/entropy overlap: {referrals['distance_entropy_common_referrals']:,}/"
              f"{referrals['reviewed_per_policy']:,}", flush=True)
        outcomes[name] = {"threshold": threshold, "classifier": classifier, "referral": referrals}

    result = {
        "hospital": HOSPITAL, "partition": "official out-of-distribution validation",
        "checkpoint_sha256": checkpoint_hash, "validation_patches": len(ids),
        "minimum_specificity": MIN_SPECIFICITY_PERCENT / 100,
        "sensitivity_threshold_rule": "maximize sensitivity; tie by higher specificity then higher threshold",
        "target_review_fraction": REVIEW_PERCENT / 100, "target_review_slots": target,
        "ranking_tie_break": "ascending dataset patch index",
        "validation_auroc": float(roc_auc_score(labels, scores)),
        "validation_average_precision": float(average_precision_score(labels, scores)),
        "thresholds": outcomes,
    }
    write_json(RUN_DIR / "results.json", result)
    print(f"Validation AUROC {result['validation_auroc']:.4f} | average precision {result['validation_average_precision']:.4f}", flush=True)
    print(f"Complete. Saved {RUN_DIR / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
