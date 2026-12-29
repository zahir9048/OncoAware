"""Compare threshold and referral policies on official validation hospital 1."""

import hashlib
import json

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
from torch import nn
from torchvision import transforms
from torchvision.models import resnet18

from compare_validation_thresholds import select_sensitive_threshold
from evaluate import CHECKPOINT, OUTPUT, ROOT, choose_threshold, labels_for, metrics, score_hospital, write_json


HOSPITAL = 1
BUDGETS = (5, 10, 20)
SEEDS = tuple(range(42, 242))
STAIN_RUN = ROOT / "runs" / "resnet18-stain-hospital1"
RUN = STAIN_RUN / "hospital1_referral_comparison"
AGGREGATED_METRICS = (
    "remaining_fn", "remaining_fp", "referral_error_yield",
    "sensitivity", "specificity", "balanced_accuracy",
)


def read_json(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def score_original():
    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"])
    device = torch.device("cuda:0")
    model.to(device).eval()
    norm = checkpoint["normalization"]
    transform = transforms.Compose([
        transforms.ToTensor(), transforms.Normalize(norm["mean"], norm["std"]),
    ])
    return score_hospital(model, device, HOSPITAL, transform, "Original comparison, validation")


def outcome(mask_codes, reviewed, baseline):
    # Codes 0, 1, 2, 3 represent TN, FP, FN, TP, respectively.
    flagged = np.bincount(mask_codes[reviewed], minlength=4)
    tn, fp, fn, tp = [int(value) for value in baseline - flagged]
    selected = len(reviewed)
    sensitivity = tp / (tp + fn)
    specificity = tn / (tn + fp)
    return {
        "remaining_fn": fn, "remaining_fp": fp, "remaining_tn": tn, "remaining_tp": tp,
        "reviewed": selected, "coverage": 1 - selected / int(baseline.sum()),
        "referral_error_yield": float((flagged[1] + flagged[2]) / selected) if selected else None,
        "sensitivity": sensitivity, "specificity": specificity,
        "balanced_accuracy": (sensitivity + specificity) / 2,
    }


def summarize_random(trials):
    aggregate = {key: trials[0]["metrics"][key] for key in ("reviewed", "coverage")}
    spread = {}
    for key in AGGREGATED_METRICS:
        values = np.array([trial["metrics"][key] for trial in trials], dtype=float)
        aggregate[key] = float(values.mean())
        spread[key] = {
            "sample_sd": float(values.std(ddof=1)),
            "empirical_2_5_percentile": float(np.quantile(values, 0.025)),
            "empirical_97_5_percentile": float(np.quantile(values, 0.975)),
        }
    return {"summary": aggregate, "spread": spread, "trials": trials}


def print_row(name, row):
    yield_value = row["referral_error_yield"]
    referral_yield = "n/a" if yield_value is None else f"{yield_value:.2%}"
    print(f"    {name:<30} FN {row['remaining_fn']:>8,.1f} | FP {row['remaining_fp']:>8,.1f} | "
          f"yield {referral_yield:>6} | sens {row['sensitivity']:.2%} | "
          f"spec {row['specificity']:.2%} | BA {row['balanced_accuracy']:.2%}", flush=True)


def compare_threshold(ids, scores, labels, threshold, expected):
    predicted = scores >= threshold
    before = metrics(predicted, labels)
    if expected != before["confusion_matrix"]:
        raise ValueError("The previous Hospital 1 confusion matrix did not reproduce.")
    codes = (2 * labels + predicted).astype(np.int64)
    baseline = np.bincount(codes, minlength=4)
    rank = np.lexsort((ids, np.abs(scores - threshold)))
    ranked_normal = rank[~predicted[rank]]
    counts = {pct: min(pct * len(ids) // 100, len(ranked_normal)) for pct in BUDGETS}
    normal_by_id = np.flatnonzero(~predicted)
    trials = {pct: [] for pct in BUDGETS}
    for seed in SEEDS:
        shuffled = np.random.default_rng(seed).permutation(normal_by_id)
        for pct, count in counts.items():
            row = outcome(codes, shuffled[:count], baseline)
            trials[pct].append({"seed": seed, "metrics": row})

    no_referral = outcome(codes, rank[:0], baseline)
    print(f"  Cutoff {threshold:.9f} | {len(ranked_normal):,} predicted-normal candidates", flush=True)
    print_row("No referral", no_referral)
    results = {}
    for pct, count in counts.items():
        general = outcome(codes, rank[:count], baseline)
        normal = outcome(codes, ranked_normal[:count], baseline)
        random = summarize_random(trials[pct])
        print(f"  {pct}% target | {count:,} reviewed per referral policy", flush=True)
        print_row("General uncertainty", general)
        print_row("Uncertain-normal", normal)
        print_row(f"Random normal ({len(SEEDS)}-seed mean)", random["summary"])
        results[str(pct)] = {
            "target_review_rate": pct / 100, "reviewed_per_policy": count,
            "actual_review_rate": count / len(ids),
            "general_uncertainty": general, "uncertain_normal": normal,
            "random_predicted_normal": random,
        }
    return {"threshold": threshold, "no_referral": no_referral, "review_budgets": results}


def main():
    frozen = read_json(OUTPUT / "threshold_frozen.json")
    prior = read_json(STAIN_RUN / "hospital1_comparison.json")
    baseline_hash = file_hash(CHECKPOINT)
    stain_hash = file_hash(STAIN_RUN / "checkpoints" / "best.pt")
    if (
        frozen["validation_hospital"] != HOSPITAL or prior["hospital"] != HOSPITAL
        or baseline_hash != prior["baseline_checkpoint_sha256"]
        or baseline_hash != frozen["checkpoint_sha256"]
        or stain_hash != prior["stain_checkpoint_sha256"]
    ):
        raise ValueError("Hospital or checkpoint provenance differs from the original comparisons.")
    print("Hospital 1 only | score original checkpoint and reuse saved stain-augmented scores", flush=True)
    original_ids, original_scores = score_original()
    with np.load(STAIN_RUN / "hospital1_stain_predictions.npz") as arrays:
        stain_ids = arrays["patch_id"]
        stain_scores = arrays["tumor_probability"]
    if (not np.array_equal(original_ids, stain_ids) or len(original_ids) != prior["patches"]
        or not np.isfinite(stain_scores).all()):
        raise ValueError("The two models' validation prediction sets disagree.")
    labels = labels_for(HOSPITAL, original_ids)
    print(f"Aligned {len(labels):,} Hospital 1 patches. Random seeds {SEEDS[0]} to {SEEDS[-1]}.", flush=True)

    models = {}
    for key, pref, scores, checkpoint_hash in (
        ("original", "baseline", original_scores, baseline_hash),
        ("stain_augmented", "stain_augmented", stain_scores, stain_hash),
    ):
        auc = float(roc_auc_score(labels, scores))
        ap = float(average_precision_score(labels, scores))
        if not (
            np.isclose(auc, prior[f"{pref}_auroc"], atol=1e-10, rtol=0)
            and np.isclose(ap, prior[f"{pref}_average_precision"], atol=1e-10, rtol=0)
        ):
            raise ValueError(f"Score provenance verification failed for {key}.")
        methods = (
            ("balanced_accuracy", choose_threshold(scores, labels), "each_model_max_balanced_accuracy"),
            ("sensitivity_at_85pct_specificity", select_sensitive_threshold(scores, labels),
             "specificity_at_least_85pct"),
        )
        operating_points = {}
        print(f"{key} | AUROC {auc:.4f} | AP {ap:.4f}", flush=True)
        for name, threshold, prior_key in methods:
            print(f"  {name}", flush=True)
            expected = prior["operating_points"][prior_key][pref]["confusion_matrix"]
            operating_points[name] = compare_threshold(original_ids, scores, labels, threshold, expected)
        models[key] = {"checkpoint_sha256": checkpoint_hash, "auroc": auc, "average_precision": ap,
                       "operating_points": operating_points}

    results = {
        "hospital": HOSPITAL, "partition": "official out-of-distribution validation",
        "patches": len(labels), "positive_patches": int(labels.sum()),
        "review_budgets_pct": list(BUDGETS), "minimum_specificity_for_threshold_selection": 0.85,
        "threshold_fit_and_evaluation": "same validation hospital, same patches",
        "referral_rank": "ascending absolute distance to model threshold; ties by ascending dataset patch index",
        "common_quota": "floor(percent * all patches / 100), capped by predicted-normal pool size",
        "referral_error_yield_definition": "baseline false negatives and false positives sent for simulated review divided by patches reviewed",
        "post_referral_metric_denominator": "true positives and negatives among patches left in automatic decisions",
        "random_sampling": "uniform without replacement among predicted-normal patches, nested budgets per seed",
        "random_seeds": list(SEEDS), "models": models,
    }
    write_json(RUN / "results.json", results)
    print(f"Complete. Saved {RUN / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
