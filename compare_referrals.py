"""Compare the frozen referral policies using saved held-out predictions."""

import argparse
import json

import numpy as np

from evaluate import OUTPUT, labels_for


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, default=10, help="Target review budget as a percent")
    args = parser.parse_args()
    with (OUTPUT / "threshold_frozen.json").open(encoding="utf-8") as stream:
        frozen = json.load(stream)
    with (OUTPUT / "test_results.json").open(encoding="utf-8") as stream:
        baseline = json.load(stream)
    with np.load(OUTPUT / "test_predictions.npz") as data:
        patch_ids = data["patch_id"]
        scores = data["tumor_probability"]
        predicted_tumor = data["predicted_tumor"]

    threshold = frozen["threshold"]
    protocol = frozen["referral_protocol"]
    target_quota = args.budget / 100
    if target_quota not in [protocol["primary_target_quota"], *protocol["optional_quotas"]]:
        parser.error("budget must match a quota in the frozen protocol")
    n = len(patch_ids)
    if (
        threshold != baseline["threshold"]
        or frozen["test_hospital"] != baseline["hospital"]
        or n != baseline["patches"]
        or len(np.unique(patch_ids)) != n
        or not np.isfinite(scores).all()
        or not np.array_equal(predicted_tumor, scores >= threshold)
    ):
        raise ValueError("Saved predictions disagree with the frozen evaluation.")

    # Primary key is distance to the threshold. Patch ID breaks score ties.
    ranked = np.lexsort((patch_ids, np.abs(scores - threshold)))
    ranked_normal = ranked[~predicted_tumor[ranked]]
    target_count = args.budget * n // 100
    count = min(target_count, len(ranked_normal))
    selected = {
        "no_referral": ranked[:0],
        "general_uncertainty": ranked[:count],
        "uncertain_normal": ranked_normal[:count],
    }

    # Both sets of referral decisions are fixed before looking up labels.
    labels = labels_for(frozen["test_hospital"], patch_ids)
    tumor = labels == 1
    false_negatives = tumor & ~predicted_tumor
    false_positives = ~tumor & predicted_tumor
    baseline_fn = int(false_negatives.sum())
    baseline_fp = int(false_positives.sum())
    positives = int(tumor.sum())
    if (baseline_fn, baseline_fp) != (
        baseline["confusion_matrix"]["fn"], baseline["confusion_matrix"]["fp"]
    ):
        raise ValueError("Reconstructed baseline counts disagree with saved evaluation.")

    policies = {}
    for name, indices in selected.items():
        captured = int(false_negatives[indices].sum())
        residual = baseline_fn - captured
        policies[name] = {
            "reviewed_patches": len(indices),
            "review_rate": len(indices) / n,
            "coverage": 1 - len(indices) / n,
            "residual_false_negatives": residual,
            "missed_tumors_per_1000_tumor_positive_patches": 1000 * residual / positives,
            "baseline_false_negatives_referred": captured,
            "baseline_false_negative_capture_fraction": captured / baseline_fn,
            "residual_false_positives": baseline_fp - int(false_positives[indices].sum()),
        }
    delta = (
        policies["general_uncertainty"]["residual_false_negatives"]
        - policies["uncertain_normal"]["residual_false_negatives"]
    )
    result = {
        "test_hospital": frozen["test_hospital"],
        "test_patches": n,
        "tumor_positive_test_patches": positives,
        "frozen_threshold": threshold,
        "target_review_rate": target_quota,
        "target_review_count": target_count,
        "common_review_count": count,
        "predicted_normal_patches": len(ranked_normal),
        "ranking_tie_break": "ascending dataset patch index",
        "policies": policies,
        "fewer_residual_false_negatives": (
            "uncertain_normal" if delta > 0 else "general_uncertainty" if delta < 0 else "tie"
        ),
        "residual_false_negatives_general_minus_uncertain_normal": delta,
    }
    path = OUTPUT / f"referral_{args.budget}pct_results.json"
    with path.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
