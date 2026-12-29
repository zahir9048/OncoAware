"""Evaluate frozen referral policies from saved Hospital 2 predictions."""

import json
from pathlib import Path

import numpy as np

from compare_model_referrals_hospital1 import BUDGETS, SEEDS, compare_threshold
from evaluate import ROOT, labels_for, metrics, write_json


CLASSIFICATION = ROOT / "runs" / "resnet18-stain-hospital1" / "hospital2_classification"
RUN = CLASSIFICATION.parent / "hospital2_referral_comparison"
HOSPITAL = 2
REFERENCE_FN = 20_842
KEYS = ("general_uncertainty", "uncertain_normal", "random_predicted_normal")


def read_json(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def add_reduction(row):
    reduction = REFERENCE_FN - row["remaining_fn"]
    row["missed_tumor_patches_reduced_vs_original_no_referral"] = reduction
    row["miss_fraction_reduced_vs_original_no_referral"] = reduction / REFERENCE_FN


def main():
    manifest = read_json(CLASSIFICATION / "frozen_evaluation_manifest.json")
    previous = read_json(CLASSIFICATION / "results.json")
    if (manifest["threshold_selection_hospital"] != 1
        or manifest["evaluation_hospital"] != HOSPITAL
        or previous["hospital"] != HOSPITAL
        or previous["referral"] != "none"
        or (previous["models"]["original"]["operating_points"]["balanced_accuracy"]
            ["confusion_matrix"]["fn"] != REFERENCE_FN)):
        raise ValueError("Frozen inputs or the original no-referral reference differ.")
    paths = {
        "original": ROOT / manifest["original_scores"],
        "stain_augmented": CLASSIFICATION / manifest["stain_scores"],
    }
    predictions = {}
    for name, path in paths.items():
        with np.load(path) as arrays:
            ids, scores = arrays["patch_id"], arrays["tumor_probability"]
        if (len(ids) != previous["patches"] or scores.shape != ids.shape
            or len(np.unique(ids)) != len(ids) or not np.isfinite(scores).all()
            or np.any((scores < 0) | (scores > 1))):
            raise ValueError(f"Invalid prediction array for {name}.")
        predictions[name] = ids, scores
        print(f"Loaded {len(ids):,} saved Hospital 2 scores for {name}.", flush=True)
    ids = predictions["original"][0]
    if not np.array_equal(ids, predictions["stain_augmented"][0]):
        raise ValueError("Model patch IDs differ.")
    print(f"Hospital 2 follow-up | frozen cutoffs from Hospital 1 | {len(SEEDS)} random seeds", flush=True)

    labels = labels_for(HOSPITAL, ids)
    models = {}
    for model, (_, probabilities) in predictions.items():
        settings = {}
        for objective, threshold in manifest["classification_thresholds_full_precision"][model].items():
            before = previous["models"][model]["operating_points"][objective]
            if threshold != before["threshold"] or metrics(probabilities >= threshold, labels)["confusion_matrix"] != before["confusion_matrix"]:
                raise ValueError(f"Saved confusion matrix did not reproduce for {model} / {objective}.")
            print(f"{model} | {objective} | Hospital 1 cutoff {threshold:.9f}", flush=True)
            outcome = compare_threshold(ids, probabilities, labels, threshold, before["confusion_matrix"])
            add_reduction(outcome["no_referral"])
            for pct, rows in outcome["review_budgets"].items():
                add_reduction(rows["general_uncertainty"])
                add_reduction(rows["uncertain_normal"])
                random = rows["random_predicted_normal"]
                add_reduction(random["summary"])
                for trial in random["trials"]:
                    add_reduction(trial["metrics"])
                print(f"    {pct}% fewer misses vs 20,842 | general {REFERENCE_FN - rows['general_uncertainty']['remaining_fn']:,} | "
                      f"uncertain-normal {REFERENCE_FN - rows['uncertain_normal']['remaining_fn']:,} | "
                      f"random mean {REFERENCE_FN - random['summary']['remaining_fn']:,.1f}", flush=True)
            settings[objective] = outcome
        models[model] = settings
    result = {
        "hospital": HOSPITAL, "patches": len(ids), "positive_patches": int(labels.sum()),
        "status": "frozen follow-up on the previously examined official held-out hospital",
        "threshold_selection_hospital": manifest["threshold_selection_hospital"],
        "threshold_source": str((CLASSIFICATION / "frozen_evaluation_manifest.json").relative_to(ROOT)),
        "original_no_referral_reference_missed_tumor_patches": REFERENCE_FN,
        "review_budgets_pct": list(BUDGETS), "random_seeds": list(SEEDS),
        "random": "uniform without replacement within predicted normals; nested budgets within seed",
        "review_quota": "floor of target percent of all patches, capped by eligible predicted-normal pool",
        "ranking": "ascending absolute distance to the frozen model-specific cutoff, then ascending patch index",
        "retained_metrics": "sensitivity and specificity condition on true-class patches among automatic decisions; balanced accuracy is their mean",
        "referral_error_yield": "fraction of referred patches that were baseline false negatives or false positives",
        "models": models,
    }
    write_json(RUN / "results.json", result)
    print("Complete. Saved " + str(RUN / "results.json"), flush=True)


if __name__ == "__main__":
    main()
