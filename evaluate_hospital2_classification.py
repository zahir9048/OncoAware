"""Evaluate the original and stain-augmented classifiers at frozen Hospital 1 cutoffs."""

import json

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
from torch import nn
from torchvision import transforms
from torchvision.models import resnet18

from compare_model_referrals_hospital1 import file_hash
from evaluate import CHECKPOINT, OUTPUT, ROOT, labels_for, metrics, score_hospital, write_json


HOSPITAL = 2
STAIN_RUN = ROOT / "runs" / "resnet18-stain-hospital1"
RUN = STAIN_RUN / "hospital2_classification"
EXPECTED_CUTOFFS = {
    "original": {"balanced_accuracy": 0.678218, "sensitivity_focused": 0.391444},
    "stain_augmented": {"balanced_accuracy": 0.742153, "sensitivity_focused": 0.263062},
}


def read_json(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def main():
    paths = {
        "manifest": RUN / "frozen_evaluation_manifest.json",
        "predictions": RUN / "hospital2_stain_predictions.npz",
        "results": RUN / "results.json",
    }
    if any(path.exists() for path in paths.values()):
        raise FileExistsError("A Hospital 2 classification run already exists.")
    source = read_json(STAIN_RUN / "hospital1_comparison.json")
    original = read_json(OUTPUT / "threshold_frozen.json")
    prior_test = read_json(OUTPUT / "test_results.json")
    if source["hospital"] != 1 or original["validation_hospital"] != 1 or prior_test["hospital"] != HOSPITAL:
        raise ValueError("Validation/test hospital provenance does not match.")

    stains_path = STAIN_RUN / "checkpoints" / "best.pt"
    hashes = {"original": file_hash(CHECKPOINT), "stain_augmented": file_hash(stains_path)}
    if (
        hashes["original"] != source["baseline_checkpoint_sha256"]
        or hashes["original"] != original["checkpoint_sha256"]
        or hashes["stain_augmented"] != source["stain_checkpoint_sha256"]
    ):
        raise ValueError("Checkpoint content differs from the Hospital 1 threshold study.")
    selected = source["operating_points"]
    cutoffs = {
        model: {
            "balanced_accuracy": selected["each_model_max_balanced_accuracy"][key]["threshold"],
            "sensitivity_focused": selected["specificity_at_least_85pct"][key]["threshold"],
        }
        for model, key in (("original", "baseline"), ("stain_augmented", "stain_augmented"))
    }
    if (
        cutoffs["original"]["balanced_accuracy"] != original["threshold"]
        or cutoffs["original"]["balanced_accuracy"] != prior_test["threshold"]
        or {model: {name: round(value, 6) for name, value in row.items()}
            for model, row in cutoffs.items()} != EXPECTED_CUTOFFS
    ):
        raise ValueError("The four saved Hospital 1 thresholds differ from the requested values.")

    manifest = {
        "threshold_selection_hospital": 1, "evaluation_hospital": HOSPITAL,
        "comparison": "frozen follow-up evaluation on the previously evaluated official held-out hospital",
        "checkpoint_sha256": hashes, "classification_thresholds_full_precision": cutoffs,
        "threshold_source": str((STAIN_RUN / "hospital1_comparison.json").relative_to(ROOT)),
        "prediction_rule": "tumor when tumor probability is greater than or equal to the cutoff",
        "original_scores": str((OUTPUT / "test_predictions.npz").relative_to(ROOT)),
        "stain_scores": paths["predictions"].name, "referral": "none",
    }
    write_json(paths["manifest"], manifest)
    for model, setting in cutoffs.items():
        print(f"Frozen {model} | BA cutoff {setting['balanced_accuracy']:.9f} | "
              f"sensitivity cutoff {setting['sensitivity_focused']:.9f}", flush=True)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    device = torch.device("cuda:0")
    checkpoint = torch.load(stains_path, map_location="cpu", weights_only=True)
    if not checkpoint["stain_augmentation"] or checkpoint["checkpoint_selection_split"] != "id_val":
        raise ValueError("Expected the stain baseline checkpoint selected on ID validation.")
    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    norm = checkpoint["normalization"]
    transform = transforms.Compose([
        transforms.ToTensor(), transforms.Normalize(norm["mean"], norm["std"]),
    ])
    print(f"Scoring stain-augmented epoch {checkpoint['epoch']} on {torch.cuda.get_device_name(device)}", flush=True)
    ids, scores = score_hospital(model, device, HOSPITAL, transform, "Frozen stain classifier")
    with np.load(OUTPUT / "test_predictions.npz") as stored:
        original_scores = stored["tumor_probability"]
        if not np.array_equal(stored["patch_id"], ids):
            raise ValueError("Cached original predictions do not align with the stain predictions.")
    if len(ids) != prior_test["patches"] or not np.isfinite(original_scores).all():
        raise ValueError("Original Hospital 2 score count or validity check failed.")
    with paths["predictions"].open("xb") as stream:
        np.savez_compressed(stream, patch_id=ids, tumor_probability=scores)
    print("Both score sets are fixed. Joining Hospital 2 labels for the final metrics.", flush=True)

    labels = labels_for(HOSPITAL, ids)
    results = {}
    for model, probabilities in (("original", original_scores), ("stain_augmented", scores)):
        operating_points = {}
        for objective, cutoff in cutoffs[model].items():
            record = {"threshold": cutoff, **metrics(probabilities >= cutoff, labels)}
            operating_points[objective] = record
            cm = record["confusion_matrix"]
            print(f"{model} | {objective} | cutoff {cutoff:.6f} | sensitivity {record['sensitivity']:.2%} | "
                  f"specificity {record['specificity']:.2%} | accuracy {record['accuracy']:.2%} | "
                  f"balanced accuracy {record['balanced_accuracy']:.2%} | TN {cm['tn']:,} FP {cm['fp']:,} "
                  f"FN {cm['fn']:,} TP {cm['tp']:,}", flush=True)
        auc = float(roc_auc_score(labels, probabilities))
        ap = float(average_precision_score(labels, probabilities))
        results[model] = {"auroc": auc, "average_precision": ap, "operating_points": operating_points}
        print(f"{model} | AUROC {auc:.5f} | average precision {ap:.5f}", flush=True)

    reference = results["original"]["operating_points"]["balanced_accuracy"]
    if any(reference[name] != prior_test[name] for name in
           ("threshold", "sensitivity", "specificity", "accuracy", "balanced_accuracy", "confusion_matrix")):
        raise ValueError("The previously reported original held-out result did not reproduce.")
    differences = {}
    for model, result in results.items():
        differences[model] = {
            point: {metric: 100 * (row[metric] - reference[metric]) for metric in ("sensitivity", "specificity")}
            for point, row in result["operating_points"].items()
        }
    write_json(paths["results"], {
        "hospital": HOSPITAL, "patches": len(ids), "tumor_positive_patches": int(labels.sum()),
        "manifest": paths["manifest"].name, "referral": "none",
        "models": results,
        "change_vs_original_balanced_accuracy_cutoff_percentage_points": differences,
    })
    print(f"Complete. Saved {paths['results']}", flush=True)


if __name__ == "__main__":
    main()
