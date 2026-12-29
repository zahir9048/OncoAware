"""Convert preserved experiment outputs to static, browser-readable research data."""
import argparse
import csv
import json
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile

from .download_model import ROOT

BASE = Path("runs/resnet18-20261209-004502")
STAIN = Path("runs/resnet18-stain-hospital1")
DROPOUT = Path("runs/resnet18-mc-dropout")
METADATA = Path("dataset/camelyon17_v1.0/metadata.csv")
H2 = STAIN / "hospital2_classification"
HOSPITAL_PATCHES = {1: 34904, 2: 85054}
MODELS = {"original": "original", "baseline": "original", "stain_augmented": "stain"}
OBJECTIVES = {"sensitivity_at_85pct_specificity": "sensitivity_focused",
              "balanced_accuracy": "balanced_accuracy", "sensitivity_focused": "sensitivity_focused"}
POLICIES = {"general_uncertainty": "general", "uncertain_normal": "uncertain_normal",
            "random_predicted_normal": "random_normal"}
DROPOUT_MODES = {"fine_tuned_dropout_disabled": "dropout_off", "fine_tuned_mc_dropout": "dropout"}


def read(root, path):
    file = root / path
    if not file.is_file():
        return None
    print(f"Reading {path}")
    return json.loads(file.read_text(encoding="utf-8-sig"))


def new_row(hospital, model, objective, budget, policy, source):
    return dict(hospital=hospital, model=model, objective=OBJECTIVES[objective], budget=int(budget),
                policy=policy, source=source.as_posix())


def classification(raw, row):
    return {**row, **raw["confusion_matrix"], "reviewed": 0, "sensitivity": raw["sensitivity"],
            "specificity": raw["specificity"], "balancedAccuracy": raw["balanced_accuracy"]}


def referral(raw, row):
    return {
        **row, "reviewed": raw["reviewed"], "fn": raw["remaining_fn"], "fp": raw["remaining_fp"],
        "tn": raw["remaining_tn"], "tp": raw["remaining_tp"], "sensitivity": raw["sensitivity"],
        "specificity": raw["specificity"], "balancedAccuracy": raw["balanced_accuracy"],
        **({"yield": raw["referral_error_yield"]} if raw["referral_error_yield"] is not None else {}),
    }


def add_ranking(result, record, hospital, model, source):
    result["discrimination"].append(dict(hospital=hospital, model=model, auroc=record["auroc"],
                                         ap=record["average_precision"], source=source.as_posix()))


def import_comparisons(root, result):
    path = STAIN / "hospital1_comparison.json"
    comparison = read(root, path)
    if comparison:
        for raw_model, prefix in (("baseline", "baseline"), ("stain_augmented", "stain_augmented")):
            model = MODELS[raw_model]
            add_ranking(result, {key: comparison[f"{prefix}_{key}"] for key in ("auroc", "average_precision")}, 1, model, path)
            for method, objective in (("each_model_max_balanced_accuracy", "balanced_accuracy"),
                                      ("specificity_at_least_85pct", "sensitivity_focused")):
                point = comparison["operating_points"][method][raw_model]
                result["rows"].append(classification(point, new_row(1, model, objective, 0, "none", path)))

    path = H2 / "results.json"
    comparison = read(root, path)
    if comparison:
        for raw_model, record in comparison["models"].items():
            model = MODELS[raw_model]
            add_ranking(result, record, 2, model, path)
            for objective, point in record["operating_points"].items():
                result["rows"].append(classification(point, new_row(2, model, objective, 0, "none", path)))

    for hospital in (1, 2):
        path = STAIN / f"hospital{hospital}_referral_comparison/results.json"
        comparison = read(root, path)
        if not comparison:
            continue
        for raw_model, record in comparison["models"].items():
            model = MODELS[raw_model]
            if hospital == 1:
                add_ranking(result, record, hospital, model, path)
                record = record["operating_points"]
            for objective, point in record.items():
                result["rows"].append(referral(point["no_referral"], new_row(hospital, model, objective, 0, "none", path)))
                for budget, by_policy in point["review_budgets"].items():
                    for source_key, policy in POLICIES.items():
                        raw = by_policy[source_key]
                        if policy == "random_normal":
                            raw = raw["summary"]
                        result["rows"].append(referral(raw, new_row(hospital, model, objective, budget, policy, path)))


def import_dropout(root, result, folder):
    path = folder / "hospital1_mc_dropout_comparison.json"
    document = read(root, path)
    if document:
        for raw_model, model in DROPOUT_MODES.items():
            record = document["modes"][raw_model]
            add_ranking(result, record, 1, model, path)
            result["thresholds"][model] = {}
            for objective, point in record["thresholds"].items():
                result["thresholds"][model][OBJECTIVES[objective]] = point["threshold"]
                result["rows"].append(classification(point["classification"], new_row(1, model, objective, 0, "none", path)))
                for budget, by_policy in point["referrals"]["distance_to_threshold"].items():
                    for raw_policy, raw in by_policy.items():
                        result["rows"].append(referral(raw, new_row(1, model, objective, budget, POLICIES[raw_policy], path)))


def import_hybrids(root, result):
    for hospital, filename in ((1, "hybrid_validation_10pct_results.json"),
                               (2, "hybrid_70_30_heldout_10pct_exploratory.json")):
        path = BASE / "evaluation" / filename
        document = read(root, path)
        if document is None:
            continue
        raw = next(row for row in document["results"] if row["policy"] == "70/30") if hospital == 1 else document["policies"]["hybrid_70_30"]
        row = new_row(hospital, "original", "balanced_accuracy", 10, "hybrid", path)
        result["rows"].append({**row, "reviewed": raw["reviewed_total"], "fn": raw["missed_tumor_patches_remaining"],
                               "fp": raw["false_positive_patches_remaining"]})


TRAIN_LOSS = re.compile(r"Epoch (\d+)/\d+ \| batch ([\d,]+)/([\d,]+) \([\d.]+%\) \| mean loss ([\d.]+)")
TRAIN_VALIDATION = re.compile(r"Epoch (\d+)/\d+ \| ID val balanced accuracy ([\d.]+)")


def import_training(root, result, folder):
    for model, directory in (("original", BASE), ("stain", STAIN), ("dropout", folder)):
        source = directory / "training.log"
        file = root / source
        if not file.is_file():
            continue
        text = file.read_text(encoding="utf-8-sig")
        losses = {int(epoch): float(loss) for epoch, step, total, loss in TRAIN_LOSS.findall(text) if step == total}
        scores = {int(epoch): float(value) for epoch, value in TRAIN_VALIDATION.findall(text)}
        epochs = [{"epoch": epoch, "loss": losses[epoch], "balancedAccuracy": scores[epoch]}
                  for epoch in sorted(losses.keys() & scores.keys())]
        if not epochs:
            raise ValueError(f"No completed epoch pairs found in {source}")
        result["training"].append({"model": model, "epochs": epochs, "source": source.as_posix()})


def import_curves(root, result, folder):
    artifacts = [
        (1, "original", STAIN / "hospital1_original_predictions.npz", "tumor_probability"),
        (1, "stain", STAIN / "hospital1_stain_predictions.npz", "tumor_probability"),
        (1, "dropout", folder / "hospital1_mc_dropout_predictions.npz", "mc_mean_probability"),
        (1, "dropout_off", folder / "hospital1_mc_dropout_predictions.npz", "dropout_disabled_probability"),
        (2, "original", BASE / "evaluation/test_predictions.npz", "tumor_probability"),
        (2, "stain", H2 / "hospital2_stain_predictions.npz", "tumor_probability"),
    ]
    if not (root / METADATA).is_file():
        return
    import numpy as np

    with (root / METADATA).open(newline="", encoding="utf-8-sig") as stream:
        labels = {int(row[""]): (int(row["center"]), int(row["tumor"])) for row in csv.DictReader(stream)}
    for hospital, model, source, field in artifacts:
        if not (root / source).is_file():
            continue
        with np.load(root / source, allow_pickle=False) as data:
            ids, scores = data["patch_id"], data[field].astype(np.float64)
        size = HOSPITAL_PATCHES[hospital]
        if ids.shape != (size,) or scores.shape != (size,) or len(np.unique(ids)) != size:
            raise ValueError(f"Unexpected patch IDs or score count in {source}")
        if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
            raise ValueError(f"Invalid tumor probabilities in {source}")
        aligned = [labels[int(i)] for i in ids]
        if any(center != hospital or label not in (0, 1) for center, label in aligned):
            raise ValueError(f"Patch labels or hospital IDs disagree for {source}")

        order = np.argsort(-scores, kind="stable")
        ordered_labels = np.array([aligned[i][1] for i in order])
        groups = np.r_[np.flatnonzero(np.diff(scores[order])), size - 1]
        tp = np.cumsum(ordered_labels)[groups]
        fp = groups + 1 - tp
        if not tp[-1] or not fp[-1]:
            raise ValueError(f"Both binary classes are required in {source}")
        recall = tp / tp[-1]
        precision = tp / (tp + fp)
        # Keep true score-threshold points. Thin only the plotting arrays for a compact frontend payload.
        indices = np.unique(np.linspace(0, len(groups) - 1, min(len(groups), 1800), dtype=int))
        result["curves"].append(dict(
            hospital=hospital, model=model, source=source.as_posix(),
            roc=[[0, 0], *np.column_stack((fp[indices] / fp[-1], recall[indices])).tolist()],
            pr=[[0, 1], *np.column_stack((recall[indices], precision[indices])).tolist()],
        ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="Root containing runs/ and dataset/")
    parser.add_argument("--dropout-run", type=Path, default=DROPOUT, help="Path to the original dropout run, relative to --root")
    args = parser.parse_args()
    result = {"rows": [], "discrimination": [], "thresholds": {}, "curves": [], "training": []}
    import_comparisons(args.root, result)
    import_dropout(args.root, result, args.dropout_run)
    import_hybrids(args.root, result)
    import_training(args.root, result, args.dropout_run)
    import_curves(args.root, result, args.dropout_run)
    if not any(result.values()):
        print("No experiment artifacts were found. The report-backed dataset is unchanged.")
        return
    destination = ROOT / "frontend/src/data/imported.json"
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=destination.parent, delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(result, stream, allow_nan=False, separators=(",", ":"))
    temporary.replace(destination)
    print("Imported " + ", ".join(f"{len(value)} {key}" for key, value in result.items()))


if __name__ == "__main__":
    try:
        main()
    except (KeyError, TypeError, OSError, ValueError) as error:
        sys.exit(f"Import failed: {error}")
