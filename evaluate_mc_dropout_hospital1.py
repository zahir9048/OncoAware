"""Evaluate a fine-tuned ResNet-18 with deterministic and MC dropout on Hospital 1."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import xlogy
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.models import resnet18

from compare_model_referrals_hospital1 import file_hash, outcome
from compare_validation_thresholds import select_sensitive_threshold
from evaluate import HospitalPatches, ROOT, choose_threshold, labels_for, metrics, write_json


HOSPITAL = 1
PASSES = 30
MC_SEED = 2026
BUDGETS = (5, 10, 20)
BASE = ROOT / "runs" / "resnet18-stain-hospital1"


def entropy(probs):
    return -(xlogy(probs, probs) + xlogy(1 - probs, 1 - probs))


@torch.inference_mode()
def score(checkpoint):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    device = torch.device("cuda:0")
    torch.cuda.manual_seed(MC_SEED)
    model = resnet18(weights=None)
    model.fc = nn.Sequential(nn.Dropout(checkpoint["dropout_rate"]), nn.Linear(model.fc.in_features, 2))
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    backbone = nn.Sequential(*list(model.children())[:-1])
    dropout, linear = model.fc
    dropout.train()
    if any(module.training for module in model.modules() if isinstance(module, nn.BatchNorm2d)):
        raise RuntimeError("Batch normalization must stay in evaluation mode.")
    norm = checkpoint["normalization"]
    transform = transforms.Compose([
        transforms.ToTensor(), transforms.Normalize(norm["mean"], norm["std"]),
    ])
    dataset = HospitalPatches(HOSPITAL, transform)
    loader = DataLoader(dataset, batch_size=128, num_workers=4, pin_memory=True)
    ids, deterministic, samples = [], [], []
    print(f"Hospital 1 | {len(dataset):,} patches | {PASSES} stochastic head passes | batch norm in eval mode", flush=True)
    for step, (patch_ids, images) in enumerate(loader, 1):
        features = backbone(images.to(device, non_blocking=True)).flatten(1)
        ordinary = linear(features).softmax(dim=-1)[:, 1]
        # The backbone is deterministic, so share its features across the 30 independent head passes.
        stochastic = linear(dropout(features.unsqueeze(0).expand(PASSES, -1, -1)))
        stochastic = stochastic.softmax(dim=-1)[..., 1].transpose(0, 1)
        ids.append(patch_ids.numpy())
        deterministic.append(ordinary.cpu().numpy())
        samples.append(stochastic.cpu().numpy())
        if step == 1 or step == len(loader) or step % 50 == 0:
            print(f"Hospital 1 deterministic + MC dropout | batch {step}/{len(loader)}", flush=True)
    return np.concatenate(ids), np.concatenate(deterministic), np.concatenate(samples)


def compare_mode(name, ids, probs, labels, extra_scores, previous=None):
    auc = float(roc_auc_score(labels, probs))
    ap = float(average_precision_score(labels, probs))
    print(f"{name} | AUROC {auc:.4f} | average precision {ap:.4f}", flush=True)
    cutoffs = {
        "balanced_accuracy": choose_threshold(probs, labels),
        "sensitivity_at_85pct_specificity": select_sensitive_threshold(probs, labels),
    }
    reports = {}
    for rule, cutoff in cutoffs.items():
        predicted = probs >= cutoff
        classifier = metrics(predicted, labels)
        if previous and classifier["confusion_matrix"] != previous[rule]["no_referral_to_confusion"]:
            raise ValueError("The stain baseline did not reproduce.")
        if rule == "sensitivity_at_85pct_specificity" and classifier["specificity"] < 0.85:
            raise ValueError("Sensitivity cutoff violates the specificity floor.")
        print(f"  {rule} | cutoff {cutoff:.8f} | accuracy {classifier['accuracy']:.2%} | "
              f"sens {classifier['sensitivity']:.2%} | spec {classifier['specificity']:.2%} | "
              f"BA {classifier['balanced_accuracy']:.2%}", flush=True)
        codes = (2 * labels + predicted).astype(np.int64)
        baseline = np.bincount(codes, minlength=4)
        orderings = {
            "distance_to_threshold": -np.abs(probs - cutoff),
            "mean_probability": probs,
            "predictive_entropy": entropy(probs),
            **extra_scores,
        }
        normal_count = int((~predicted).sum())
        referrals = {}
        for score_name, rankings in orderings.items():
            rank = np.lexsort((ids, -rankings))
            ranked_normal = rank[~predicted[rank]]
            by_budget = {}
            for pct in BUDGETS:
                count = min(pct * len(ids) // 100, normal_count)
                policies = {}
                for policy_name, selected in (("general_uncertainty", rank[:count]),
                                              ("uncertain_normal", ranked_normal[:count])):
                    row = outcome(codes, selected, baseline)
                    row["misses_per_1000_positive_patches"] = 1000 * row["remaining_fn"] / int(labels.sum())
                    row["baseline_false_negatives_referred"] = int(baseline[2]) - row["remaining_fn"]
                    policies[policy_name] = row
                    print(f"    {pct:>2}% {score_name:<24} {policy_name:<20} | "
                          f"FN {row['remaining_fn']:,} | FP {row['remaining_fp']:,} | yield {row['referral_error_yield']:.2%} | "
                          f"sens {row['sensitivity']:.2%} | spec {row['specificity']:.2%} | BA {row['balanced_accuracy']:.2%}",
                          flush=True)
                by_budget[str(pct)] = policies
            referrals[score_name] = by_budget
        reports[rule] = {"threshold": cutoff, "classification": classifier, "referrals": referrals}

    return {"auroc": auc, "average_precision": ap, "brier_score": float(brier_score_loss(labels, probs)),
            "thresholds": reports}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    run = parser.parse_args().run_dir.resolve()
    result_file = run / "hospital1_mc_dropout_comparison.json"
    prediction_file = run / "hospital1_mc_dropout_predictions.npz"
    if result_file.exists() or prediction_file.exists():
        raise FileExistsError("Hospital 1 MC dropout outputs already exist.")
    with (BASE / "hospital1_comparison.json").open(encoding="utf-8") as stream:
        baseline = json.load(stream)
    source_hash = file_hash(BASE / "checkpoints" / "best.pt")
    if baseline["hospital"] != HOSPITAL or baseline["stain_checkpoint_sha256"] != source_hash:
        raise ValueError("The original stain checkpoint or validation provenance changed.")
    checkpoint_path = run / "checkpoints" / "best.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if (checkpoint["dropout_rate"] != 0.30 or checkpoint["source_checkpoint"]["sha256"] != source_hash
        or checkpoint["stain_augmentation"] != baseline["stain_augmentation"]
        or checkpoint["checkpoint_selection_split"] != "id_val"
        or checkpoint["split_scheme"] != "official"):
        raise ValueError("Unexpected dropout checkpoint lineage or training settings.")

    ids, deterministic, samples = score(checkpoint)
    with np.load(BASE / "hospital1_stain_predictions.npz") as arrays:
        baseline_scores = arrays["tumor_probability"]
        if not np.array_equal(ids, arrays["patch_id"]):
            raise ValueError("Saved baseline scores do not match the Hospital 1 patch IDs.")
    if (len(ids) != baseline["patches"] or len(np.unique(ids)) != len(ids)
        or samples.shape != (len(ids), PASSES)
        or not (np.isfinite(samples).all() and np.isfinite(deterministic).all() and np.isfinite(baseline_scores).all())):
        raise ValueError("Invalid Hospital 1 predictions.")

    labels = labels_for(HOSPITAL, ids)
    mean = samples.mean(axis=1, dtype=np.float64)
    std = samples.std(axis=1, dtype=np.float64)
    if np.count_nonzero(std) == 0:
        raise RuntimeError("All stochastic predictions are identical.")
    mutual_information = np.maximum(entropy(mean) - entropy(samples.astype(np.float64)).mean(axis=1), 0)
    operating_points = baseline["operating_points"]
    expected = {
        rule: {"no_referral_to_confusion": operating_points[key]["stain_augmented"]["confusion_matrix"]}
        for rule, key in (("balanced_accuracy", "each_model_max_balanced_accuracy"),
                          ("sensitivity_at_85pct_specificity", "specificity_at_least_85pct"))
    }
    modes = {
        "existing_stain_deterministic": compare_mode(
            "existing_stain_deterministic", ids, baseline_scores.astype(np.float64), labels, {}, expected),
        "fine_tuned_dropout_disabled": compare_mode(
            "fine_tuned_dropout_disabled", ids, deterministic.astype(np.float64), labels, {}),
        "fine_tuned_mc_dropout": compare_mode(
            "fine_tuned_mc_dropout", ids, mean, labels, {"predictive_std": std, "mutual_information": mutual_information}),
    }
    with (BASE / "hospital1_referral_comparison" / "results.json").open(encoding="utf-8") as stream:
        prior_referrals = json.load(stream)["models"]["stain_augmented"]["operating_points"]
    for rule in expected:
        actual = modes["existing_stain_deterministic"]["thresholds"][rule]["referrals"]["distance_to_threshold"]["10"]
        known = prior_referrals[rule]["review_budgets"]["10"]
        for policy in actual:
            if any(actual[policy][metric] != value for metric, value in known[policy].items()):
                raise ValueError("The previously reported stain referral outcomes differ.")

    with prediction_file.open("xb") as stream:
        np.savez_compressed(stream, patch_id=ids, baseline_probability=baseline_scores,
                            dropout_disabled_probability=deterministic, stochastic_probabilities=samples,
                            mc_mean_probability=mean, mc_std=std, mc_entropy=entropy(mean),
                            mc_mutual_information=mutual_information)
    result = {
        "hospital": HOSPITAL, "partition": "official out-of-distribution validation",
        "patches": len(ids), "positive_patches": int(labels.sum()),
        "saved_prediction_file": prediction_file.name,
        "source_checkpoint_sha256": source_hash, "dropout_checkpoint_sha256": file_hash(checkpoint_path),
        "source_checkpoint_epoch": checkpoint["source_checkpoint"]["epoch"],
        "dropout_checkpoint_epoch": checkpoint["epoch"],
        "dropout_checkpoint_id_val_balanced_accuracy": checkpoint["id_val_balanced_accuracy"],
        "dropout_rate": checkpoint["dropout_rate"], "learning_rate": checkpoint["learning_rate"],
        "stain_augmentation": checkpoint["stain_augmentation"], "mc_passes": PASSES, "mc_seed": MC_SEED,
        "mc_implementation": "30 independent dropout masks in the head on shared deterministic backbone features",
        "batch_normalization": "evaluation mode",
        "classification_score": "deterministic tumor probability or mean MC tumor probability",
        "mean_probability_ranking": "highest tumor probability first, a risk-ranking comparator rather than uncertainty",
        "predictive_std": "population standard deviation across stochastic tumor probabilities",
        "predictive_entropy": "binary entropy of the deterministic or mean probability, in nats",
        "mutual_information": "entropy of mean probability minus mean entropy across stochastic passes, in nats",
        "referral_budgets_pct": list(BUDGETS),
        "review_quota": "round down from all hospital patches, capped by the predicted-normal pool for both policies",
        "rank_tie_break": "ascending dataset patch index",
        "post_referral_denominator": "automatically classified patches, stratified by true class for sensitivity and specificity",
        "threshold_fit_and_evaluation": "same Hospital 1 patches",
        "modes": modes,
    }
    write_json(result_file, result)
    print(f"Complete. Saved {result_file}", flush=True)


if __name__ == "__main__":
    main()
