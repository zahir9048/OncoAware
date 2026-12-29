"""Compare fixed-budget hybrid referral allocations on validation hospital 1."""

import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
import numpy as np
import torch
from torch import nn
from torchvision import transforms
from torchvision.models import resnet18
from wilds.datasets.camelyon17_dataset import VAL_CENTER

from evaluate import CHECKPOINT, OUTPUT, ROOT, labels_for, metrics, score_hospital, write_json


SPLITS = (50, 60, 70, 80, 90, 100)
RESULT = OUTPUT / "hybrid_validation_10pct_results.json"
PLOT = ROOT / "report_results" / "hybrid_validation_10pct_tradeoff.png"


def brief(name, selection, predicted_tumor, labels):
    referred = np.zeros(len(labels), dtype=bool)
    referred[selection] = True
    false_negative = ~predicted_tumor & (labels == 1)
    false_positive = predicted_tumor & (labels == 0)
    tumor_slots = int(predicted_tumor[selection].sum())
    misses_left = int((false_negative & ~referred).sum())
    return {
        "policy": name,
        "reviewed_predicted_normal": len(selection) - tumor_slots,
        "reviewed_predicted_tumor": tumor_slots,
        "reviewed_total": len(selection),
        "missed_tumor_patches_remaining": misses_left,
        "misses_per_1000_tumor_positive_patches": 1000 * misses_left / int((labels == 1).sum()),
        "baseline_missed_tumor_patches_referred": int(false_negative[selection].sum()),
        "false_positive_patches_remaining": int((false_positive & ~referred).sum()),
        "baseline_false_positive_patches_referred": int(false_positive[selection].sum()),
    }


def plot_tradeoff(result):
    data = result["results"]
    false_positives = "false_positive_patches_remaining"
    missed_tumors = "missed_tumor_patches_remaining"
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    fig.subplots_adjust(left=0.14, right=0.94, top=0.76, bottom=0.18)
    fig.text(0.14, 0.92, "Hybrid referral trade-off", fontsize=20, fontweight="bold", color="#193144")
    fig.text(0.14, 0.855, "Validation hospital 1  |  10% review budget  |  Frozen threshold",
             fontsize=10, color="#465a6b")
    ax.plot([r[false_positives] for r in data[2:]], [r[missed_tumors] for r in data[2:]],
            color="#006d65", marker="o", linewidth=1.9, label="Predicted-normal / predicted-tumor allocation")
    for row in data[2:]:
        ax.annotate(row["policy"], (row[false_positives], row[missed_tumors]),
                    xytext=(0, -12), textcoords="offset points", ha="center", va="top",
                    fontsize=8.5, color="#005d55")
    for row, marker, color in zip(data[:2], ("D", "s"), ("#535a65", "#345878"), strict=True):
        ax.scatter(row[false_positives], row[missed_tumors], marker=marker, s=46,
                   color=color, label=row["policy"], zorder=4)
    ax.set_xlabel("False-positive patches left in automatic decisions")
    ax.set_ylabel("Missed tumor patches left in automatic decisions")
    ax.margins(x=0.14, y=0.17)
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.grid(color="#dce5ec", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01), ncols=2, frameon=False, fontsize=8.5)
    fig.text(0.14, 0.055, "Lower counts are better on both axes. Review is simulated.",
             fontsize=9, color="#465a6b")
    PLOT.parent.mkdir(exist_ok=True)
    with PLOT.open("xb") as stream:
        fig.savefig(stream, format="png", dpi=300, facecolor="white")
    plt.close(fig)


def main():
    if RESULT.exists() or PLOT.exists():
        raise FileExistsError("Hybrid validation results already exist.")
    with (OUTPUT / "threshold_frozen.json").open(encoding="utf-8") as stream:
        manifest = json.load(stream)
    if manifest["validation_hospital"] != 1 or VAL_CENTER != 1 or manifest["split_scheme"] != "official":
        raise RuntimeError("Expected official validation hospital 1.")
    with CHECKPOINT.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != manifest["checkpoint_sha256"]:
            raise RuntimeError("The checkpoint does not match the frozen threshold manifest.")

    device = torch.device("cuda:0")
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    normalization = checkpoint["normalization"]
    transform = transforms.Compose([
        transforms.ToTensor(), transforms.Normalize(normalization["mean"], normalization["std"]),
    ])
    patch_ids, scores = score_hospital(model, device, VAL_CENTER, transform, "Hybrid validation only")
    threshold = manifest["threshold"]
    predicted_tumor = scores >= threshold
    budget = manifest["referral_protocol"]["primary_target_quota"]
    quota = int(len(patch_ids) * budget)
    rank = np.lexsort((patch_ids, np.abs(scores - threshold)))
    rank_normal = rank[~predicted_tumor[rank]]
    rank_tumor = rank[predicted_tumor[rank]]
    if len(rank_normal) < quota or len(rank_tumor) < quota:
        raise RuntimeError("A prediction group cannot fill the fixed review allocations.")
    selections = {"No referral": rank[:0], "General uncertainty": rank[:quota]}
    for share in SPLITS:
        normal_slots = share * quota // 100
        selections[f"{share}/{100 - share}"] = np.concatenate((
            rank_normal[:normal_slots], rank_tumor[:quota - normal_slots],
        ))

    labels = labels_for(VAL_CENTER, patch_ids)
    if metrics(predicted_tumor, labels)["confusion_matrix"] != manifest["ood_validation"]["confusion_matrix"]:
        raise RuntimeError("Validation baseline differs from the frozen manifest.")
    result = {
        "validation_hospital": VAL_CENTER, "patches": len(patch_ids),
        "tumor_positive_patches": int((labels == 1).sum()),
        "checkpoint_sha256": manifest["checkpoint_sha256"], "frozen_threshold": threshold,
        "target_review_budget": budget, "review_slots_per_policy": quota,
        "actual_review_rate": quota / len(patch_ids),
        "allocation_order": "predicted normal / predicted tumor",
        "ranking": "nearest to the frozen threshold; ties by ascending patch index",
        "results": [brief(name, indices, predicted_tumor, labels) for name, indices in selections.items()],
    }
    plot_tradeoff(result)
    write_json(RESULT, result)
    for row in result["results"]:
        print(row["policy"], row["reviewed_predicted_normal"], row["reviewed_predicted_tumor"],
              row["missed_tumor_patches_remaining"], row["false_positive_patches_remaining"], flush=True)
    print(RESULT, PLOT, sep="\n", flush=True)


if __name__ == "__main__":
    main()
