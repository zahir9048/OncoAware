"""Select and render illustrative cases from frozen CAMELYON17 scores."""

import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


root, output = map(Path, sys.argv[1:3])
output.mkdir(parents=True, exist_ok=True)
dataset = root / "dataset/camelyon17_v1.0"
classification = root / "runs/resnet18-stain-hospital1/hospital2_classification"
manifest = json.loads((classification / "frozen_evaluation_manifest.json").read_text(encoding="utf-8"))
saved = json.loads((classification.parent / "hospital2_referral_comparison/results.json").read_text(encoding="utf-8"))
assert manifest["evaluation_hospital"] == saved["hospital"] == 2
assert manifest["threshold_selection_hospital"] == 1

with np.load(root / manifest["original_scores"]) as data:
    ids, original_scores = data["patch_id"], data["tumor_probability"]
with np.load(classification / manifest["stain_scores"]) as data:
    assert np.array_equal(ids, data["patch_id"])
    stain_scores = data["tumor_probability"]
assert len(ids) == len(np.unique(ids)) == saved["patches"] == 85054

with (dataset / "metadata.csv").open(newline="", encoding="utf-8") as stream:
    metadata = {int(row[""]): row for row in csv.DictReader(stream) if row["center"] == "2"}
assert set(ids) == set(metadata)
positive = np.array([metadata[i]["tumor"] == "1" for i in ids])
assert positive.sum() == saved["positive_patches"]


def frozen_outcomes(model, objective, scores):
    threshold = manifest["classification_thresholds_full_precision"][model][objective]
    official = saved["models"][model][objective]
    assert threshold == official["threshold"]
    predicted = scores >= threshold
    order = np.lexsort((ids, np.abs(scores - threshold)))
    eligible = order[~predicted[order]]
    data = {}
    for budget in (10, 20):
        count = min(len(ids) * budget // 100, len(eligible))
        reviewed = np.zeros(len(ids), dtype=bool)
        reviewed[eligible[:count]] = True
        known = official["review_budgets"][str(budget)]["uncertain_normal"]
        assert int(reviewed.sum()) == known["reviewed"]
        assert int((positive & ~predicted & ~reviewed).sum()) == known["remaining_fn"]
        assert int((~positive & predicted & ~reviewed).sum()) == known["remaining_fp"]
        data[budget] = reviewed
    assert int((positive & ~predicted).sum()) == official["no_referral"]["remaining_fn"]
    return threshold, predicted, data


original_threshold, original_tumor, original_review = frozen_outcomes(
    "original", "balanced_accuracy", original_scores)
stain_threshold, stain_tumor, stain_review = frozen_outcomes(
    "stain_augmented", "sensitivity_focused", stain_scores)
stain_ba = manifest["classification_thresholds_full_precision"]["stain_augmented"]["balanced_accuracy"]
confident = positive & ~original_tumor & (original_scores <= 0.05)
corrected = confident & (stain_scores >= stain_ba)
referred = confident & ~stain_tumor
persistent = referred & (stain_scores <= 0.05) & ~stain_review[20]
groups = (
    ("Corrected at both stain cutoffs", corrected),
    ("Corrected at both stain cutoffs", corrected),
    ("Stain-model miss referred by 10%", referred & stain_review[10]),
    ("Stain-model miss referred at 20% only", referred & ~stain_review[10] & stain_review[20]),
    ("Confident miss retained at 20%", persistent),
    ("Confident miss retained at 20%", persistent),
)


def image_path(row):
    specimen = f"patient_{row['patient']}_node_{row['node']}"
    return Path("patches") / specimen / f"patch_{specimen}_x_{row['x_coord']}_y_{row['y_coord']}.png"


cases = []
used_slides = set()
for letter, (group, mask) in zip("ABCDEF", groups, strict=True):
    candidates = np.flatnonzero(mask)
    print(f"{letter}: {group} | {len(candidates):,} eligible examples", flush=True)
    j = next(j for j in candidates[np.argsort(ids[candidates])] if metadata[ids[j]]["slide"] not in used_slides)
    patch = int(ids[j])
    row = metadata[patch]
    used_slides.add(row["slide"])
    case = {"panel": letter, "patch_id": patch, "slide_id": row["slide"], "actual_class": "Tumor",
            "selection_group": group, "source_image": image_path(row).as_posix()}
    for name, threshold, scores, predicted, review in (
        ("original", original_threshold, original_scores, original_tumor, original_review),
        ("stain_augmented", stain_threshold, stain_scores, stain_tumor, stain_review),
    ):
        case[f"{name}_threshold"] = threshold
        case[f"{name}_tumor_probability"] = float(scores[j])
        case[f"{name}_predicted_class"] = "Tumor" if predicted[j] else "Normal"
        for budget in (10, 20):
            assert not (predicted[j] and review[budget][j])
            case[f"{name}_review_{budget}pct"] = "Yes" if review[budget][j] else "No"
    with Image.open(dataset / case["source_image"]) as patch_image:
        assert patch_image.size == (96, 96)
        print(f"  ID {patch}: label Tumor | {case['original_tumor_probability']:.6g} / "
              f"{case['stain_augmented_tumor_probability']:.6g}", flush=True)
    cases.append(case)

with (output / "Hospital2_Confident_False_Negatives.csv").open("w", encoding="utf-8", newline="") as stream:
    writer = csv.DictWriter(stream, list(cases[0]))
    writer.writeheader()
    writer.writerows(cases)

plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
width, height = 3.32, 5.84
fig = plt.figure(figsize=(width, height), facecolor="white")
ink, muted, teal = "#172938", "#4a5d6b", "#007569"
fig.text(0.309, 0.973, "Model", size=7.5, weight="bold", color=ink)
fig.text(0.494, 0.973, "p · Class", size=7.5, weight="bold", color=ink)
fig.text(0.975, 0.973, "Review 10/20%", ha="right", size=7.5, weight="bold", color=ink)

for i, case in enumerate(cases):
    y = 0.846 - i * 0.154
    fig.add_artist(plt.Line2D([0.018, 0.982], [y + 0.112] * 2, transform=fig.transFigure,
                              color="#d9e2e8", linewidth=0.65))
    ax = fig.add_axes([0.021, y - 0.027, 0.248, 0.248 * width / height])
    with Image.open(dataset / case["source_image"]) as patch_image:
        ax.imshow(patch_image.convert("RGB"), interpolation="nearest")
    ax.set_axis_off()
    fig.text(0.309, y + 0.075, f"({case['panel'].lower()})  ID {case['patch_id']} · Actual: Tumor",
             size=8.1, weight="bold", color=ink)
    for k, (name, label) in enumerate((("original", "Original"), ("stain_augmented", "Stain"))):
        row_y = y + 0.035 - k * 0.040
        prediction = case[f"{name}_predicted_class"]
        score = f"{case[f'{name}_tumor_probability']:.4g}"
        reviews = " / ".join(case[f"{name}_review_{pct}pct"] for pct in (10, 20))
        fig.text(0.309, row_y, label, size=7.8, color=muted)
        fig.text(0.494, row_y, f"{score} · {prediction}", size=7.8,
                 color=teal if prediction == "Tumor" else ink)
        fig.text(0.958, row_y, reviews, ha="right", size=7.8, color=ink)

for ext in ("png", "pdf"):
    fig.savefig(output / f"Hospital2_Confident_False_Negatives.{ext}", dpi=450, facecolor="white")
plt.close(fig)
