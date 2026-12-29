"""Freeze a validation-selected threshold, then evaluate the held-out hospital once."""

import csv
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import resnet18
from wilds.datasets.camelyon17_dataset import TEST_CENTER, VAL_CENTER


ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "dataset" / "camelyon17_v1.0"
RUN = ROOT / "runs" / "resnet18-20261209-004502"
CHECKPOINT = RUN / "checkpoints" / "best.pt"
OUTPUT = RUN / "evaluation"


class HospitalPatches(Dataset):
    def __init__(self, center, transform):
        self.transform = transform
        self.paths = []
        with (DATA / "metadata.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                if int(row["center"]) == center:
                    patient = f'patient_{row["patient"]}_node_{row["node"]}'
                    name = f'patch_{patient}_x_{row["x_coord"]}_y_{row["y_coord"]}.png'
                    self.paths.append((int(row[""]), DATA / "patches" / patient / name))

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        patch_id, path = self.paths[index]
        with Image.open(path) as image:
            return patch_id, self.transform(image.convert("RGB"))


@torch.inference_mode()
def score_hospital(model, device, center, transform, split):
    dataset = HospitalPatches(center, transform)
    if not dataset:
        raise RuntimeError(f"No patches for hospital {center}")
    loader = DataLoader(dataset, batch_size=128, num_workers=4, pin_memory=True)
    patch_ids, scores = [], []
    for step, (batch_ids, images) in enumerate(loader, start=1):
        logits = model(images.to(device, non_blocking=True))
        probabilities = logits.softmax(dim=1)[:, 1]
        patch_ids.append(batch_ids.numpy())
        scores.append(probabilities.cpu().numpy().astype(np.float64))
        if step == 1 or step == len(loader) or step % 100 == 0:
            print(f"{split} hospital {center}: batch {step}/{len(loader)}", flush=True)
    ids, probabilities = np.concatenate(patch_ids), np.concatenate(scores)
    if len(np.unique(ids)) != len(ids) or not np.isfinite(probabilities).all():
        raise RuntimeError(f"Invalid {split} patch IDs or probabilities")
    return ids, probabilities


def labels_for(center, patch_ids):
    with (DATA / "metadata.csv").open(newline="") as stream:
        labels = {int(row[""]): int(row["tumor"]) for row in csv.DictReader(stream)
                  if int(row["center"]) == center}
    if len(labels) != len(patch_ids):
        raise RuntimeError("Prediction and label counts differ")
    return np.array([labels[patch_id] for patch_id in patch_ids], dtype=np.int64)


def choose_threshold(scores, labels):
    order = np.argsort(-scores, kind="stable")
    scores, labels = scores[order], labels[order]
    ends = np.r_[np.flatnonzero(scores[1:] != scores[:-1]), len(scores) - 1]
    counts = ends + 1
    true_positives = np.cumsum(labels)[ends]
    false_positives = counts - true_positives
    positives = labels.sum()
    negatives = len(labels) - positives
    # Maximizing this integer numerator is equivalent to maximizing balanced accuracy.
    objectives = np.r_[0, true_positives * negatives - false_positives * positives]
    choices = np.r_[np.nextafter(scores[0], np.inf), scores[ends]]
    ties = choices[objectives == objectives.max()]
    return float(min(ties, key=lambda t: (abs(t - 0.5), -t)))


def metrics(predictions, labels):
    tp = int(np.count_nonzero(predictions & (labels == 1)))
    fp = int(np.count_nonzero(predictions & (labels == 0)))
    tn = int(np.count_nonzero(~predictions & (labels == 0)))
    fn = int(np.count_nonzero(~predictions & (labels == 1)))
    sensitivity = tp / (tp + fn)
    specificity = tn / (tn + fp)
    return {
        "patches": len(labels), "accuracy": (tp + tn) / len(labels),
        "balanced_accuracy": (sensitivity + specificity) / 2,
        "sensitivity": sensitivity, "specificity": specificity,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def write_json(path, contents):
    temporary = path.with_suffix(".json.tmp")
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(contents, stream, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def main():
    if OUTPUT.exists():
        raise RuntimeError(f"Evaluation directory already exists: {OUTPUT}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    device = torch.device("cuda:0")
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    if checkpoint["split_scheme"] != "official" or checkpoint["checkpoint_selection_split"] != "id_val":
        raise RuntimeError("Unexpected checkpoint provenance")
    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    normalization = checkpoint["normalization"]
    transform = transforms.Compose([
        transforms.ToTensor(), transforms.Normalize(normalization["mean"], normalization["std"]),
    ])
    OUTPUT.mkdir()
    val_ids, val_scores = score_hospital(model, device, VAL_CENTER, transform, "OOD validation")
    val_labels = labels_for(VAL_CENTER, val_ids)
    threshold = choose_threshold(val_scores, val_labels)
    with CHECKPOINT.open("rb") as stream:
        checkpoint_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    manifest = {
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(CHECKPOINT.relative_to(ROOT)), "checkpoint_sha256": checkpoint_hash,
        "checkpoint_epoch": checkpoint["epoch"], "dataset": "camelyon17_v1.0",
        "split_scheme": "official", "validation_hospital": VAL_CENTER, "test_hospital": TEST_CENTER,
        "threshold": threshold, "selection_metric": "OOD validation balanced accuracy",
        "threshold_tie_break": "closest to 0.5, then higher threshold", 
        "prediction_rule": "tumor if softmax tumor probability >= threshold",
        "test_metrics": ["accuracy", "balanced_accuracy"],
        "ood_validation": metrics(val_scores >= threshold, val_labels),
        "referral_protocol": {
            "evaluated_in_this_run": False, "primary_target_quota": 0.10,
            "optional_quotas": [0.05, 0.20],
            "score": "-abs(tumor_probability - threshold)",
            "quota_rule": "round down quota times all patches, capped at count predicted normal",
            "ranking_tie_break": "ascending dataset patch index",
        },
    }
    write_json(OUTPUT / "threshold_frozen.json", manifest)
    print(f"Threshold frozen at {threshold:.12g} before held-out scoring", flush=True)

    test_ids, test_scores = score_hospital(model, device, TEST_CENTER, transform, "Held-out test")
    predictions = test_scores >= threshold
    with (OUTPUT / "test_predictions.npz").open("xb") as stream:
        np.savez_compressed(stream, patch_id=test_ids, tumor_probability=test_scores, predicted_tumor=predictions)
        stream.flush()
        os.fsync(stream.fileno())
    test_labels = labels_for(TEST_CENTER, test_ids)
    result = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "threshold_manifest": "threshold_frozen.json", "threshold": threshold,
        "hospital": TEST_CENTER, **metrics(predictions, test_labels),
    }
    write_json(OUTPUT / "test_results.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
