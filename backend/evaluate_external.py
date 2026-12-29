"""Evaluate all released modes on the preserved 400-patch external sample."""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
from statistics import mean, median

from PIL import Image

from .download_model import DIGESTS, RESEARCH_DIGESTS
from .verify_release import request

MODES = ("original", "stain", "dropout_off", "dropout")
OBJECTIVES = ("balanced_accuracy", "sensitivity_focused")
BATCH_SIZE = 25
BASE_MC_SEED = 2026


def load_sample(source):
    records = json.loads((source / "sample.json").read_text(encoding="utf-8"))
    fingerprints = {row: digest for row, _, digest in
                    json.loads((source / "images_verified.json").read_text(encoding="utf-8"))}
    locations = {(row["slide"], row["x"], row["y"]) for row in records}
    if (len(records) != 400 or len(locations) != 400 or len(fingerprints) != 400
            or Counter(row["label"] for row in records) != {0: 200, 1: 200}
            or [row["row"] for row in records] != sorted(set(row["row"] for row in records))):
        raise ValueError("Expected the original balanced, deduplicated 400-patch sample in its recorded order")
    images = {}
    for record in records:
        index = record["row"]
        contents = (source / "images" / f"{index}.img").read_bytes()
        with Image.open(BytesIO(contents)) as image:
            if image.size != (96, 96) or image.format != "JPEG" or image.mode != "RGB":
                raise ValueError(f"Unexpected image format for row {index}")
            if sha256(image.tobytes()).hexdigest() != fingerprints[index]:
                raise ValueError(f"Decoded pixels differ from the original sample at row {index}")
        images[index] = contents
    return records, images


def score_batches(base, records, images, model, objective, threshold, mode):
    predictions = []
    times = []
    for batch_number, start in enumerate(range(0, len(records), BATCH_SIZE)):
        group = records[start:start + BATCH_SIZE]
        files = [("files", f"{record['row']}.jpg", images[record["row"]]) for record in group]
        fields = {"model": model, "objective": objective, "budget": "0"}
        if mode == "mc":
            fields["mc_seed"] = BASE_MC_SEED + batch_number
        output = request(base, "/predict/batch", fields, files)
        if output["review"]["coverage"] != 1 or output["review"]["referred_count"] != 0:
            raise ValueError("External sample predictions must have zero referral")
        for example, prediction in zip(group, output["predictions"], strict=True):
            score = prediction["tumor_probability"]
            decision = int(prediction["predicted_class"] == "Tumor")
            if (prediction["filename"] != f"{example['row']}.jpg" or prediction["model"] != model
                    or prediction["mode"] != mode or prediction["objective"] != objective
                    or prediction["threshold"] != threshold or decision != int(score >= threshold)
                    or abs(prediction["threshold_distance"] - abs(score - threshold)) > 1e-12):
                raise ValueError("API prediction disagrees with the selected row, mode or threshold")
            if mode == "mc" and (
                prediction["mc_passes"] != 30 or prediction["mean_tumor_probability"] != score
                or prediction["predictive_std"] is None or prediction["mutual_information"] is None
                or prediction["predictive_std"] < 0 or prediction["mutual_information"] < 0
            ):
                raise ValueError("MC response is missing stochastic uncertainty")
            predictions.append({**example, "model": model, "mode": mode, "objective": objective,
                                "threshold": threshold, "prediction": decision, "tumor_score": score,
                                "predictive_std": prediction["predictive_std"],
                                "predictive_entropy": prediction["predictive_entropy"],
                                "mutual_information": prediction["mutual_information"],
                                "threshold_distance": prediction["threshold_distance"],
                                "mc_seed": fields.get("mc_seed"), "device": prediction["device"]})
        times.append(output["inference_ms"])
    return predictions, times


def metrics(predictions, threshold, times):
    matrix = Counter((row["label"], row["prediction"]) for row in predictions)
    tn, fp, fn, tp = (matrix[key] for key in ((0, 0), (0, 1), (1, 0), (1, 1)))
    sensitivity, specificity = tp / (tp + fn), tn / (tn + fp)
    return {
        "threshold": threshold, "correct": tn + tp, "accuracy": (tn + tp) / len(predictions),
        "precision": tp / (tp + fp) if tp + fp else 0.0, "sensitivity": sensitivity,
        "specificity": specificity, "f1": 2 * tp / (2 * tp + fp + fn),
        "balanced_accuracy": (sensitivity + specificity) / 2,
        "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "batch_inference_ms_mean": mean(times), "batch_inference_ms_median": median(times),
        "inference_ms_per_patch": sum(times) / len(predictions), "batch_inference_ms": times,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=Path, required=True, help="Existing sample.json, images_verified.json and images/")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    base = args.api.rstrip("/")
    records, images = load_sample(args.sample)
    timing_devices = set()
    inventory = {row["id"]: row for row in request(base, "/models")["models"]}
    results, predictions = {}, []
    for model in MODES:
        model_info = inventory[model]
        if not model_info["available"]:
            raise RuntimeError(f"Checkpoint unavailable for {model}")
        mode = model_info["mode"]
        options = model_info["thresholds"]
        warmup = [("files", f"{row['row']}.jpg", images[row["row"]]) for row in records[:BATCH_SIZE]]
        request(base, "/predict/batch", {"model": model, "budget": "0"}, warmup)
        model_results = {}
        prior = None
        for objective in OBJECTIVES:
            rows, elapsed = score_batches(base, records, images, model, objective, options[objective], mode)
            if prior and not all(math.isclose(row["tumor_score"], previous["tumor_score"], abs_tol=1e-7)
                                 for row, previous in zip(rows, prior, strict=True)):
                raise ValueError(f"Scores changed between threshold runs for {model}")
            prior = rows
            timing_devices.update(row["device"] for row in rows)
            model_results[objective] = metrics(rows, options[objective], elapsed)
            predictions.extend(rows)
            print(f"{model} {objective} {model_results[objective]['correct']}/{len(rows)} correct", flush=True)
        results[model] = dict(label=model_info["label"], mode=mode, operating_points=model_results)

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    summary = {
        "dataset": "KE9037/PatchCamelyon", "split": "test", "patches": len(records),
        "positive_patches": sum(row["label"] for row in records),
        "source_slides": len({row["slide"] for row in records}), "batch_size": BATCH_SIZE,
        "referral_budget_pct": 0, "mc_passes": 30, "mc_base_seed": BASE_MC_SEED,
        "mc_seed_rule": "base seed plus zero-based batch index, reused across both operating points",
        "timing_device": sorted(timing_devices),
        "timing_method": "API inference_ms after one warm-up batch per checkpoint mode, excluding checkpoint loading, decoding and HTTP",
        "sample_manifest_sha256": sha256((args.sample / "sample.json").read_bytes()).hexdigest(),
        "image_fingerprints_sha256": sha256((args.sample / "images_verified.json").read_bytes()).hexdigest(),
        "checkpoint_digests": {name: value for name, value in {**DIGESTS, **RESEARCH_DIGESTS}.items() if name.endswith(".pt")},
        "measured_utc": datetime.now(timezone.utc).isoformat(), "models": results,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
