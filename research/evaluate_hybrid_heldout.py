"""Apply the validation-selected 70/30 allocation to saved held-out predictions."""

import json

import numpy as np

from compare_hybrids import brief
from evaluate import OUTPUT, labels_for, write_json


def read_json(filename):
    with (OUTPUT / filename).open(encoding="utf-8") as stream:
        return json.load(stream)


def main():
    output = OUTPUT / "hybrid_70_30_heldout_10pct_exploratory.json"
    if output.exists():
        raise FileExistsError(output)
    frozen = read_json("threshold_frozen.json")
    original = read_json("referral_10pct_results.json")
    validation = read_json("hybrid_validation_10pct_results.json")
    threshold = frozen["threshold"]
    hospital = frozen["test_hospital"]
    quota = original["common_review_count"]
    budget = frozen["referral_protocol"]["primary_target_quota"]
    if (
        threshold != original["frozen_threshold"]
        or threshold != validation["frozen_threshold"]
        or validation["validation_hospital"] != frozen["validation_hospital"]
        or original["test_hospital"] != hospital
        or original["target_review_rate"] != budget
        or validation["target_review_budget"] != budget
    ):
        raise ValueError("The comparison inputs disagree with the frozen protocol.")

    with np.load(OUTPUT / "test_predictions.npz") as data:
        ids = data["patch_id"]
        scores = data["tumor_probability"]
        predicted_tumor = data["predicted_tumor"]
    if (len(ids) != original["test_patches"]
        or len(np.unique(ids)) != len(ids)
        or not np.isfinite(scores).all()
        or not np.array_equal(predicted_tumor, scores >= threshold)):
        raise ValueError("Saved held-out scores or decisions disagree with the original evaluation.")

    # All three policies are fixed before looking up labels.
    ranked = np.lexsort((ids, np.abs(scores - threshold)))
    ranked_normal = ranked[~predicted_tumor[ranked]]
    ranked_tumor = ranked[predicted_tumor[ranked]]
    normal_slots = 70 * quota // 100
    tumor_slots = quota - normal_slots
    if len(ranked_normal) < quota or len(ranked_tumor) < tumor_slots:
        raise ValueError("A prediction group cannot fill the required review quota.")
    selections = {
        "no_referral": ranked[:0],
        "general_uncertainty": ranked[:quota],
        "uncertain_normal": ranked_normal[:quota],
        "hybrid_70_30": np.concatenate((ranked_normal[:normal_slots], ranked_tumor[:tumor_slots])),
    }
    labels = labels_for(hospital, ids)
    rows = {}
    for name, selection in selections.items():
        row = brief(name, selection, predicted_tumor, labels)
        if name in original["policies"]:
            expected = original["policies"][name]
            if (
                row["reviewed_total"] != expected["reviewed_patches"]
                or row["missed_tumor_patches_remaining"] != expected["residual_false_negatives"]
                or row["false_positive_patches_remaining"] != expected["residual_false_positives"]
            ):
                raise ValueError(f"Original result did not reproduce for {name}.")
        row["total_errors_remaining_equal_weight"] = (
            row["missed_tumor_patches_remaining"] + row["false_positive_patches_remaining"]
        )
        rows[name] = row

    result = {
        "status": "exploratory",
        "reason": "The hybrid was proposed after the original held-out results were available.",
        "chosen_allocation": "70% predicted normal / 30% predicted tumor, evaluated on validation hospital 1",
        "validation_results": "hybrid_validation_10pct_results.json",
        "held_out_hospital": hospital,
        "patches": len(ids),
        "target_review_rate": budget,
        "actual_review_rate": quota / len(ids),
        "review_slots_per_policy": quota,
        "frozen_threshold": threshold,
        "threshold_manifest": "threshold_frozen.json",
        "prediction_source": "test_predictions.npz",
        "ranking": "nearest to frozen threshold; ties by ascending patch index",
        "rounding": "round predicted-normal slots down and assign remaining slots to predicted tumor",
        "policies": rows,
    }
    write_json(output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
