# Research scripts

This directory contains the original CAMELYON17-WILDS experiments. Run these scripts from the repository root as `python research/<script>.py`. The app uses the released checkpoints for inference.

| Task | Script |
| --- | --- |
| Train the original, stain-augmented, and fine-tuned classifiers | [train.py](train.py) |
| Select the baseline threshold and evaluate Hospital 2 | [evaluate.py](evaluate.py) |
| Compare Hospital 1 thresholds and stain augmentation | [compare_validation_thresholds.py](compare_validation_thresholds.py), [compare_stain_on_hospital1.py](compare_stain_on_hospital1.py) |
| Evaluate frozen Hospital 2 operating points | [evaluate_hospital2_classification.py](evaluate_hospital2_classification.py) |
| Evaluate budgeted referral | [compare_referrals.py](compare_referrals.py), [compare_model_referrals_hospital1.py](compare_model_referrals_hospital1.py), [compare_model_referrals_hospital2.py](compare_model_referrals_hospital2.py) |
| Explore hybrid allocations | [compare_hybrids.py](compare_hybrids.py), [evaluate_hybrid_heldout.py](evaluate_hybrid_heldout.py) |
| Evaluate fine-tuned deterministic and MC dropout modes | [evaluate_mc_dropout_hospital1.py](evaluate_mc_dropout_hospital1.py) |
| Render illustrative confident false negatives | [build_confident_false_negatives.py](build_confident_false_negatives.py) |

## Original environment

The experiments used Python 3.13, PyTorch 2.9.1 with CUDA 13.0, and an RTX 5070. From a research virtual environment with a compatible GPU and driver, install the research dependencies.

```bash
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r research/requirements.txt
```

The labeled benchmark belongs in `dataset/camelyon17_v1.0/` at the repository root. Preserve original outputs under `runs/` for evaluation and reproduction. The [repository README](../README.md) lists the experiment artifact paths and the [conference report](../reports/OncoAware_Conference_Report.pdf) describes the operating points.

[Research proposal PDF](proposal/CAMELYON17_WILDS_Research_Proposal_Revised.pdf) and [editable Word source](proposal/CAMELYON17_WILDS_Research_Proposal_Revised.docx).
