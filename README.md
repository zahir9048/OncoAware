# OncoAware

Advanced AI course project by Zahir Khan and Muhammad Haris at FAST-NUCES Karachi. OncoAware classifies tumor patches from CAMELYON17-WILDS and compares uncertainty-guided referral policies across hospitals. Hospital 1 was used to select thresholds. Hospital 2 was the held-out evaluation hospital.

## Documents

- [Updated report (PDF)](OncoAware_Report.pdf)
- [Updated report (Word)](OncoAware_Report.docx)
- [Research proposal (PDF)](CAMELYON17_WILDS_Research_Proposal_Revised.pdf)
- [Research proposal (Word)](CAMELYON17_WILDS_Research_Proposal_Revised.docx)

## Code

- [train.py](train.py) trains the baseline, stain-augmented, and MC dropout models.
- [evaluate.py](evaluate.py) selects the baseline threshold on Hospital 1 and evaluates Hospital 2 using the frozen threshold.
- [compare_model_referrals_hospital2.py](compare_model_referrals_hospital2.py) compares referral policies using frozen thresholds and saved predictions.
- [build_confident_false_negatives.py](build_confident_false_negatives.py) rebuilds the qualitative case figure from saved scores and dataset patches.

The experiments used Python 3.13, PyTorch 2.9.1 with CUDA 13.0, and an RTX 5070. Run these commands in PowerShell from the repository folder.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
```

Extract the labeled [CAMELYON17-WILDS dataset](https://wilds.stanford.edu/datasets/#camelyon17) under `dataset/camelyon17_v1.0/`. The evaluation scripts expect the dataset and relevant original checkpoints or saved prediction files in their documented run folders.

```powershell
python train.py --run-dir runs/reproduction-baseline --epochs 5 --batch-size 128 --seed 42
python train.py --run-dir runs/reproduction-stain --epochs 5 --batch-size 128 --seed 42 --stain-strength 0.10
```

The report describes the operating points, saved results, and the exploratory analyses.
