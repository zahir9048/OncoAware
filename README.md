# OncoAware

**Detecting tumors. Recognizing uncertainty.**

OncoAware is an Advanced AI research prototype by Zahir Khan and Muhammad Haris at FAST-NUCES Karachi. It evaluates tumor versus normal classification of individual histopathology patches under cross-hospital distribution shift. Operational self-awareness means estimating uncertainty and using it to prioritize patches for simulated review within a fixed quota. The experiments measure patch-level classification and simulated referral outcomes. The application is for academic research use.

## Application

| Page | Features |
| --- | --- |
| Research Dashboard | CAMELYON17-WILDS split, Hospital 2 findings, interactive referral filters and coverage, MC dropout comparison, and the report's false-negative examples |
| Live Prediction | 96 × 96 patch upload, public benchmarks, frozen thresholds, four inference modes, side-by-side comparison, uncertainty, CPU or CUDA execution, and batch review |
| Model Performance | Standalone and retained metrics, confusion matrices where counts are available, cross-hospital comparisons, ROC and precision–recall, loss and validation plots |

The Vue 3, Vite, TypeScript, Tailwind CSS, and ECharts frontend bundles the research results and figures, so its research pages run independently. The FastAPI service performs inference with PyTorch, Torchvision, Pillow, and NumPy. The original experiments are in [research/](research/README.md).

Hospital 1 was used to develop the approach and select cutoffs. The later Hospital 2 evaluation reused the original held-out hospital with fixed configurations. The stain model raised standalone sensitivity from 50.99% to 80.57% with the operating point change. At 20% uncertain-normal referral, 94.04% was the sensitivity within the retained automatic set. Misses went from 20,842 to 8,263 to 2,172. The combined reduction was 89.6%. With the stain classifier and cutoff fixed, referral reduced remaining misses by 73.71%. See [OncoAware_Report.pdf](reports/published/OncoAware_Report.pdf), Tables III and VI–X.

## Repository layout

| Folder | Contents |
| --- | --- |
| [frontend/](frontend/) | Research dashboard, live prediction and model performance interface |
| [backend/](backend/) | FastAPI, model setup and prediction verification |
| [research/](research/README.md) | Original training and evaluation scripts with research dependencies |
| [reports/](reports/README.md) | V4 conference report, academic checks, published research report and proposal |
| [evaluations/](evaluations/patchcamelyon-400/README.md) | External 400-patch evaluation and predictions |

## Start locally

Use **Node.js 22.12+ or 24 LTS** and **Python 3.12 or 3.13**. Run the backend commands from the repository root. A single Uvicorn process can cache each loaded model in memory. The first inference request verifies and loads its checkpoint.

### Windows PowerShell

```powershell
cd 'D:\MS AI FAST\Semester 1\Advanced AI\Project\OncoAware'
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1 torchvision==0.24.1
.\.venv\Scripts\python.exe -m pip install -r backend/requirements-api.txt
Copy-Item backend/.env.example backend/.env
.\.venv\Scripts\python.exe -m backend.download_model
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Open a second PowerShell window and run the frontend from the repository root.

```powershell
cd frontend
Copy-Item .env.example .env.local
npm.cmd ci
npm.cmd run dev -- --host 127.0.0.1
```

### Linux

```bash
cd /path/to/OncoAware
python3 -m venv .venv
.venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1 torchvision==0.24.1
.venv/bin/python -m pip install -r backend/requirements-api.txt
cp backend/.env.example backend/.env
.venv/bin/python -m backend.download_model
.venv/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Open a second terminal and run the frontend from the repository root.

```bash
cd frontend
cp .env.example .env.local
npm ci
npm run dev -- --host 127.0.0.1
```

Open [OncoAware](http://127.0.0.1:5173) or [API documentation](http://127.0.0.1:8000/docs). Set `VITE_API_BASE_URL` in `frontend/.env.local` to match your backend. Reload Vite after changing this setting. Copy the example environment files on first setup and preserve settings on later starts.

For CUDA acceleration, install a compatible PyTorch and Torchvision wheel pair. For older supported cards, the PyTorch 2.9.1 CUDA 12.6 build uses `https://download.pytorch.org/whl/cu126`; choose the wheel that includes the card's architecture and works with the installed driver. The service tries CUDA, checks it with a warm-up pass, and falls back to CPU if the runtime cannot execute the model. Set `ONCOAWARE_DEVICE=cpu` to force CPU. The verified local setup used the CPU wheels. [PyTorch installation matrix](https://pytorch.org/get-started/previous-versions/)

## Model release and inference

`python -m backend.download_model` verifies and installs the stain model from [model-v1.0.0](https://github.com/zahir9048/OncoAware/releases/tag/model-v1.0.0) and the original and fine-tuned models from [research-checkpoints-v1.0.0](https://github.com/zahir9048/OncoAware/releases/tag/research-checkpoints-v1.0.0). It also verifies the research inference metadata, checksum list, MC evaluation JSON and FastAPI guide. Rerun the command to check an existing installation. The default directory is `backend/models/` and can be configured with `ONCOAWARE_MODEL_DIR`. Set checkpoint path overrides in `backend/.env` if you keep a published checkpoint elsewhere.

| Model and mode | Balanced-accuracy cutoff | Sensitivity-focused cutoff |
| --- | ---: | ---: |
| Original ResNet-18 | 0.6782180070877075 | 0.3914440870285034 |
| Stain-augmented ResNet-18 | 0.7421525716781616 | 0.26306238770484924 |
| Fine-tuned, deterministic | 0.5043831467628479 | 0.20456740260124207 |
| Fine-tuned, MC dropout | 0.5232382188240687 | 0.20686939309040706 |

The models use unresized 96 × 96 images converted to RGB, Torchvision ToTensor, ImageNet channel normalization, and the class-1 softmax score. Scores are uncalibrated. The two fine-tuned modes share one loaded checkpoint. Deterministic mode disables dropout. MC dropout reuses evaluation-mode backbone features across 30 independent head masks and returns mean probability, population standard deviation, predictive entropy, mutual information, and distance to the selected cutoff. Live MC requests use fresh masks. The comparison screen evaluates one uploaded patch across all four modes under the selected objective.

PNG, JPEG and WebP uploads may be up to 1 MiB each. Batch accepts 2–32 patches. Uploaded content is processed in the request and the app stores no image files. Use the included benchmark examples or other authorized research images. The two included CC0 patches are from the Hospital 2 test split of the [CAMELYON17-WILDS public mirror](https://huggingface.co/datasets/wltjr1007/Camelyon17-WILDS). Their IDs and labels are in `frontend/public/samples/index.json`. The release check demonstrates functional correctness on the two patches and reports their model scores.

For batch referral, the target quota is the floor of the batch size multiplied by the selected fraction. General uncertainty, uncertain-normal, and the random comparator share the cap of eligible predicted-normal patches, following the extended experiment. Equal distances use upload order. The hybrid allocates 70% of the slots, rounded down, to predicted-normal patches and the remainder to predicted-tumor patches. Empty eligible groups can leave slots unfilled. The live random policy uses one reproducible seed per batch. Historical random results average 200 seeds.

### API routes

| Route | Behavior |
| --- | --- |
| `GET /health` | Service status, device, and loaded models |
| `GET /models` | Model availability, thresholds, and upload limits |
| `POST /predict` | Multipart `file`, optional `model`, `objective`, and reproducible `mc_seed` |
| `POST /predict/compare` | One multipart `file`, optional `objective`, and per-mode results |
| `POST /predict/batch` | Repeated multipart `files`, optional `model`, `objective`, `budget`, `policy`, referral `seed`, and `mc_seed` |
| `GET /metrics` | Report-backed historical results |

Accepted model IDs are `stain`, `original`, `dropout_off`, and `dropout`. Objective IDs are `balanced_accuracy` and `sensitivity_focused`. Batch budgets are 0, 5, 10, and 20. Batch policy IDs are `general`, `uncertain_normal`, `random_normal`, and `hybrid`.

## Research data and missing artifacts

`frontend/src/data/research.json` records report results and their sources. The per-hospital training and ID-validation counts come from [Extended Data Table 1](https://doi.org/10.1038/s41591-024-02838-6). The OOD hospital IDs follow the OncoAware report and the official WILDS split. The full 40-row Hospital 2 fallback is transcribed from Tables VII–X. Table III supplies standalone counts, and retained uncertain-normal counts can be derived exactly from the baseline because that policy refers only predicted-normal patches. Some Hospital 1 results and general-uncertainty confusion counts require the original outputs. Rows and metrics with absent inputs are displayed as unavailable. Hospital 2 ROC and precision–recall figures, training history, and the confident-miss examples are original images embedded in the report. Any displayed historical referral results are simulations.

The following paths were absent from the local research checkout. The path `runs/resnet18-mc-dropout/` is the app's suggested location. Set `--dropout-run` to the original name for imports. The release installer supplies the checkpoints and metadata used for live inference.

| Expected path | Format and purpose |
| --- | --- |
| `runs/resnet18-stain-hospital1/hospital1_comparison.json` | JSON from `compare_stain_on_hospital1.py`, exact Hospital 1 confusion counts and scores |
| `runs/resnet18-stain-hospital1/hospital1_referral_comparison/results.json` | JSON from `compare_model_referrals_hospital1.py`, all Hospital 1 budget/policy outcomes and random trial summaries |
| `runs/resnet18-stain-hospital1/hospital2_classification/results.json` | JSON from `evaluate_hospital2_classification.py`, four frozen operating points |
| `runs/resnet18-stain-hospital1/hospital2_classification/frozen_evaluation_manifest.json` | JSON with cutoff values, checkpoint hashes, and input paths for reproducibility |
| `runs/resnet18-stain-hospital1/hospital2_referral_comparison/results.json` | JSON from `compare_model_referrals_hospital2.py`, exact retained counts and individual random trials |
| `runs/resnet18-stain-hospital1/hospital1_stain_predictions.npz` | NumPy archive with `patch_id` and `tumor_probability` |
| `runs/resnet18-stain-hospital1/hospital1_original_predictions.npz` | Optional export of preserved Hospital 1 original scores with the same two keys. The original comparison script does not save this export by default. |
| `runs/resnet18-stain-hospital1/hospital2_classification/hospital2_stain_predictions.npz` | NumPy archive with `patch_id` and `tumor_probability` |
| `runs/resnet18-20261209-004502/evaluation/test_predictions.npz` | NumPy archive with `patch_id`, `tumor_probability`, and `predicted_tumor` |
| `runs/resnet18-20261209-004502/evaluation/threshold_frozen.json`, `test_results.json`, `referral_10pct_results.json`, and `hospital1_threshold_entropy/results.json` | Original evaluation and validation JSON for research reproducibility |
| `runs/resnet18-20261209-004502/evaluation/hybrid_validation_10pct_results.json` and `hybrid_70_30_heldout_10pct_exploratory.json` | Original hybrid JSON for Hospital 1 and exploratory Hospital 2 |
| `runs/resnet18-mc-dropout/hospital1_mc_dropout_comparison.json` | JSON with `modes`, the MC cutoff records, and `dropout_checkpoint_sha256`. The release includes a verified copy used for cross-checking the published inference metadata. |
| `runs/resnet18-mc-dropout/hospital1_mc_dropout_predictions.npz` | NumPy archive with `patch_id`, `dropout_disabled_probability`, `stochastic_probabilities`, `mc_mean_probability`, `mc_std`, `mc_entropy`, and `mc_mutual_information` |
| `runs/resnet18-20261209-004502/checkpoints/best.pt` | Original weights-only-loadable research checkpoint with a `model` state dictionary. The exact checkpoint is available in the research release. |
| `runs/resnet18-mc-dropout/checkpoints/best.pt` | Fine-tuned checkpoint with `model` (sequential dropout head) and `dropout_rate=0.30`. The exact checkpoint is available in the research release. |
| `runs/resnet18-stain-hospital1/checkpoints/best.pt` | Full training checkpoint for original experiment reproduction. Live stain inference uses the verified release export. |
| `training.log` in each of the original, stain, and dropout run folders | Original `train.py` console logs. Preserve the final mean loss and ID validation balanced accuracy lines for every completed epoch. |
| `dataset/camelyon17_v1.0/metadata.csv` | Official benchmark CSV with original index, `center`, and `tumor` for aligning curve scores and labels |
| `report_results/Hospital2_Confident_False_Negatives.csv` and matching PNG/PDF | Case table and figures from `build_confident_false_negatives.py`. The script's output directory is configurable and the report figure already ships with the app. |

To import the files you have, restore them under their relative paths and run from the repository root:

```bash
python -m backend.import_research
# For a dropout run saved under a different name:
python -m backend.import_research --dropout-run runs/your-dropout-run
```

Use the virtual environment's Python executable where needed. Add `--root` to read artifacts elsewhere. The importer writes `frontend/src/data/imported.json`, which supplements report data with exact saved results. ROC and precision–recall arrays come from aligned NPZ scores and benchmark labels. The frontend uses up to 1,800 genuine threshold points per curve for plotting. The source files stay intact. Restart the frontend or rebuild its production bundle after importing.

### Handoff for the home PC Codex agent

1. Locate the original files listed above and record their actual relative paths. Confirm that the Hospital 2 JSON, manifest and checkpoints correspond to the frozen study. Use existing outputs and leave checkpoints and experiments intact.
2. Collect the files into a release archive that preserves `runs/…` and other relative paths. Include a manifest with the source run names, SHA-256 hashes, dataset version, and any outputs still missing. Include only redistributable research materials. Avoid uploading the full dataset or any private patient data.
3. Upload the archive and manifest as assets in a dedicated GitHub release in this repository. Keep the existing stain-model release intact. Use the release visibility for the repository and credentials you intend to use. Preserve checkpoints as release assets and leave `runs/` ignored in Git.
4. Download the approved release archive on this machine, verify its manifest, restore the paths and run the importer. Publish the regenerated `imported.json` with the frontend only when the scores, labels and resulting curves are approved for sharing. The generated data is ignored by default.

## Frontend build and Vercel

From `frontend/`, run `npm ci` and `npm run build`. Vite builds to `dist/`. The frontend can be served by any SPA-capable static host.

When ready to deploy on Vercel, import the repository, use `frontend` as the root directory, select Vite, and use `npm run build` with output `dist`. `vercel.json` handles direct navigation to nested routes. For live inference, configure `VITE_API_BASE_URL` to the independently hosted HTTPS FastAPI URL, set `ONCOAWARE_CORS_ORIGINS` to the exact Vercel frontend origin on that backend, and rebuild the frontend. Research pages work without the API URL. [Vercel Vite configuration](https://vercel.com/docs/frameworks/frontend/vite)

## Verification

From the project root with the backend running:

```bash
python -m backend.verify_release
```

This check verifies the release hashes, reproduces two CPU reference scores with a separately loaded ResNet-18 and the release preprocessing, and compares API predictions at both frozen thresholds. It exercises damaged, oversized, and wrong-size images, unavailable models, and all four live batch policies.

On the local Windows CPU build the normal example scored 0.11613032 for tumor and the tumor example scored 0.84397817. Both labels matched the benchmark at both thresholds. CPU checks also reproduced original and fine-tuned deterministic and seeded MC scores, full-precision thresholds, and the MC uncertainty statistics directly from the published checkpoints. This local verification ran on CPU.

## External 400-patch evaluation

The local PatchCamelyon evaluation reports accuracy, precision, sensitivity, specificity, F1, balanced accuracy, confusion counts and CPU timings for all four modes at both cutoffs. The test used 200 tumor and 200 non-tumor patches with zero referral. See the [external evaluation report](evaluations/patchcamelyon-400/README.md) and [per-patch results](evaluations/patchcamelyon-400/predictions.csv).

Use the existing sample folder with its original patch files and decoded-image hashes to reproduce the evaluation.

```bash
python -m backend.evaluate_external --sample /path/to/preserved-batch_eval --output /path/to/new-results
```

## Research documents and code

- [Latest conference report (v4)](reports/v4/OncoAware_Conference_Report.pdf) and [editable Word version](reports/v4/OncoAware_Conference_Report.docx)
- [Academic report](reports/v4/checks/Academic_Report.pdf), [Turnitin report](reports/v4/checks/Turnitin_Report.pdf), and [plagiarism report](reports/v4/checks/Plagiarism_Report.pdf)
- [Published research report](reports/published/OncoAware_Report.pdf) and [research proposal](reports/proposal/CAMELYON17_WILDS_Research_Proposal_Revised.pdf)
- [Original research scripts and setup](research/README.md)

The model release assets provide checkpoint weights, inference metadata, and supporting verification files. GitHub's automatic source archives contain the repository files at each release tag. [GitHub release documentation](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases)
