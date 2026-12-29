# OncoAware external PatchCamelyon evaluation

The three published checkpoints were evaluated in four inference modes on the same 400 public 96 × 96 JPEG patches as the earlier local external check. The sample includes 200 tumor-positive and 200 tumor-negative labels from 117 source slides. PatchCamelyon center-region labels were verified against the benchmark metadata. The two original demonstrations and duplicate slide coordinates were excluded. [PatchCamelyon benchmark](https://github.com/basveeling/pcam) · [Public mirror](https://huggingface.co/datasets/KE9037/PatchCamelyon)

Each mode used its two full-precision published thresholds. With a zero referral budget, all 400 patches contributed to each confusion matrix. Accuracy and balanced accuracy are equal because the labels are evenly split. The MC seed was 2026 plus the zero-based batch index. Both objectives used the same patch order and seed sequence. MC inference averaged 30 stochastic head passes on shared evaluation-mode backbone features. [Research checkpoint release](https://github.com/zahir9048/OncoAware/releases/tag/research-checkpoints-v1.0.0) · [Stain checkpoint release](https://github.com/zahir9048/OncoAware/releases/tag/model-v1.0.0)

| Checkpoint and mode | Cutoff objective | Full-precision cutoff | Correct | Accuracy | Precision | Sensitivity | Specificity | F1 | Balanced accuracy | TN | FP | FN | TP | Mean ms per batch | Mean ms per patch |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original ResNet-18 | Balanced-accuracy | 0.6782180070877075 | 224 / 400 | 56.00% | 81.58% | 15.50% | 96.50% | 26.05% | 56.00% | 193 | 7 | 169 | 31 | 108.11 | 4.32 |
| Original ResNet-18 | Sensitivity-focused | 0.3914440870285034 | 227 / 400 | 56.75% | 75.47% | 20.00% | 93.50% | 31.62% | 56.75% | 187 | 13 | 160 | 40 | 105.66 | 4.23 |
| Stain-augmented ResNet-18 | Balanced-accuracy | 0.7421525716781616 | 251 / 400 | 62.75% | 81.48% | 33.00% | 92.50% | 46.98% | 62.75% | 185 | 15 | 134 | 66 | 99.62 | 3.98 |
| Stain-augmented ResNet-18 | Sensitivity-focused | 0.26306238770484924 | 255 / 400 | 63.75% | 72.73% | 44.00% | 83.50% | 54.83% | 63.75% | 167 | 33 | 112 | 88 | 99.58 | 3.98 |
| Fine-tuned, deterministic | Balanced-accuracy | 0.5043831467628479 | 231 / 400 | 57.75% | 75.41% | 23.00% | 92.50% | 35.25% | 57.75% | 185 | 15 | 154 | 46 | 106.44 | 4.26 |
| Fine-tuned, deterministic | Sensitivity-focused | 0.20456740260124207 | 229 / 400 | 57.25% | 69.86% | 25.50% | 89.00% | 37.36% | 57.25% | 178 | 22 | 149 | 51 | 118.76 | 4.75 |
| Fine-tuned, MC dropout | Balanced-accuracy | 0.5232382188240687 | 231 / 400 | 57.75% | 75.41% | 23.00% | 92.50% | 35.25% | 57.75% | 185 | 15 | 154 | 46 | 172.19 | 6.89 |
| Fine-tuned, MC dropout | Sensitivity-focused | 0.20686939309040706 | 229 / 400 | 57.25% | 69.86% | 25.50% | 89.00% | 37.36% | 57.25% | 178 | 22 | 149 | 51 | 161.21 | 6.45 |

The stain model at the sensitivity-focused cutoff detected 88 of the 200 tumor patches and had the highest accuracy and F1 in this sample. The fine-tuned modes produced identical confusion counts at each objective. At the sensitivity-focused cutoffs two patch decisions changed between those modes.

Times are for batch-size-25 CPU inference through FastAPI on an Intel Core i7-1065G7 with four Torch intra-op threads after one warm-up batch per mode. They exclude image decoding, checkpoint loading, HTTP overhead, and metric formatting. Per-patch time divides total measured batch inference time by 400.

## Files

- [Per-patch predictions and uncertainty](predictions.csv)
- [Metrics, full confusion counts and times](summary.json)
- [Sample selection method](sample_method.json)

To reproduce, start FastAPI and point the evaluator at the existing folder containing `sample.json`, `images_verified.json` and the `images/` files. It validates decoded image hashes before inference. The research dashboard continues to show the original published metrics.
