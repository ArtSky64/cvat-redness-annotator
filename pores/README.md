# Pores / Skin-Texture Auto-Annotator

Semantic segmentation of `pores_texture` — zones of visible skin texture (forehead, nose, inner cheeks, chin). **Not individual pores.**

Part of the [CVAT Skin Auto-Annotators](../README.md) repository. Redness project: [`redness/README.md`](../redness/README.md).

## Task

- Label: `pores_texture` (single class).
- Positive: areas where pore texture is visible.
- Negative: hair, eyebrows, eyes, lips, beard/mustache, moles, glasses, background, smooth/makeup areas.
- Keep nose, cheeks and forehead as separate zones when they are separated by clean skin.

## Data

| Source | Frames | Use |
|---|---|---|
| CVAT Job 547 (Egor's labels + user's corrections) | 299 | 208 train / 42 val / 49 fixed test |
| CVAT Job 546 (50 user-corrected frames) | 50 (48 masks + 2 negatives) | added to train |
| **Total train** | **258** | |

The 49-frame test set is fixed: Job 547 frames 501–599, every 2nd, frame 568 excluded. It was never used for training, so it is an honest held-out set.

## Models

| Model | Arch | Train / infer | Dice | IoU | Size |
|---|---|---|---|---|---|
| `pores_combined_ft_resnet34_640.pt` | U-Net + ResNet34 | 640 / 768 | 0.8027 | 0.6763 | 97.9 MB |
| `pores_combined_ft_unetpp_r34_640.pt` | UNet++ + ResNet34 | 640 / 768 | **0.8291** | **0.7110** | 104.5 MB |
| `pores_combined_ft_segformer_b1_640.pt` | SegFormer + MiT-B1 | 640 / 768 | 0.8188 | 0.6981 | 54.8 MB |
| **Ensemble** (0.34 / 0.33 / 0.33) | | 768 + TTA | **0.8450** | **0.7346** | ~257 MB |

Ensemble: precision `0.8647`, recall `0.8369`, threshold `0.28`, MediaPipe anatomy mask on.

> The 49-frame test is user-labelled and fixed. Do not compare with the old `0.8973` v2 number — those frames were in the v2 training split.

## Training recipe

- Composite loss: `0.4·BCE + 0.4·Dice + 0.2·Focal` (`γ=2`).
- AdamW, `lr=3e-4` (fine-tune `1e-4`), differential encoder LR `0.4×`, `weight_decay=5e-4`.
- `batch=2 × accum=4`, 640 random crops, 768 validation + horizontal-flip TTA.
- Augmentations: flips, colour/brightness/contrast, noise/blur, cutout occluders (glasses, bangs, hand, microphone).
- 25 epochs from scratch; 15 epochs fine-tune on the combined set.
- Local GPU: GTX 1060 6 GB (FP32). Company target: 3× RTX A4000 (ensemble is affordable).

## Weights

Weights are **not** in this public repository (proprietary data). They are delivered as `pores_weights_release.zip`.

Filenames, sizes and SHA-256: [`WEIGHTS.md`](WEIGHTS.md).

Expected layout after unpacking:

```
pores/weights/
├── pores_combined_ft_resnet34_640.pt
├── pores_combined_ft_unetpp_r34_640.pt
└── pores_combined_ft_segformer_b1_640.pt
```

## Inference + CVAT upload

```bash
python upload_pores_to_cvat.py \
  --job-id 546 \
  --checkpoints \
    pores/weights/pores_combined_ft_resnet34_640.pt \
    pores/weights/pores_combined_ft_unetpp_r34_640.pt \
    pores/weights/pores_combined_ft_segformer_b1_640.pt \
  --weights 0.34 0.33 0.33 \
  --infer-size 768 \
  --thr 0.28 \
  --preserve-frames 38,47
```

- `--dry-run` — inference + previews, no CVAT writes.
- `--max-frames 50` — limit the batch.
- `--preserve-frames` — frames that must stay empty.
- Existing annotations are skipped by default; `--overwrite` replaces them.

For fast batches use a single model:

```bash
python upload_pores_to_cvat.py \
  --job-id 546 \
  --checkpoints pores/weights/pores_combined_ft_unetpp_r34_640.pt \
  --infer-size 768 --thr 0.25
```

## Evaluation

```bash
python eval_pores.py \
  --data-dir dataset_pores_547_test \
  --checkpoints pores/weights/pores_combined_ft_resnet34_640.pt \
                pores/weights/pores_combined_ft_unetpp_r34_640.pt \
                pores/weights/pores_combined_ft_segformer_b1_640.pt \
  --infer-size 768 \
  --out-json pores/reports/eval_test_combined_ensemble.json
```

`reports/` contains the honest metrics and experiment history.

## Notes

- MediaPipe Face Mesh excludes lips, eyes, eyebrows and everything outside the face oval. Beard/mustache is not hard-coded; the model learned to ignore it from labels. For dense beards, add negatives or a hard beard filter.
- Public pore datasets (Roboflow points, CC0 pore polygons, macro cheek crops) did **not** improve the full-face zone test. The active-learning loop with company CVAT data did: `0.8333 → 0.8450` Dice after 50 corrected Job 546 frames.
