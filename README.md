# CVAT Skin Auto-Annotators

Two deep-learning auto-annotators for facial skin analysis, integrated with [CVAT](https://www.cvat.ai/) via `cvat-sdk`.

| Project | Task | Model | Honest metric |
|---|---|---|---|
| [Redness / erythema](redness/README.md) | Instance segmentation of redness / rosacea / inflammation | YOLO11s-seg | Mask mAP@50 **94.2%**, Recall **90.5%** (N=226) |
| [Pores / skin texture](pores/README.md) | Semantic segmentation of `pores_texture` zones (forehead, nose, cheeks, chin) | U-Net + UNet++ + SegFormer-B1 ensemble | Dice **0.8450**, IoU **0.7346** (49 held-out frames) |

> The metrics are not directly comparable: redness is instance mAP on dermatology images; pores is dense semantic Dice on texture zones.

## Why two separate pipelines

- **Redness is a colour task.** Haemoglobin produces a clear spectral shift (`Lab a*`), so external dermatology datasets transfer well.
- **Pores are a texture task.** Public pore datasets label individual points or macro cheek crops; they do **not** transfer to full-face texture zones. For pores, the gain comes from the company's own CVAT data and active learning (auto-annotate → human correction → retrain).

## Repository layout

```
.
├── README.md                     # This overview
├── redness/
│   └── README.md                 # Redness project
├── pores/
│   ├── README.md                 # Pores project
│   ├── WEIGHTS.md                # Weight filenames + SHA-256 (weights not in repo)
│   ├── reports/                  # Honest metrics / evaluation JSON
│   └── experiments/              # Training / evaluation run scripts
├── train.py / infer.py / upload_to_cvat.py       # Redness pipeline
├── train_pores.py / infer_pores.py / eval_pores.py / upload_pores_to_cvat.py  # Pores pipeline
├── prepare_dataset.py            # Redness dataset builder
├── configs/                      # Dataset format examples
├── notebooks/                    # Colab training notebook
└── curator_report_package/       # Redness quality & benchmark report
```

## Weights

Weights are **not** stored in this public repository: they were trained on proprietary client data.

- **Pores:** delivered separately as `pores_weights_release.zip`. Filenames, sizes and SHA-256 are in [`pores/WEIGHTS.md`](pores/WEIGHTS.md).
- **Redness:** production YOLO weights are also proprietary and not included.

## Quick start

```bash
git clone https://github.com/ArtSky64/cvat-redness-annotator.git
cd cvat-redness-annotator
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
cp .env.example .env            # fill CVAT_URL / CVAT_USERNAME / CVAT_PASSWORD
```

Then open the sub-project:

- [Redness / erythema](redness/README.md)
- [Pores / skin texture](pores/README.md)

## CVAT integration

Both pipelines upload native RLE masks into an existing CVAT Job through `cvat-sdk`. Existing manual annotations are preserved; already annotated frames are skipped unless `--overwrite` is passed.

## License

MIT — see [LICENSE](LICENSE).
