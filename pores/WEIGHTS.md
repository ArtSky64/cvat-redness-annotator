# Pores weights

Weights are **not** stored in this public repository: they were trained on proprietary client data. The archive `pores_weights_release.zip` contains the three checkpoints below.

| File | Size (bytes) | SHA-256 | Test Dice | Test IoU |
|---|---|---|---|---|
| `pores_combined_ft_resnet34_640.pt` | 97,925,852 | `84fe02af40b61d1b0742b0fabf63161362f72b4f24a1d78b28d2044eafdbfb99` | 0.8027 | 0.6763 |
| `pores_combined_ft_unetpp_r34_640.pt` | 104,532,424 | `2ea37d1dd7bbba34cd6fcce0a82bbfe1b6d889291aa3d48ccee1877d6ea097a3` | 0.8291 | 0.7110 |
| `pores_combined_ft_segformer_b1_640.pt` | 54,788,510 | `848b98cfdd99af6499ea523083906a2efbc3d3885cc2b8ca427d5c2d8aeb9168` | 0.8188 | 0.6981 |

Ensemble (weights `0.34 / 0.33 / 0.33`, threshold `0.28`): **Dice 0.8450 / IoU 0.7346** on the fixed 49-frame held-out test.

## Verify

```bash
sha256sum -c SHA256SUMS.txt
```

## Use

```bash
python upload_pores_to_cvat.py \
  --job-id 546 \
  --checkpoints pores/weights/pores_combined_ft_resnet34_640.pt \
                pores/weights/pores_combined_ft_unetpp_r34_640.pt \
                pores/weights/pores_combined_ft_segformer_b1_640.pt \
  --weights 0.34 0.33 0.33 \
  --infer-size 768 --thr 0.28
```

## Data / license

Trained on proprietary company CVAT data. Do not redistribute without permission. The code is MIT; the weights are provided for internal use by the client.
