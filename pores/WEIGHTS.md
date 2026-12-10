# Веса моделей пор

Веса **не хранятся** в публичном репозитории: они обучены на закрытых данных проекта. Архив `pores_weights_release.zip` содержит три чекпоинта ниже.

| Файл | Размер (байт) | SHA-256 | Dice на тесте | IoU на тесте |
|---|---|---|---|---|
| `pores_combined_ft_resnet34_640.pt` | 97 925 852 | `84fe02af40b61d1b0742b0fabf63161362f72b4f24a1d78b28d2044eafdbfb99` | 0.8027 | 0.6763 |
| `pores_combined_ft_unetpp_r34_640.pt` | 104 532 424 | `2ea37d1dd7bbba34cd6fcce0a82bbfe1b6d889291aa3d48ccee1877d6ea097a3` | 0.8291 | 0.7110 |
| `pores_combined_ft_segformer_b1_640.pt` | 54 788 510 | `848b98cfdd99af6499ea523083906a2efbc3d3885cc2b8ca427d5c2d8aeb9168` | 0.8188 | 0.6981 |

Ансамбль (веса `0.34 / 0.33 / 0.33`, порог `0.28`): **Dice 0.8450 / IoU 0.7346** на фиксированном тесте из 49 кадров.

## Проверка

```bash
sha256sum -c SHA256SUMS.txt
```

## Использование

```bash
python upload_pores_to_cvat.py \
  --job-id 546 \
  --checkpoints pores/weights/pores_combined_ft_resnet34_640.pt \
                pores/weights/pores_combined_ft_unetpp_r34_640.pt \
                pores/weights/pores_combined_ft_segformer_b1_640.pt \
  --weights 0.34 0.33 0.33 \
  --infer-size 768 --thr 0.28
```

## Данные / лицензия

Обучены на закрытых данных проекта. Не распространять без разрешения. Код — MIT; веса предоставляются для внутреннего использования в проекте.
