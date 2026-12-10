# Авторазметчик пор / текстуры кожи

Семантическая сегментация `pores_texture` — зон видимой текстуры кожи (лоб, нос, внутренние щёки, подбородок). **Не отдельных пор.**

Часть репозитория [CVAT Skin Auto-Annotators](../README.md). Проект покраснений: [`redness/README.md`](../redness/README.md).

## Задача

- Класс: `pores_texture` (один класс).
- Положительное: области, где видна текстура пор.
- Отрицательное: волосы, брови, глаза, губы, борода/усы, родинки, очки, фон, гладкая кожа/тональник.
- Нос, щёки и лоб держим отдельными зонами, если между ними чистая кожа.

## Данные

| Источник | Кадры | Использование |
|---|---|---|
| CVAT Job 547 (исходная разметка проекта) | 299 | 208 train / 42 val / 49 фиксированный тест |
| CVAT Job 546 (50 дополнительных кадров) | 50 (48 с масками + 2 негатива) | добавлены в train |
| **Итого train** | **258** | |

Тест из 49 кадров фиксирован: Job 547, кадры 501–599, каждый второй, кадр 568 исключён. Он не участвовал в обучении — это честный held-out.

## Модели

| Модель | Архитектура | Train / infer | Dice | IoU | Размер |
|---|---|---|---|---|---|
| `pores_combined_ft_resnet34_640.pt` | U-Net + ResNet34 | 640 / 768 | 0.8027 | 0.6763 | 97.9 МБ |
| `pores_combined_ft_unetpp_r34_640.pt` | UNet++ + ResNet34 | 640 / 768 | **0.8291** | **0.7110** | 104.5 МБ |
| `pores_combined_ft_segformer_b1_640.pt` | SegFormer + MiT-B1 | 640 / 768 | 0.8188 | 0.6981 | 54.8 МБ |
| **Ансамбль** (0.34 / 0.33 / 0.33) | | 768 + TTA | **0.8450** | **0.7346** | ~257 МБ |

Ансамбль: precision `0.8647`, recall `0.8369`, порог `0.28`, anatomy-маска MediaPipe включена.

> Тест на 49 кадрах размечен вручную и зафиксирован. Не сравнивать со старым числом `0.8973` у v2 — те кадры были в train у v2.

## Рецепт обучения

- Композитный лосс: `0.4·BCE + 0.4·Dice + 0.2·Focal` (`γ=2`).
- AdamW, `lr=3e-4` (fine-tune `1e-4`), дифференциальный LR энкодера `0.4×`, `weight_decay=5e-4`.
- `batch=2 × accum=4`, кропы 640, валидация 768 + горизонтальный flip TTA.
- Аугментации: флипы, цвет/яркость/контраст, шум/блюр, cutout-окклюдеры (очки, чёлка, рука, микрофон).
- 25 эпох с нуля; 15 эпох fine-tune на combined-наборе.
- Локально: GTX 1060 6 ГБ (FP32). Целевое железо компании: 3× RTX A4000 (ансамбль по мощности проходит).

## Веса

Веса **не в публичном репозитории** (закрытые данные). Передаются архивом `pores_weights_release.zip`.

Имена, размеры и SHA-256: [`WEIGHTS.md`](WEIGHTS.md).

Ожидаемая раскладка после распаковки:

```
pores/weights/
├── pores_combined_ft_resnet34_640.pt
├── pores_combined_ft_unetpp_r34_640.pt
└── pores_combined_ft_segformer_b1_640.pt
```

## Инференс и заливка в CVAT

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

- `--dry-run` — инференс + превью, без записи в CVAT.
- `--max-frames 50` — ограничить пачку.
- `--preserve-frames` — кадры, которые должны остаться пустыми.
- Уже размеченные кадры по умолчанию пропускаются; `--overwrite` заменяет их.

Для быстрой пачки — одна модель:

```bash
python upload_pores_to_cvat.py \
  --job-id 546 \
  --checkpoints pores/weights/pores_combined_ft_unetpp_r34_640.pt \
  --infer-size 768 --thr 0.25
```

## Оценка

```bash
python eval_pores.py \
  --data-dir dataset_pores_547_test \
  --checkpoints pores/weights/pores_combined_ft_resnet34_640.pt \
                pores/weights/pores_combined_ft_unetpp_r34_640.pt \
                pores/weights/pores_combined_ft_segformer_b1_640.pt \
  --infer-size 768 \
  --out-json pores/reports/eval_test_combined_ensemble.json
```

В `reports/` лежат честные метрики и история экспериментов.

## Заметки

- MediaPipe Face Mesh вырезает губы, глаза, брови и всё вне овала лица. Борода/усы жёстко не закодированы — модель научилась их игнорировать по разметке. Для плотной бороды лучше добавить негативы или hard-фильтр.
- Публичные датасеты пор (точки Roboflow, CC0-полигоны, макрокадры щёк) **не улучшили** тест на полнофейсовых зонах. Active learning на данных проекта улучшил: `0.8333 → 0.8450` Dice после 50 дополнительных кадров Job 546.
