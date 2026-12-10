# Авторазметчик покраснений / эритемы

> Часть репозитория [CVAT Skin Auto-Annotators](../README.md). Проект пор: [`pores/README.md`](../pores/README.md).

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg)](https://pytorch.org/)
[![YOLO11](https://img.shields.io/badge/Ultralytics-YOLO11-00FFFF.svg)](https://docs.ultralytics.com/)
[![CVAT](https://img.shields.io/badge/Integration-CVAT%20SDK-black.svg)](https://www.cvat.ai/)
[![mAP50](https://img.shields.io/badge/Mask%20mAP50-94.2%25-brightgreen.svg)]()
[![License](https://img.shields.io/badge/License-MIT-green.svg)](../LICENSE)

End-to-end пайплайн для автоматической инстанс-сегментации **эритемы, розацеа и кожных воспалений лица** на **YOLO11-seg** с интеграцией в **CVAT**.

---

## Ключевое

* **Чистая нейросетевая сегментация:** вместо хрупких цветовых порогов (например, канал `a*`, LAB-колориметрия) — глубокие признаки, устойчивые к разным фототипам (шкала Фицпатрика), освещению и профильным ракурсам.
* **Высокая точность:** **94.2% Mask mAP@50** и **90.5% Recall** на проверенной валидационной выборке клинических дерматологических снимков.
* **Защита губ:** MediaPipe Face Mesh динамически исключает кайму губ, убирая ложные срабатывания на естественном красном пигменте.
* **Интеграция с CVAT:** нативные RLE-маски заливаются в удалённый CVAT через `cvat-sdk`, ручные ground-truth кадры не затрагиваются.
* **Оптимизация под железо:** FP16 Tensor Cores и RAM-кэширование для быстрой сходимости на потребительских GPU (GTX 1060 / RTX 30–40) и в Google Colab (Tesla T4).

---

## Метрики и валидация

Оценка на отложенной клинической выборке ($N = 226$ изображений лиц, $461$ ground-truth очаг) после 80 эпох transfer learning:

| Метрика | Значение | Описание |
| :--- | :--- | :--- |
| **Mask mAP@50** | **94.2%** | Средняя точность масок при IoU 0.50 |
| **Mask mAP@50-95** | **63.0%** | Строгая точность контуров при IoU 0.50–0.95 |
| **Mask Precision** | **89.6%** | Достоверность предсказанных пикселей эритемы |
| **Mask Recall** | **90.5%** | Полнота покрытия клинических очагов |
| **Box mAP@50** | **94.0%** | Точность локализации bounding box очагов |

---

## Структура репозитория

```
cvat-redness-annotator/
├── redness/
│   ├── README.md                 # Этот документ
│   └── model_report/             # Отчёт по качеству и бенчмаркам
├── pores/
│   ├── README.md                 # Авторазметчик пор
│   ├── WEIGHTS.md                # Чек-суммы весов (веса передаются отдельно)
│   └── reports/                  # Честные метрики / отчёты оценки
├── .env.example                  # Шаблон для CVAT-кредов и конфигурации
├── .gitignore                    # Строгое исключение закрытых данных и весов
├── requirements.txt              # Основные зависимости
├── README.md                     # Обзор репозитория (оба проекта)
├── infer.py                      # Инференс покраснений + защита губ
├── upload_to_cvat.py             # Загрузка покраснений в CVAT
├── train.py                      # Обучение YOLO11s-seg для покраснений
├── prepare_dataset.py            # Подготовка датасета покраснений
├── configs/
│   └── data_example.yaml         # Пример формата YOLO-датасета
└── notebooks/
    └── train_colab.ipynb         # Ноутбук для обучения в Google Colab (Tesla T4)
```

---

## Быстрый старт

### 1. Установка

> Все команды ниже выполняются из корня репозитория.

Склонируйте репозиторий и создайте виртуальное окружение:

```bash
git clone https://github.com/ArtSky64/cvat-redness-annotator.git
cd cvat-redness-annotator

python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Настройка окружения

Скопируйте `.env.example` в `.env` и заполните удалённые CVAT-креды (файл исключён из Git):

```bash
cp .env.example .env
```

Отредактируйте `.env`:

```env
CVAT_URL=https://your-cvat-server.com
CVAT_USERNAME=your_username
CVAT_PASSWORD=your_password
```

---

## Инференс

Запуск на изображении или папке изображений. На выходе — нативные CVAT RLE-маски с защитой контура губ:

```bash
python infer.py \
    --weights weights/best.pt \
    --source path/to/images/ \
    --output-json predictions.json \
    --conf 0.25 \
    --imgsz 640 \
    --device 0 \
    --save-vis outputs/visualizations/
```

### Аргументы CLI:
* `--weights`: путь к чекпоинту YOLO11-seg (`.pt`).
* `--source`: файл изображения или папка с кадрами.
* `--output-json`: JSON с CVAT RLE-предсказаниями.
* `--conf`: порог уверенности (по умолчанию `0.25`).
* `--exclude-lips`: включить подавление контура губ через MediaPipe (по умолчанию `True`).
* `--save-vis`: (опционально) папка для визуализаций с подсвеченными контурами.

---

## Загрузка в CVAT

Заливка предсказанных масок прямо в существующий Job с сохранением ручных ground-truth кадров:

```bash
python upload_to_cvat.py \
    --job-id 234 \
    --predictions predictions.json \
    --manual-frames "1,5,6,7"
```

Скрипт:
1. Подключается к CVAT по кредам из `.env` или флагам.
2. Получает метки Job и находит `redness_rash`.
3. Сохраняет все ручные кадры из `--manual-frames`.
4. Заливает нейросетевые маски, не меняя стадии и статусы workflow.

---

## Обучение

Обучение или дообучение YOLO11s-seg на своём датасете:

```bash
python train.py \
    --data configs/data.yaml \
    --model yolo11s-seg.pt \
    --epochs 80 \
    --batch 16 \
    --imgsz 640 \
    --cache ram \
    --device 0
```

### Обучение в Google Colab:
Готовый self-contained ноутбук: [`notebooks/train_colab.ipynb`](../notebooks/train_colab.ipynb). Поддерживает запуск в один клик с RAM-кэшированием на Tesla T4 и чекпоинтами в Google Drive.

---

## Конфиденциальность и данные

* **Закрытые данные:** клинические датасеты и данные проекта, использованные для обучения production-весов, конфиденциальны и **не включены** в публичный репозиторий.
* **Формат данных:** для обучения на своих данных используйте стандартную раскладку YOLO segmentation:
  ```
  dataset/
  ├── images/
  │   ├── train/
  │   └── val/
  └── labels/
      ├── train/
      └── val/
  ```
  Метки — нормализованные полигоны: `<class-id> <x1> <y1> <x2> <y2> ... <xn> <yn>`.

---

## Лицензия

Проект распространяется по лицензии MIT — см. [LICENSE](../LICENSE).
