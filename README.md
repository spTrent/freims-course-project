# Сравнительный анализ влияния ручного и искусственного обогащения данных на качество и устойчивость обучения моделей машинного обучения

Курсовая работа по дисциплине «Фреймворки Python для анализа данных» (МАИ, Институт № 8 «Компьютерные науки и прикладная математика», группа М8О-201БВ-25).

Авторы: Разумов Артем Михайлович, Павлов Кирилл Александрович.
Научный руководитель: Полей-Добронравова Амелия Вадимовна.
Репозиторий: https://github.com/spTrent/freims-course-project

## О чем проект

В работе сравниваются ручное (`H`), синтетическое (`S`) и совместное (`H+S`) обогащение данных. Мы проверяли, как они влияют на качество моделей, разброс метрик на кросс-валидации, устойчивость к шуму и искажениям, а также на время подготовки и обучения.

Эксперименты проведены на двух разных задачах:
1. Website Phishing (UCI #379), табличная бинарная классификация после удаления класса `0` (Suspicious).
2. Drone Dataset (Mendeley `zcsj2g2m4c/4`), детекция объектов одного класса (`0: drone`). Детектор `YOLO26n` обучался с нуля без предобученных весов.

## Что лежит в репозитории

```text
.
├── main.tex                              # Пояснительная записка по ГОСТ 7.32 (XeLaTeX)
├── main.pdf                              # Скомпилированный отчет в PDF
├── README.md                             # Описание проекта, зависимости и анализ до/после
├── docs/
│   ├── codebook.md                       # Codebook разметки Drone Dataset и правила сбора Website Phishing
│   ├── work_log.md                       # Журнал учета работ
│   ├── figures/                          # Скриншоты платформы разметки Сайбокс / Label Studio
│   └── ...                               # Методические материалы курса
├── notebooks/
│   ├── eda_website_phishing.ipynb        # EDA, очистка и без-утечное разбиение Website Phishing
│   ├── eda_drone_dataset.ipynb           # Проверка SHA-256, EDA, очистка и GroupKFold-разбиение Drone Dataset
│   ├── eval_manual_annotations.ipynb     # Анализ IAA (Percentage Agreement, Cohen's Kappa, IoU) и агрегация H
│   ├── synth_website_phishing.ipynb      # Генерация синтетики Website Phishing (TVAE vs SMOTE vs ADASYN)
│   ├── synth_drone_dataset.ipynb         # Генерация синтетики Drone Dataset (80.58% SD 1.5 Inpainting + LCM-LoRA и 19.42% аугментации)
│   ├── eval_synth_website_phishing.ipynb # Валидация табличной синтетики (KS-тест, Манна-Уитни, t-SNE)
│   ├── eval_synth_drone_dataset.ipynb    # Валидация синтетики изображений (Inception v3 FID, t-SNE)
│   ├── train_website_phishing.ipynb      # Обучение LogisticRegression, RandomForest, HistGradientBoosting (6 вариантов)
│   └── train_drone_dataset.ipynb         # Обучение YOLO26n с нуля на Kaggle Tesla T4 (6 основных прогонов + 30 фолдов 5-fold CV)
├── colab/                                # Входной архив, Colab-ноутбук диффузии и выгруженная синтетика
├── kaggle/                               # Входной архив, Kaggle-ноутбук YOLO26n и архив результатов
└── data/
    ├── raw/                              # Исходные датасеты
    ├── processed/                        # Очищенные train/test выборки и графики EDA
    ├── manual/                           # Ручное обогащение H (sources.csv, скрипты сбора, двойная разметка, IAA)
    ├── synthetic/                        # Синтетические данные S, манифесты и отчеты качества
    └── results/                          # Метрики, прогнозы train/test, кривые обучения и графики
```

Обученные веса моделей (`.pt`, `.pkl`) в репозиторий не сохраняем. Вместо них для всех прогонов записаны предсказания на `train` и `test` (`predictions_train.csv`, `predictions_test.csv`) и сводные таблицы метрик.

## Библиотеки и окружение

Этапы EDA, табличной синтетики и классификации, а также оценки FID выполнялись локально на macOS (Apple Silicon M5 Pro, 24 GB RAM) под Python `3.12.13` в `.venv`. Диффузионная генерация 80.58% синтетики изображений выполнена в Google Colab на GPU NVIDIA Tesla T4, а полная серия из 36 обучений `YOLO26n` с нуля выполнена в Kaggle на GPU NVIDIA Tesla T4.

| Библиотека / инструмент | Версия | Зачем используется |
| :--- | :---: | :--- |
| `python` | `3.12.13` | Интерпретатор |
| `numpy` | `2.5.5` | Матричные расчеты |
| `pandas` | `2.3.3` | Работа с таблицами и метриками |
| `scikit-learn` | `1.10.0` | Разбиения (`StratifiedGroupKFold`), табличные модели, t-SNE, метрики |
| `scipy` | `1.18.1` | KS-тест, тест Манна-Уитни, `sqrtm` для расчета FID |
| `imbalanced-learn` | `0.14.2` | Генераторы `SMOTE` и `ADASYN` для сравнения с `TVAE` |
| `sdv` | `2.2.0` | Табличный генератор `TVAE` |
| `torch` / `torchvision` | `2.15.0` / `0.29.2` | Apple MPS (FID, `Inception v3`); в Kaggle `torch 2.11.0+cu130` |
| `diffusers` / `peft` / `transformers` | Colab T4 | Диффузия `Stable Diffusion 1.5 Inpainting` + `LCM-LoRA` (6 шагов, `fp16`) |
| `ultralytics` | `8.4.244` | Детектор `YOLO26n` (`yolo26n.yaml`, обучение с нуля на Kaggle T4) |
| `albumentations` | `2.0.8` | Геометрические и фотометрические аугментации с пересчетом bbox |
| `opencv-python-headless` | `5.1.0.95` | Чтение кадров, Copy-Paste с альфа-пером, искажения (в Kaggle `opencv 4.14.0`) |
| `pillow` | `13.0.0` | Проверка целостности JPEG, расчет перцептивного хеша dHash |
| `matplotlib` / `seaborn` | `3.11.2` / `0.13.2` | Графики EDA, IAA, t-SNE, FID и кривые обучения |
| `jupyter` / `nbconvert` / `ipykernel` | `1.1.1` / `7.18.0` / `7.4.0` | Запуск ноутбуков |

## Датасеты до и после очистки и обогащения

### Website Phishing (табличный, бинарная классификация)

| Показатель | До очистки (raw) | После EDA (clean) | Ручное `H` | Синтетика `S` (TVAE) | Полный train `R+H+S` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Объем (строк) | 1 353 | 1 250 (`999` train / `251` test) | 100 (`50` / `50`) | 1 250 (`100%` от clean) | 2 349 |
| Классы | `-1` (702), `0` (103), `1` (548) | `-1` (702), `1` (548) | `-1` (50), `1` (50) | `-1` (735), `1` (515) | `-1` (1 346), `1` (1 003) |
| Проблемы и проверки | 103 строки класса `0`, 587 дублей по 9 признакам, 38 конфликтов меток | Утечка train/test по векторам = `0` (`StratifiedGroupKFold`) | Сбор скриптом из OpenPhish, CISA `.gov`, Tranco (2026) | KS пройден 9/10 (`mean KS = 0.0287`), MW пройден 8/10, `35.52%` новых векторов | Без утечки в `test` (`251` строка не меняется) |

### Drone Dataset (изображения, детекция `0: drone`)

| Показатель | До очистки (raw) | После EDA (clean) | Ручное `H` (агрегировано) | Синтетика `S` | Полный train `R+H+S` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Объем (изображений) | 4 014 (+ `process.py`) | 4 006 (`3 115` train / `891` test) | 150 (2 аннотатора, 34.25 мин) | 4 119 (`102.82%` от clean; `80.58%` SD1.5+LCM) | 7 384 |
| Рамок `drone` (bbox) | 3 340 (+ дефектные файлы) | 3 340 (`2 714` train / `626` test) | 159 (`IoU >= 0.50`: `96.23%`) | 3 783 (`sd15_inpaint_drone`, `sd15_inpaint_bg`, `aug_typical`, `copy_paste`, `aug_edge`) | 6 656 |
| Проблемы и проверки | 2 пустых JPEG (0 байт), 1 обрезанный JPEG, 3 кадра без `.txt`, 2 дубля SHA-256, утечка 9/9 видеогрупп в исходном сплите | `0` битых файлов, `0` пересечений `source_group` и `SHA-256` между train (7 групп) и test (`video16`, `video19`) | `Cohen's Kappa = 0.9299` (сетка 16x16), `Mean IoU = 0.8667`, `0` дублей с исходным | `FID (N=1500) = 85.335` (модель `114.590`, аугментации `49.399` при ориентире `20.963`/`42.156`), `0` утечек из test | `0` утечек в `test` (`891` кадр не меняется) |

## Главные результаты обучения

### Website Phishing (отложенный `test`, 251 строка, F1-macro и 5-fold CV)

Лучше всего на тесте сработал `HistGradientBoosting` на варианте `R+H`: `test F1 = 0.9272` (+1.64 п.п. к `R = 0.9108`, на кросс-валидации `CV F1 = 0.9237 ± 0.0033`).

У `RandomForest` на чистом тесте `R`, `R+H` и `R+H+S_ctrl` совпали (`test F1 = 0.9232`). Зато при порче 20% признаков варианты с синтетикой держатся лучше: `R+H+S` дает `0.7960`, `R+S` дает `0.7958`, `R+H+S_ctrl` дает `0.7839`, а базовый `R` проседает до `0.7753`.

На `LogisticRegression` добавление свежих сайтов 2026 года (`R+H`) уронило `test F1` с `0.8697` до `0.8232`, потому что за десять лет изменились признаки `SSLfinal_State` и `web_traffic`. При 20% шуме у линейной модели лучшим оказался вариант `R+S` (`0.8174` против `0.8058` у `R`).

### Drone Dataset (`YOLO26n` с нуля на Kaggle Tesla T4, `imgsz=640`, 20 эпох, отложенный `test` 891 кадр)

- `R` (`3 115` кадров): `test mAP@50 = 0.5509`, `mAP@50-95 = 0.2384`, `test F1 = 0.5874`, `CV mAP@50 = 0.1587 ± 0.0801`.
- `R+H` (`3 265` кадров, лидер на чистом тесте и шуме): `test mAP@50 = 0.7464` (+19.54 п.п.), `mAP@50-95 = 0.3526`, `test F1 = 0.7172`, `noise = 0.7294`, `CV mAP@50 = 0.1629 ± 0.0934`.
- `R+S_ctrl` (`3 265` кадров, контроль объема +150 синтетических кадров): `test mAP@50 = 0.5707` (+1.97 п.п.), `mAP@50-95 = 0.2782`, `CV mAP@50 = 0.1811 ± 0.0728`, минимальная макс. просадка (`-1.45` п.п.).
- `R+H+S_ctrl` (`3 415` кадров, совместное в объеме ручных +150 H и +150 S): `test mAP@50 = 0.6898` (+13.89 п.п.), `mAP@50-95 = 0.3229`, `test F1 = 0.6698`, `CV mAP@50 = 0.2226 ± 0.1112`.
- `R+S` (`7 234` кадра, вся 80.58% диффузионная синтетика): `test mAP@50 = 0.6640` (+11.30 п.п.), `mAP@50-95 = 0.3018`, максимальный `Precision = 0.8084`, `CV mAP@50 = 0.2360 ± 0.1449`.
- `R+H+S` (`7 384` кадра, полный набор): `test mAP@50 = 0.7418` (+19.08 п.п., всего `-0.46` п.п. от `R+H`), лучший строгий `mAP@50-95 = 0.3543`, лучший 5-fold `CV mAP@50 = 0.2936 ± 0.2254` (лидер в 4 из 5 фолдов, на фолде 5 до `0.6727`) и лучший результат при затемнении (`dark = 0.7885`) и размытии (`blur = 0.7682`).

## Как воспроизвести расчеты

Запуск всех ноутбуков по порядку из корня проекта:

```bash
.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/eda_website_phishing.ipynb
.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/eda_drone_dataset.ipynb
.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/eval_manual_annotations.ipynb
.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/synth_website_phishing.ipynb
.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/synth_drone_dataset.ipynb
.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/eval_synth_website_phishing.ipynb
.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/eval_synth_drone_dataset.ipynb
.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/train_website_phishing.ipynb
.venv/bin/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=18000 notebooks/train_drone_dataset.ipynb
```

Сборка PDF-отчета:

```bash
tectonic main.tex
```
