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
│   ├── synth_drone_dataset.ipynb         # Генерация синтетики Drone Dataset (Albumentations + Copy-Paste)
│   ├── eval_synth_website_phishing.ipynb # Валидация табличной синтетики (KS-тест, Манна-Уитни, t-SNE)
│   ├── eval_synth_drone_dataset.ipynb    # Валидация синтетики изображений (Inception v3 FID, t-SNE)
│   ├── train_website_phishing.ipynb      # Обучение LogisticRegression, RandomForest, HistGradientBoosting (6 вариантов)
│   └── train_drone_dataset.ipynb         # Обучение YOLO26n с нуля (6 основных прогонов + 30 фолдов 5-fold CV)
└── data/
    ├── raw/                              # Исходные датасеты
    ├── processed/                        # Очищенные train/test выборки и графики EDA
    ├── manual/                           # Ручное обогащение H (sources.csv, скрипты сбора, двойная разметка, IAA)
    ├── synthetic/                        # Синтетические данные S, манифесты и отчеты качества
    └── results/                          # Метрики, прогнозы train/test, кривые обучения и графики
```

Обученные веса моделей (`.pt`, `.pkl`) в репозиторий не сохраняем. Вместо них для всех прогонов записаны предсказания на `train` и `test` (`predictions_train.csv`, `predictions_test.csv`) и сводные таблицы метрик.

## Библиотеки и окружение

Все расчеты выполнялись на macOS (Apple Silicon M5 Pro, 24 GB RAM) под Python `3.12.13` в виртуальном окружении `.venv` (`uv`).

| Библиотека / инструмент | Версия | Зачем используется |
| :--- | :---: | :--- |
| `python` | `3.12.13` | Интерпретатор |
| `numpy` | `2.5.5` | Матричные расчеты |
| `pandas` | `2.3.3` | Работа с таблицами и метриками |
| `scikit-learn` | `1.10.0` | Разбиения (`StratifiedGroupKFold`), табличные модели, t-SNE, метрики |
| `scipy` | `1.18.1` | KS-тест, тест Манна-Уитни, `sqrtm` для расчета FID |
| `imbalanced-learn` | `0.14.2` | Генераторы `SMOTE` и `ADASYN` для сравнения с `TVAE` |
| `sdv` | `2.2.0` | Табличный генератор `TVAE` |
| `torch` / `torchvision` | `2.15.0` / `0.29.2` | Вычисления на Apple MPS, извлечение признаков `Inception v3` (`pool_3`) |
| `ultralytics` | `8.4.239` | Детектор `YOLO26n` (`yolo26n.yaml`, обучение с нуля) |
| `albumentations` | `2.0.8` | Геометрические и фотометрические аугментации с пересчетом bbox |
| `opencv-python-headless` | `5.1.0.95` | Чтение кадров, Copy-Paste с альфа-пером, искажения тестовых фото |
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
| Объем (изображений) | 4 014 (+ `process.py`) | 4 006 (`3 115` train / `891` test) | 150 (2 аннотатора, 34.25 мин) | 4 111 (`102.6%` от clean) | 7 376 |
| Рамок `drone` (bbox) | 3 340 (+ дефектные файлы) | 3 340 (`2 714` train / `626` test) | 159 (`IoU >= 0.50`: `96.23%`) | 4 017 (`aug_typical`, `aug_edge`, `copy_paste`) | 6 890 |
| Проблемы и проверки | 2 пустых JPEG (0 байт), 1 обрезанный JPEG, 3 кадра без `.txt`, 2 дубля SHA-256, утечка 9/9 видеогрупп в исходном сплите | `0` битых файлов, `0` пересечений `source_group` и `SHA-256` между train (7 групп) и test (`video16`, `video19`) | `Cohen's Kappa = 0.9299` (сетка 16x16), `Mean IoU = 0.8667`, `0` дублей с исходным | `FID (N=1500) = 30.905` при ориентире `Real vs Real = 20.963`, `0` утечек из test | `0` утечек в `test` (`891` кадр не меняется) |

## Главные результаты обучения

### Website Phishing (отложенный `test`, 251 строка, F1-macro и 5-fold CV)

Лучше всего на тесте сработал `HistGradientBoosting` на варианте `R+H`: `test F1 = 0.9272` (+1.64 п.п. к `R = 0.9108`, на кросс-валидации `CV F1 = 0.9237 ± 0.0033`).

У `RandomForest` на чистом тесте `R`, `R+H` и `R+H+S_ctrl` совпали (`test F1 = 0.9232`). Зато при порче 20% признаков варианты с синтетикой держатся лучше: `R+H+S` дает `0.7960`, `R+S` дает `0.7958`, `R+H+S_ctrl` дает `0.7839`, а базовый `R` проседает до `0.7753`.

На `LogisticRegression` добавление свежих сайтов 2026 года (`R+H`) уронило `test F1` с `0.8697` до `0.8232`, потому что за десять лет изменились признаки `SSLfinal_State` и `web_traffic`. При 20% шуме у линейной модели лучшим оказался вариант `R+S` (`0.8174` против `0.8058` у `R`).

### Drone Dataset (`YOLO26n` с нуля, `imgsz=640`, 20 эпох, отложенный `test` 891 кадр)

- `R` (`3 115` кадров): `test mAP@50 = 0.5787`, `mAP@50-95 = 0.2669`, `test F1 = 0.5899`, `CV mAP@50 = 0.1670 ± 0.0814`.
- `R+H` (`3 265` кадров): `test mAP@50 = 0.7214` (+14.27 п.п.), `mAP@50-95 = 0.3504`, `CV mAP@50 = 0.2091 ± 0.1164`. На искажениях просадка самая маленькая (`-1.81` п.п.).
- `R+S_ctrl` (`3 265` кадров, контроль объема +150 синтетических кадров): `test mAP@50 = 0.5948` (+1.61 п.п.), `mAP@50-95 = 0.2880`, `CV mAP@50 = 0.1777 ± 0.0672`.
- `R+H+S_ctrl` (`3 415` кадров, совместное в объеме ручных +150 H и +150 S): `test mAP@50 = 0.7453` (+16.66 п.п.), `mAP@50-95 = 0.3622`, `test F1 = 0.7019`, `CV mAP@50 = 0.1972 ± 0.0984`.
- `R+S` (`7 226` кадров, вся синтетика): `test mAP@50 = 0.6798` (+10.11 п.п.), `mAP@50-95 = 0.3323`, `CV mAP@50 = 0.2292 ± 0.1572`.
- `R+H+S` (`7 376` кадров, полный набор, лучший результат): `test mAP@50 = 0.7763` (+19.76 п.п.), `mAP@50-95 = 0.4098`, `test F1 = 0.7397`, `CV mAP@50 = 0.2640 ± 0.1083`. Вариант остается первым на всех типах искажений (`dark = 0.7775`, `blur = 0.7839`, `noise = 0.7226`).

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
