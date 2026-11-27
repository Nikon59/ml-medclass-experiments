# ML MedClass Experiments — Mobile ONNX Export & Manifest Fork

[English](#english) | [Русский](#русский)

---

<a name="english"></a>
## English

An experimental and academic machine learning framework for structured clinical tabular data classification (differential diagnosis of acute pancreatitis forms, ICD-10: `K85` — edematous vs. necrotizing pancreatitis).

This repository is a fork of [RedT0wer/ml-medclass-experiments](https://github.com/RedT0wer/ml-medclass-experiments) (`feature/onnx-mobile-export` branch). Building on the upstream modular Scikit-Learn-compatible pipeline architecture, this branch provides tooling to export trained classifiers to **ONNX (`opset 22`)**, validate numerical equivalence in **ONNX Runtime**, build standalone cross-platform CLI binaries via GitHub Actions, and generate a cryptographically verified metadata manifest (`model_manifest.json`) for offline mobile inference in the `Pancreolana` Android prototype.

---

### Key Capabilities & Fork Additions

#### 1. Mobile ONNX Export & Manifest Generation (`generate_mobile_manifest.py`)
- **Automated Manifest Builder:** Extracts feature schemas, Z-score normalization parameters (`mean`, `scale`), and physiological clamping bounds (`[min, max]`) from trained pipelines into `results/model_manifest.json`.
- **Artifact Integrity:** Computes **SHA-256** checksums for all exported `.onnx` model binaries so the mobile client can verify file integrity before initializing an ONNX Runtime session.
- **Standalone Distribution & CI/CD (`package_distribution.py`, `.github/workflows/`):** Bundles validated artifacts and packages self-contained CLI executables for **Linux (`x86_64`)** and **Windows (`x64`)** with all C++ and Python dependencies (gradient boosting libraries and ONNX Runtime) included.

#### 2. Modular ML Pipeline Architecture (`src/`)
- **Leak-Free Unified Pipeline (`src/pipeline/`):** Combines preprocessing and classification into a single Scikit-Learn-compatible estimator (`fit`, `predict`, `predict_proba`, `clone`), ensuring transformers fit strictly on training folds during cross-validation (`evaluate_cv`).
- **Preprocessor Registry (`src/preprocessors/`):**
  - `booster`: Specialized preprocessing for gradient boosting and tree ensembles (`CatBoost`, `LightGBM`, `XGBoost`, `Random Forest`).
  - `onehot` / `scaled_onehot`: Universal preprocessing with `OneHotEncoder` and optional numeric/ordinal scaling (`StandardScaler`), driven by `dataset.schema.json`.
- **Model, Metric & Validator Registries (`src/models/`, `src/metrics/`, `src/validators/`):** Supports **CatBoost**, **XGBoost**, **LightGBM**, **Random Forest**, and **Logistic Regression**; YAML-configured validation strategies (`stratified_kfold`, `kfold`, `stratified_shuffle_split`, `time_series_split`); and metrics (`roc_auc`, `pr_auc`, `f1_macro`, `balanced_accuracy`, `accuracy`, `precision`, `recall`).
- **Hyperparameter Tuning (`src/tuning/`):** GridSearchCV and RandomizedSearchCV optimization driven by `configs/tuning.yaml`.
- **ONNX Conversion & Equivalence Check (`src/export/`):** Converts models via native CatBoost ONNX, `onnxmltools`, and `skl2onnx`, verifying output probability parity against Joblib pipelines within `atol=1e-5` and benchmarking inference latency (`verify-onnx`).

---

### Repository Structure

```text
ml-medclass-experiments/
├── .github/workflows/            # CI and multiplatform release workflows
├── configs/                      # YAML configuration files
│   ├── models.yaml               # Default classifier hyperparameters
│   ├── preprocessors.yaml        # Model-to-preprocessor mappings
│   ├── tuning.yaml               # GridSearch / RandomSearch parameter grids
│   └── validators.yaml           # Cross-validation strategies
├── data/                         # Dataset workspace (raw and processed schemas/samples)
├── notebooks/                    # Exploratory data analysis and prototyping notebooks
├── results/                      # Exported .onnx models, .joblib pipelines, and model_manifest.json
├── src/                          # Core Python framework modules
│   ├── dataset/                  # Data loading and schema generation (loader.py, dataset_builder.py)
│   ├── export/                   # ONNX / Joblib export and runtime validation (exporter.py)
│   ├── metrics/                  # Classification metrics registry
│   ├── models/                   # Classifier registry (duck-typed Scikit-Learn wrappers)
│   ├── pipeline/                 # Unified Pipeline implementation and factory
│   ├── preprocessors/            # Feature preprocessors (booster, onehot, scaled_onehot)
│   ├── tuning/                   # Hyperparameter search module
│   └── validators/               # Cross-validation splitters registry
├── tests/                        # Automated pytest unit & integration test suite
├── cli.py                        # Command-line interface for full experiment lifecycle
├── create_dataset.py             # Dataset preparation script
├── generate_mobile_manifest.py   # Generator for Z-score stats, [min, max] bounds, and SHA-256 manifest
├── package_distribution.py       # Release bundle packaging utility
├── pytest.ini                    # Pytest configuration
└── requirements.txt              # Python dependencies
```

---

### Usage: Standalone Binaries & Source Execution

#### Option A: Standalone CLI Binaries (GitHub Releases `v1.0.0`)
Pre-built archives from the [Releases](../../releases) page bundle Python, C++ runtimes, boosting libraries, and ONNX Runtime — no local Python environment is required.

- **Linux (`x86_64`):**
  ```bash
  tar -xzf medclass-cli-linux-x64.tar.gz
  ./medclass-cli/medclass-cli --help
  ```
- **Windows (`x64` PowerShell):**
  ```powershell
  Expand-Archive medclass-cli-windows-x64.zip -DestinationPath .
  .\medclass-cli\medclass-cli.exe --help
  ```

Run the executable from a working directory containing `configs/`, `data/`, and `results/`:
```text
workspace/
├── medclass-cli/               # Extracted binary directory
│   └── medclass-cli (.exe)
├── configs/                    # Model and search YAML configs
├── data/
│   ├── raw/                    # Raw input files
│   └── processed/              # Processed datasets
└── results/                    # Output metrics, .joblib, and .onnx artifacts
```

Example standalone commands (`v1.0.0` CLI):
```bash
./medclass-cli/medclass-cli list
./medclass-cli/medclass-cli prep-data
./medclass-cli/medclass-cli train --model catboost
./medclass-cli/medclass-cli benchmark
./medclass-cli/medclass-cli tune --model xgboost --config configs/grid_search.yaml
./medclass-cli/medclass-cli verify-onnx --model results/catboost.onnx
```

#### Option B: Running from Python Source
```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Inspect registered models, preprocessors, metrics, and validators
python cli.py list

# Build processed dataset and JSON schema
python cli.py prep-data

# Train pipeline and export .joblib + .onnx with ONNX Runtime verification
python cli.py train --model catboost --export-onnx results/catboost.onnx --export-joblib results/catboost.joblib

# Run cross-validation benchmark across classifiers
python cli.py benchmark --models catboost xgboost lightgbm random_forest logreg --output results/leaderboard.csv

# Verify ONNX graph structure, probability parity, and inference latency
python cli.py verify-onnx --onnx results/catboost.onnx

# Generate mobile manifest (feature stats, bounds, and SHA-256 checksums)
python generate_mobile_manifest.py
```

#### Running Tests
```bash
pytest -v
```

---

### Data Privacy & Legal Disclaimer

#### 1. Academic & Research Status
This repository, its scripts, configuration files, pre-built binaries, and serialized model weights constitute an **academic and experimental software engineering project** developed strictly for educational and research purposes in tabular machine learning and mobile model deployment.

#### 2. Data Privacy & Absence of Personal Data (PII/PHI)
- This repository **does not contain real patient personal data, identifiable medical records, or confidential clinical databases**.
- Experimental splits, feature schemas, and evaluation metrics (`ROC-AUC`, `F1-score`, `Accuracy`) are derived solely from anonymized/synthetic research datasets and do not represent validated clinical performance.

#### 3. Not a Medical Device
- The software, scripts, binaries, and model artifacts **are NOT a medical device**, clinical decision support system certified for healthcare use, or Software as a Medical Device (SaMD).
- They hold **no regulatory approval or registration certificate** from Roszdravnadzor, FDA, CE, or any other medical regulatory authority, and have **not undergone clinical, technical, or toxicological trials**.
- **Clinical use is strictly prohibited:** this project must not be used in medical institutions, integrated into clinical workflows, or relied upon for diagnosing diseases, predicting patient outcomes, or selecting treatment protocols.

#### 4. Limitation of Liability ("AS IS")
- All code, binaries, models, and artifacts are provided **"AS IS"**, without warranty of any kind, express or implied, including accuracy of predictions, fitness for a particular purpose, or absence of defects.
- **The author and contributors assume zero liability** (direct, indirect, or consequential) for any damages, clinical or diagnostic errors, harm to health, data loss, or legal/financial costs arising from the use, modification, or execution of this repository. Any use is solely at the user's own risk.

---

<a name="русский"></a>
## Русский

Научно-исследовательский и учебный ML-фреймворк для классификации структурированных клинических табличных данных (дифференциальная диагностика форм острого панкреатита по МКБ-10: `K85` — отёчный панкреатит / панкреонекроз).

Репозиторий является форком проекта [RedT0wer/ml-medclass-experiments](https://github.com/RedT0wer/ml-medclass-experiments) (ветка `feature/onnx-mobile-export`). На базе модульной архитектуры пайплайнов, совместимой со Scikit-Learn API, данная ветка реализует экспорт обученных моделей в **ONNX (`opset 22`)**, автоматическую валидацию точности инференса в **ONNX Runtime**, сборку автономных кроссплатформенных CLI-бинарников через GitHub Actions и генерацию криптографически защищённого манифеста метаданных (`model_manifest.json`) для автономного мобильного инференса в Android-прототипе `Pancreolana`.

---

### Основные возможности и доработки форка

#### 1. Экспорт в ONNX, мобильный манифест и релизные сборки
- **Автоматическая сборка манифеста (`generate_mobile_manifest.py`):** извлекает схему признаков, параметры Z-score нормализации (`mean`, `scale`) и физиологические границы отсечения (`[min, max]`) из обученных пайплайнов в файл `results/model_manifest.json`.
- **Контроль целостности весов:** вычисляет контрольные суммы **SHA-256** для всех бинарных файлов `.onnx`, позволяя мобильному клиенту проверять подлинность и целостность моделей перед запуском сессии ONNX Runtime.
- **Автономные бинарники и CI/CD (`package_distribution.py`, `.github/workflows/`):** сборка переносимых исполняемых пакетов CLI для **Linux (`x86_64`)** и **Windows (`x64`)**, включающих все зависимости C++ и Python (библиотеки градиентного бустинга и ONNX Runtime) без необходимости установки Python на целевой системе.

#### 2. Модульная архитектура ML-фреймворка (`src/`)
- **Единый Pipeline без утечки данных (`src/pipeline/`):** объединяет препроцессор и классификатор в единый объект со Scikit-Learn API (`fit`, `predict`, `predict_proba`, `clone`); при кросс-валидации (`evaluate_cv`) препроцессор обучается строго на тренировочных фолдах.
- **Реестр препроцессоров (`src/preprocessors/`):**
  - `booster`: специализированная предобработка для градиентных бустингов и ансамблей деревьев (`CatBoost`, `LightGBM`, `XGBoost`, `Random Forest`).
  - `onehot` / `scaled_onehot`: универсальная предобработка с `OneHotEncoder` и опциональным масштабированием числовых/порядковых признаков (`StandardScaler`) по JSON-схеме (`dataset.schema.json`).
- **Реестры моделей, метрик и валидаторов (`src/models/`, `src/metrics/`, `src/validators/`):** поддержка **CatBoost**, **XGBoost**, **LightGBM**, **Random Forest** и **Logistic Regression**; стратегии валидации из YAML (`stratified_kfold`, `kfold`, `stratified_shuffle_split`, `time_series_split`); метрики качества (`roc_auc`, `pr_auc`, `f1_macro`, `balanced_accuracy`, `accuracy`, `precision`, `recall`).
- **Подбор гиперпараметров (`src/tuning/`):** оптимизация параметров полного пайплайна через GridSearchCV и RandomizedSearchCV по сеткам из `configs/tuning.yaml`.
- **Экспорт и верификация ONNX (`src/export/`):** конвертация моделей средствами CatBoost Native ONNX, `onnxmltools` и `skl2onnx` с автоматической проверкой эквивалентности вероятностей относительно Joblib-пайплайна (`atol=1e-5`) и замером задержки инференса (`verify-onnx`).

---

### Структура репозитория

```text
ml-medclass-experiments/
├── .github/workflows/            # Конфигурации CI и мультиплатформенной сборки релизов
├── configs/                      # Конфигурационные файлы (YAML)
│   ├── models.yaml               # Гиперпараметры классификаторов по умолчанию
│   ├── preprocessors.yaml        # Привязка препроцессоров к моделям
│   ├── tuning.yaml               # Сетки параметров для GridSearch / RandomSearch
│   └── validators.yaml           # Стратегии кросс-валидации
├── data/                         # Рабочий каталог данных (схемы и исследовательские выборки)
├── notebooks/                    # Jupyter-ноутбуки для разведочного анализа и прототипирования
├── results/                      # Экспортированные модели .onnx, пайплайны .joblib и model_manifest.json
├── src/                          # Исходный код модулей фреймворка
│   ├── dataset/                  # Загрузка данных и генерация схемы (loader.py, dataset_builder.py)
│   ├── export/                   # Экспорт в ONNX / Joblib и валидация графа (exporter.py)
│   ├── metrics/                  # Реестр метрик качества классификации
│   ├── models/                   # Реестр классификаторов
│   ├── pipeline/                 # Реализация единого Pipeline и фабрики пайплайнов
│   ├── preprocessors/            # Препроцессоры признаков (booster, onehot, scaled_onehot)
│   ├── tuning/                   # Модуль подбора гиперпараметров
│   └── validators/               # Реестр стратегий кросс-валидации
├── tests/                        # Набор модульных и интеграционных тестов (pytest)
├── cli.py                        # Консольный интерфейс управления экспериментами
├── create_dataset.py             # Скрипт формирования датасета
├── generate_mobile_manifest.py   # Генератор Z-score статистик, диапазонов [min, max] и SHA-256 манифеста
├── package_distribution.py       # Утилита упаковки релизного комплекта артефактов
├── pytest.ini                    # Конфигурация pytest
└── requirements.txt              # Зависимости Python
```

---

### Использование: готовые бинарники и запуск из исходного кода

#### Вариант А: автономные бинарные пакеты (GitHub Releases `v1.0.0`)
Готовые сборки из раздела [Releases](../../releases) содержат Python, рантаймы C++, библиотеки бустинга и ONNX Runtime — установка Python в систему не требуется.

- **Linux (`x86_64`):**
  ```bash
  tar -xzf medclass-cli-linux-x64.tar.gz
  ./medclass-cli/medclass-cli --help
  ```
- **Windows (`x64` PowerShell):**
  ```powershell
  Expand-Archive medclass-cli-windows-x64.zip -DestinationPath .
  .\medclass-cli\medclass-cli.exe --help
  ```

Утилита запускается из рабочего каталога, в котором размещены `configs/`, `data/` и `results/`:
```text
workspace/
├── medclass-cli/               # Распакованная папка с утилитой
│   └── medclass-cli (.exe)
├── configs/                    # YAML-конфигурации моделей и сеток поиска
├── data/
│   ├── raw/                    # Исходные файлы датасета
│   └── processed/              # Обработанные выборки
└── results/                    # Выходные артефакты (метрики, .joblib, .onnx)
```

Примеры команд для релизного бинарника (`v1.0.0`):
```bash
./medclass-cli/medclass-cli list
./medclass-cli/medclass-cli prep-data
./medclass-cli/medclass-cli train --model catboost
./medclass-cli/medclass-cli benchmark
./medclass-cli/medclass-cli tune --model xgboost --config configs/grid_search.yaml
./medclass-cli/medclass-cli verify-onnx --model results/catboost.onnx
```

#### Вариант Б: запуск из исходного кода на Python
```bash
python -m venv .venv
source .venv/bin/activate        # Для Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Просмотр зарегистрированных моделей, препроцессоров, метрик и валидаторов
python cli.py list

# Подготовка датасета и генерация JSON-схемы признаков
python cli.py prep-data

# Обучение пайплайна и экспорт в .joblib + .onnx с проверкой в ONNX Runtime
python cli.py train --model catboost --export-onnx results/catboost.onnx --export-joblib results/catboost.joblib

# Кросс-валидационный бенчмарк классификаторов
python cli.py benchmark --models catboost xgboost lightgbm random_forest logreg --output results/leaderboard.csv

# Проверка структуры графа ONNX, точности вероятностей и задержки инференса
python cli.py verify-onnx --onnx results/catboost.onnx

# Генерация мобильного манифеста (статистики нормализации, границы и хеши SHA-256)
python generate_mobile_manifest.py
```

#### Запуск автотестов
```bash
pytest -v
```

---

### Конфиденциальность данных и отказ от ответственности (Disclaimer)

#### 1. Учебный и научно-исследовательский статус
Данный репозиторий, программные скрипты, конфигурационные файлы, предсобранные бинарные пакеты и сериализованные веса моделей представляют собой исключительно **учебный, экспериментальный и научно-исследовательский проект**, созданный в образовательных целях для изучения методов машинного обучения на табличных данных и экспорта моделей для локального мобильного инференса.

#### 2. Отсутствие персональных данных (ПДн)
- Репозиторий **не содержит реальных персональных данных пациентов, идентифицируемых медицинских записей или конфиденциальных клинических баз данных**.
- Все экспериментальные выборки, схемы признаков и метрики качества (`ROC-AUC`, `F1-score`, `Accuracy`) получены на обезличенных/синтетических исследовательских наборах данных и не отражают подтверждённую клиническую эффективность.

#### 3. Отсутствие статуса медицинского изделия
- Программное обеспечение, скрипты, бинарные сборки и артефакты моделей **не являются медицинским изделием** по смыслу ст. 38 Федерального закона № 323-ФЗ или программным обеспечением медицинского назначения (SaMD).
- Материалы репозитория **не имеют регистрационного удостоверения Росздравнадзора**, FDA, CE Mark или иных регуляторных органов здравоохранения и **не проходили клинических, технических или токсикологических испытаний**.
- **Применение в клинической практике запрещено:** материалы проекта нельзя использовать в медицинских организациях, медицинских информационных системах (МИС), для постановки диагнозов, прогнозирования течения заболеваний или выбора тактики лечения пациентов.

#### 4. Полный отказ от ответственности («AS IS»)
- Весь код, бинарные сборки, модели и артефакты предоставляются на условиях **«КАК ЕСТЬ» («AS IS»)**, без каких-либо явных или подразумеваемых гарантий, включая гарантии точности вычислений, применимости для конкретных задач и отсутствия ошибок.
- **Автор репозитория и контрибьюторы не несут никакой ответственности** (прямой, косвенной или субсидиарной) за любые последствия использования, модификации, интерпретации результатов или запуска скриптов, включая любые врачебные и диагностические решения третьих лиц, вред здоровью, потерю данных или материальные и юридические издержки. Любое использование осуществляется исключительно на собственный риск пользователя.
