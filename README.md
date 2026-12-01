# ML Course Project: Wine Quality

[![GitLab Pipeline Status](https://gitlab.com/monytor.system/ml-hw/badges/main/pipeline.svg)](https://gitlab.com/monytor.system/ml-hw/-/pipelines/latest)

Репозиторий содержит ML-проект по исследованию и прогнозированию качества вина на основе его физико-химических свойств. Проект развивается в рамках сквозного курса (ДЗ 1–6).

- **Последний успешный GitLab CI/CD pipeline:** [GitLab Pipeline #3140408778](https://gitlab.com/monytor.system/ml-hw/-/pipelines/3140408778) ([все пайплайны](https://gitlab.com/monytor.system/ml-hw/-/pipelines))

## Описание датасета и лицензия

- **Датасет:** Wine Quality Dataset (Cortez et al., 2009)
- **Источник:** [UCI Machine Learning Repository: Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality)
- **Лицензия:** [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/legalcode)
- **Описание задачи:** Регрессия для оценки качества вина (`quality`, шкала от 0 до 10) по физико-химическим характеристикам (кислотность, остаточный сахар, хлориды, плотность, pH, сульфаты, алкоголь и др.).
- **Подробная схема данных и версии (`data-v1`, `data-v2`):** см. [data/README.md](data/README.md).

## Структура проекта

```text
ml-hw/
├── .dvc/                     # Конфигурация DVC и remote (без секретов)
├── .gitignore                # Игнорируемые файлы (данные, артефакты, кэш, .pdf)
├── .gitlab-ci.yml            # GitLab CI/CD pipeline (lint, test, smoke-train)
├── .pre-commit-config.yaml   # Настройки pre-commit хуков (Ruff, YAML, whitespace)
├── dvc.yaml                  # DVC-пайплайн (этапы get_data, prepare, train, evaluate)
├── dvc.lock                  # Зафиксированные хэши версий данных
├── params.yaml               # Параметры загрузки, подготовки и обучения
├── pyproject.toml            # Описание проекта, зависимости и конфиг Ruff
├── uv.lock                   # Точно зафиксированные версии зависимостей
├── README.md                 # Документация и инструкция по запуску
├── data/
│   ├── README.md             # Описание источника, признаков и версий данных
│   ├── raw/                  # Сырые данные (управляются DVC, в Git не хранятся)
│   └── prepared/             # Подготовленные train/test выборки (управляются DVC)
├── artifacts/                # Сохраненные модели (model.pkl) и метрики (metrics.json)
├── reports/
│   ├── hw-1.md               # Отчет по выполнению ДЗ 1
│   ├── hw-2.md               # Отчет по выполнению ДЗ 2
│   ├── hw-3.md               # Отчет по выполнению ДЗ 3
│   ├── hw-4.md               # Отчет по выполнению ДЗ 4
│   ├── hw-5.md               # Отчет по выполнению ДЗ 5
│   ├── hw-6.md               # Отчет по выполнению ДЗ 6
│   └── screenshots/          # Скриншоты работы с инструментами
├── docs/                     # Документация проекта на Quarto (index, setup, results)
├── tests/                    # Автотесты данных и обучения (pytest)
└── src/
    ├── __init__.py
    ├── evaluate.py           # Скрипт оценки модели и сохранения метрик
    ├── experiments.py        # Скрипт запуска и трекинга экспериментов в MLflow
    ├── get_data.py           # Скрипт загрузки и валидации датасета
    ├── prepare.py            # Скрипт очистки, обогащения и разбиения данных
    ├── smoke_train.py        # Скрипт smoke-обучения для CI и GitLab Model Registry
    └── train.py              # Скрипт обучения модели по параметрам params.yaml
```

## Требования к окружению

- **Python:** `>= 3.11`
- **Пакетный менеджер:** [uv](https://docs.astral.sh/uv/) `>= 0.13`
- **Git**

## Инструкция по установке и запуску

### 1. Клонирование репозитория

```bash
git clone https://github.com/YvajeniePj/ml-hw.git
cd ml-hw
```

### 2. Установка зависимостей

Проект использует менеджер пакетов `uv` и версионирование через lock-файл:

```bash
# Установка основного окружения и dev-зависимостей из uv.lock
uv sync --all-extras
```

### 3. Проверка качества кода (Ruff и pre-commit)

В репозитории настроен линтер Ruff и pre-commit хуки:

```bash
# Установка pre-commit хуков в Git
uv run pre-commit install

# Ручной запуск всех проверок (Ruff lint, format, yaml, trailing-whitespace)
uv run pre-commit run --all-files
```

Для проверки только с помощью Ruff:

```bash
uv run ruff check .
uv run ruff format --check .
```

### 4. Воспроизведение ML-пайплайна (DVC)

Полный ML-пайплайн описан в `dvc.yaml` и содержит этапы `get_data` → `prepare` → `train` → `evaluate` (параметры вынесены в `params.yaml`):

```bash
# Полное воспроизведение пайплайна (загрузка, подготовка, обучение, оценка)
uv run dvc repro

# Просмотр графа пайплайна, метрик и текущего состояния
uv run dvc dag
uv run dvc metrics show
uv run dvc status

# Восстановление данных и модели из DVC remote (или отправка в remote)
uv run dvc pull
uv run dvc push
```

Переключение между версиями данных (`data-v1` — красное вино, `data-v2` — красное + белое вино):

```bash
git checkout data-v1
uv run dvc pull    # или uv run dvc checkout

git checkout data-v2
uv run dvc pull    # или uv run dvc checkout
```

*Примечание:* Если источнику требуется токен доступа, `src.get_data` автоматически считывает его из переменной окружения `DATASET_DOWNLOAD_TOKEN` (токен не коммитится в репозиторий).

### 5. Запуск этапов обучения и оценки напрямую

При необходимости этапы можно запускать и отдельными модулями (подробности и проверка кэширования в [reports/hw-4.md](reports/hw-4.md)):

```bash
uv run python -m src.get_data
uv run python -m src.prepare
uv run python -m src.train
uv run python -m src.evaluate
```

После выполнения формируются артефакты:
- `artifacts/model.pkl` — обученная модель `RandomForestRegressor` (параметры из `params.yaml`)
- `artifacts/metrics.json` — сохраненные метрики (`mse`, `rmse`, `mae`, `r2`) в формате JSON

### 6. Трекинг экспериментов (MLflow)

Скрипт запускает baseline (`Ridge`) и два изменения модели (`RandomForestRegressor`, `HistGradientBoostingRegressor`) на подготовленном датасете `data/prepared/` и логирует параметры, метрики, теги (`data_version`, `git_commit`) и модели в локальный MLflow (`sqlite:///mlflow.db`):

```bash
# Запуск всех экспериментов одним скриптом
uv run python -m src.experiments

# Запуск локального веб-интерфейса MLflow UI
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

После запуска откройте `http://127.0.0.1:5000` в браузере и выберите эксперимент `wine-quality-experiments`. Результаты и выводы описаны в [reports/hw-3.md](reports/hw-3.md).

### 7. Автотесты и GitLab CI/CD

Запуск локальных автотестов (`pytest`) и smoke-обучения (используются те же команды, что и в `.gitlab-ci.yml`):

```bash
# Проверка линтера и форматирования (job: lint)
uv run ruff check .
uv run ruff format --check .

# Запуск автотестов данных и обучения (job: test)
uv run pytest -v

# Smoke-обучение и логирование в MLflow / Model Registry (job: smoke-train)
uv run python -m src.get_data
uv run python -m src.prepare
uv run python -m src.smoke_train
```

В GitLab CI/CD (`Settings → CI/CD → Variables`) должны быть настроены переменные `MLFLOW_TRACKING_URI` и `MLFLOW_TRACKING_TOKEN` (секреты не хранятся в репозитории). Подробнее о результатах CI, GitLab Model experiments и Model registry версии `0.1.0` см. в [reports/hw-5.md](reports/hw-5.md).

### 8. Документация проекта (Quarto)

Сайт с описанием задачи, инструкцией установки и результатами экспериментов собран с помощью Quarto в каталоге `docs/` (подробнее в [reports/hw-6.md](reports/hw-6.md)):

```bash
# Сборка статического сайта одной командой
quarto render docs

# Локальный предпросмотр в браузере
quarto preview docs
```

- **Сайт документации (GitLab Pages):** [https://monytor.system.gitlab.io/ml-hw/](https://monytor.system.gitlab.io/ml-hw/)

![Главная страница сайта документации Quarto](reports/screenshots/hw6_02_site_home.png)
