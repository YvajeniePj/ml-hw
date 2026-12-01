# Отчет по Домашнему заданию №5: CI для ML-проекта

## 1. Описание задачи

В рамках домашнего задания настроен **GitLab CI/CD** (`.gitlab-ci.yml`) для автоматической проверки качества кода, запуска автотестов и короткого обучения (`smoke-train`) на датасете Wine Quality с логированием результатов в **GitLab Model experiments** и регистрацией модели версии **`0.1.0`** в **GitLab Model registry**.

- **Репозиторий GitLab:** `https://gitlab.com/monytor.system/ml-hw`
- **Успешный pipeline:** [Pipeline #3140408778](https://gitlab.com/monytor.system/ml-hw/-/pipelines/3140408778) (`lint` → `test` → `smoke-train`, duration `2m 43s`)
- **Job `smoke-train`:** [Job #18549322170](https://gitlab.com/monytor.system/ml-hw/-/jobs/18549322170)
- **Model Registry (`wine-quality-rf` v`0.1.0`):** [Version 0.1.0](https://gitlab.com/monytor.system/ml-hw/-/ml/models/3009251/versions/3027991)

### Метрики `smoke-train`
- `MSE`: `0.4644`
- `RMSE`: `0.6815`
- `MAE`: `0.529`
- `R²`: `0.4005`

---

## 2. Структура GitLab CI и воспроизводимость

В файле `.gitlab-ci.yml` настроены три последовательных stage с явными зависимостями (`needs`), исключающими запуск обучения при падении линтера или тестов:

1. **`lint`** (`stage: lint`):
   - `uv run ruff check .`
   - `uv run ruff format --check .`
2. **`test`** (`stage: test`, `needs: [lint]`):
   - `uv run pytest -v`
3. **`smoke-train`** (`stage: train`, `needs: [test]`):
   - `uv run python -m src.get_data`
   - `uv run python -m src.prepare`
   - `uv run python -m src.smoke_train`
   - Сохраняет `artifacts/metrics.json` как CI artifact (`expire_in: 30 days`).

### Воспроизводимость и безопасность
- В CI используется образ `ghcr.io/astral-sh/uv:0.13.9-python3.11-bookworm-slim` и команда `uv sync --locked --all-extras`, что гарантирует полное совпадение версий Python и всех зависимостей из `uv.lock` с локальным окружением.
- Все команды в jobs идентичны локальным командам запуска.
- Подключение к GitLab MLflow backend осуществляется через защищённые CI/CD Variables **`MLFLOW_TRACKING_URI`** и **`MLFLOW_TRACKING_TOKEN`** (masked); токены и секреты не хранятся в репозитории.

---

## 3. Автотесты и Quality Gate

Добавлены содержательные unit-тесты на `pytest` для данных и обучения:
- **`tests/test_data.py`:**
  - проверка успешной валидации схемы и размера исходного CSV (`test_validate_dataset_passes_valid_csv`);
  - проверка отклонения датасета с отсутствующими колонками (`test_validate_dataset_raises_on_missing_columns`);
  - проверка дедупликации, кодирования `is_red` и стратифицированного разбиения (`test_prepare_data_deduplicates_and_splits`);
  - проверка отклонения некорректного `prepare.test_size` (`test_load_prepare_params_rejects_invalid_test_size`).
- **`tests/test_training.py`:**
  - проверка валидации гиперпараметров `train.n_estimators` (`test_load_train_params_rejects_invalid_values`);
  - сквозная проверка обучения и оценки с расчётом конечных метрик (`test_train_and_evaluate_pipeline_produces_valid_metrics`);
  - проверка остановки при несовпадении признаков модели и теста (`test_evaluate_model_rejects_feature_mismatch`).

### Проверка Quality Gate
При нарушении правил линтера (`ruff`) или провале теста в `pytest` соответствующий job завершается с ошибкой, pipeline помечается статусом `failed`, а job `smoke-train` не запускается. После исправления ошибки pipeline успешно проходит все 3 stage.

---

## 4. Скриншоты работы GitLab CI, MLflow и Model Registry

### 1. Успешный GitLab CI pipeline (`lint` → `test` → `smoke-train`)
![Успешный GitLab CI pipeline](screenshots/hw5_01_pipeline.png)

### 2. GitLab Model experiments: run, параметры, метрики и связь с CI job
![GitLab experiment run](screenshots/hw5_02_experiment_run.png)

### 3. Артефакты CI (`artifacts/metrics.json`) и модели
![CI artifacts и артефакты модели](screenshots/hw5_03_artifacts.png)

### 4. Зарегистрированная модель версии `0.1.0` в GitLab Model registry
![Модель 0.1.0 в GitLab Model registry](screenshots/hw5_04_model_registry.png)

---

## 5. Проверка критериев оценивания (12/12 баллов)

1. **Quality gate (3 балла):** Pipeline завершается ошибкой при падении `lint` или `test` и успешно проходит после исправления.
2. **GitLab MLflow (3 балла):** `smoke-train` через `MLFLOW_TRACKING_URI` / `MLFLOW_TRACKING_TOKEN` создаёт run с параметрами, метриками, моделью и тегом `gitlab.CI_JOB_ID`.
3. **Model registry (2 балла):** Модель `wine-quality-rf` версии `0.1.0` зарегистрирована в GitLab Model registry и содержит модель, метрики и описание датасета Wine Quality.
4. **Воспроизводимость (2 балла):** Локально и в CI используются одинаковые команды и зафиксированные версии из `uv.lock`.
5. **Структура pipeline (1 балл):** Зависимости `stages` и `needs` исключают запуск `smoke-train` при провале `lint` или `test`.
6. **Отчёт (1 балл):** В `README.md` добавлена ссылка на последний успешный pipeline, а в отчёте показаны pipeline, experiment run, метрики, артефакты и версия `0.1.0` в Model registry.
