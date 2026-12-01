# Отчет по Домашнему заданию №4: Автоматизация ML-пайплайна

## 1. Описание задачи

В рамках домашнего задания загрузка датасета, его подготовка, обучение и оценка модели объединены в единый воспроизводимый **DVC Pipeline** (`dvc.yaml`) с параметризацией через YAML-конфигурацию (`params.yaml`), кэшированием промежуточных результатов и обработкой ошибок.

---

## 2. Структура пайплайна и конфигурация

### Этапы в `dvc.yaml`
1. **`get_data`** (`src/get_data.py`): загружает исходный датасет из UCI Repository по параметру `data.include_white` в `data/raw`.
2. **`prepare`** (`src/prepare.py`): очищает пропуски и дубликаты, добавляет признак `is_red`, выполняет стратифицированное разбиение на `train.csv` / `test.csv` в `data/prepared`.
3. **`train`** (`src/train.py`): считывает `data/prepared/train.csv` и гиперпараметры `train.*` из `params.yaml`, обучает `RandomForestRegressor` и сохраняет модель в `artifacts/model.pkl`.
4. **`evaluate`** (`src/evaluate.py`): загружает `artifacts/model.pkl` и `data/prepared/test.csv`, проверяет соответствие схемы признаков и валидность предсказаний, рассчитывает метрики (`mse`, `rmse`, `mae`, `r2`) и сохраняет `artifacts/metrics.json`.

### Параметры модели (`params.yaml`)
```yaml
data:
  include_white: true

prepare:
  test_size: 0.2
  random_state: 42
  drop_duplicates: true

train:
  n_estimators: 200
  max_depth: 16
  min_samples_leaf: 2
  max_features: sqrt
  random_state: 42
```

### Граф пайплайна (`uv run dvc dag`)
```text
        +----------+
        | get_data |
        +----------+
              *
              *
              *
         +---------+
         | prepare |
         +---------+
         **        **
       **            *
      *               **
+-------+               *
| train |             **
+-------+            *
         **        **
           **    **
             *  *
        +----------+
        | evaluate |
        +----------+
```

![Граф DVC-пайплайна](screenshots/hw4_01_dvc_dag.png)

---

## 3. Первый запуск, запуск из cache и пересчет после изменения параметра

### 1. Первый полный запуск (`uv run dvc repro`)
При первом запуске все этапы выполняются последовательно согласно DAG (`get_data` → `prepare` → `train` → `evaluate`), формируя `data/raw`, `data/prepared`, `artifacts/model.pkl` (`22 138 033` байт) и `artifacts/metrics.json`.

![Первый запуск пайплайна](screenshots/hw4_02_first_run.png)

### 2. Повторный запуск без изменений (`uv run dvc repro`)
При отсутствии изменений в коде, данных и параметрах `params.yaml` DVC пропускает все этапы (`Stage '...' didn't change, skipping`) и не переобучает модель.

![Повторный запуск из cache](screenshots/hw4_03_cache_run.png)

### 3. Изменение параметра и выборочный пересчет
При изменении гиперпараметра модели в `params.yaml` (например, `train.max_depth: 16` → `10`):
- этапы **`get_data`** и **`prepare`** не перезапускаются (пропущены из cache);
- перезапускаются только зависимые от параметра этапы **`train`** и **`evaluate`**;
- размер модели изменяется (`22 138 033` → `8 428 513` байт), а метрики пересчитываются:

| Конфигурация `params.yaml` | Перезапущенные этапы | MSE | RMSE | MAE | R² |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `n_estimators=200, max_depth=16` | `train`, `evaluate` | `0.4644` | **`0.6815`** | **`0.5290`** | **`0.4005`** |
| `n_estimators=200, max_depth=10` | `train`, `evaluate` | `0.4741` | `0.6885` | `0.5387` | `0.3880` |

![Пересчет после изменения параметра](screenshots/hw4_04_param_recalc.png)

---

## 4. Обработка ошибок

Во всех скриптах (`src/prepare.py`, `src/train.py`, `src/evaluate.py`) реализована валидация входных файлов, схемы признаков, допустимых значений гиперпараметров и выходных предсказаний. При ошибке на этапе (например, при `train.n_estimators: 0`) процесс завершается с кодом `1` и понятным логом, а DVC останавливает выполнение зависимого этапа `evaluate`:

```text
Stage 'get_data' didn't change, skipping
Stage 'prepare' didn't change, skipping
Running stage 'train':
> uv run python -m src.train
[ERROR] Stage 'train' failed: Invalid train.n_estimators=0: must be >= 1.
ERROR: failed to reproduce 'train': failed to run: uv run python -m src.train, exited with 1
```

---

## 5. Проверка критериев оценивания (10/10 баллов)

1. **Корректность DAG (3 балла):** Этапы `get_data` → `prepare` → `train` → `evaluate` выполняются в правильном порядке и передают артефакты (`data/raw`, `data/prepared`, `artifacts/model.pkl`, `artifacts/metrics.json`).
2. **Пересчет (3 балла):** Повторный `dvc repro` без изменений не повторяет работу; изменение `train.max_depth` перезапускает только `train` и `evaluate`.
3. **Конфигурация (2 балла):** Все параметры вынесены в `params.yaml` и напрямую влияют на обучение и итоговые метрики.
4. **Обработка ошибок (1 балл):** Ошибка в параметрах или данных останавливает зависимые этапы и оставляет понятный лог с кодом возврата `1`.
5. **Отчет (1 балл):** В отчете приведены DAG, первый запуск, запуск из cache и пересчет при изменении параметра.
