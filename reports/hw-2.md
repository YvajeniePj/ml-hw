# Отчет по Домашнему заданию №2: Версионирование данных (DVC)

## 1. Описание задачи

В рамках домашнего задания добавлено версионирование исходного и подготовленного датасетов Wine Quality с помощью **DVC**, настроен DVC pipeline (`dvc.yaml`), удаленное хранилище (DVC remote) и две воспроизводимые версии данных с Git-тегами **`data-v1`** и **`data-v2`**.

Подробное описание источника, лицензии, признаков и целевой переменной вынесено в [data/README.md](../data/README.md).

---

## 2. Что было сделано

1. **Инициализация DVC и настройка remote без секретов:**
   - Выполнен `uv run dvc init`.
   - Настроен локальный DVC remote (`local_remote`, относительный путь `../../dvc-storage`, без секретов и абсолютных путей пользователя в `.dvc/config`).
   - В `.gitignore` исключены директории `/data/raw` и `/data/prepared` — сами файлы данных не попадают в Git, в Git хранятся только метаданные (`dvc.yaml`, `dvc.lock`, `params.yaml`, `.dvc/config`).

2. **DVC-пайплайн (`dvc.yaml`):**
   - Этап **`get_data`**: вызывает `uv run python -m src.get_data`, зависит от `src/get_data.py` и параметра `data.include_white` в `params.yaml`, сохраняет исходные данные как DVC output (`data/raw`).
   - Этап **`prepare`**: вызывает `uv run python -m src.prepare`, зависит от `data/raw`, `src/prepare.py` и параметров `prepare.*` (`test_size`, `random_state`, `drop_duplicates`), удаляет дубликаты, добавляет признак `is_red`, разбивает данные на `train.csv` / `test.csv` со стратификацией по `quality` и сохраняет результат в `data/prepared`.

3. **Две версии данных и трассируемость в Git:**
   - **`data-v1`** (`data.include_white: false`): только красное вино (`winequality-red.csv`), 1 599 сырых строк -> 1 359 подготовленных строк (`train`: 1 087, `test`: 272).
   - **`data-v2`** (`data.include_white: true`): красное + белое вино (`winequality-red.csv` + `winequality-white.csv`), 6 497 сырых строк -> 5 320 подготовленных строк (`train`: 4 256, `test`: 1 064).
   - Обе версии воспроизведены через `dvc repro`, отправлены в хранилище через `dvc push` и зафиксированы Git-тегами `data-v1` и `data-v2`.

---

## 3. DVC DAG, remote и status

### Конфигурация remote (`.dvc/config`)
```ini
[core]
    remote = local_remote
['remote "local_remote"']
    url = ../../dvc-storage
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
```

![DVC DAG](screenshots/hw2_01_dvc_dag.png)

![DVC remote без секретов и status](screenshots/hw2_02_dvc_remote_status.png)

---

## 4. Проверка восстановления из remote (`dvc pull`) и переключения версий (`data-v1` / `data-v2`)

### Проверка восстановления отсутствующих данных
После полного удаления локальных данных и кэша (`Remove-Item -Recurse -Force data\raw, data\prepared, .dvc\cache`) команда `uv run dvc pull` загрузила недостающие файлы из `local_remote` (`8 files fetched and 6 files added`) и полностью восстановила `data/raw` и `data/prepared`.

![Восстановление данных через dvc pull](screenshots/hw2_03_dvc_pull_restore.png)

### Переключение между `data-v1` и `data-v2`

| Версия (Git-тег) | Состояние `data/raw` | `raw_rows` | `duplicates_removed` | `prepared_rows` | `train_rows` / `test_rows` | `red` / `white` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`data-v1`** | `winequality-red.csv` | 1 599 | 240 | 1 359 | 1 087 / 272 | 1 359 / 0 |
| **`data-v2`** | `winequality-red.csv`, `winequality-white.csv` | 6 497 | 1 177 | 5 320 | 4 256 / 1 064 | 1 359 / 3 961 |

![Переключение между версиями data-v1 и data-v2](screenshots/hw2_04_dvc_versions.png)

---

## 5. Проверка критериев оценивания (10/10 баллов)

1. **Восстановление версий (3 балла):** Переключение между тегами `data-v1` и `data-v2` с последующим `dvc checkout` / `dvc pull` восстанавливает разные ожидаемые наборы файлов и статистики (`1 359` vs `5 320` строк).
2. **Воспроизводимость (3 балла):** Команда `uv run dvc repro` с нуля без ручного копирования скачивает исходные файлы (`get_data`) и формирует подготовленные выборки (`prepare`).
3. **Удаленное хранение (2 балла):** После удаления локальных `data/raw`, `data/prepared` и `.dvc/cache` команда `uv run dvc pull` полностью восстанавливает все файлы из `local_remote`.
4. **Трассируемость (1 балл):** Изменения данных отражены в `params.yaml`, `dvc.lock` (md5-хэши, размеры, число файлов) и истории Git с тегами `data-v1` и `data-v2`.
5. **Отчет и схема данных (1 балл):** В [data/README.md](../data/README.md) описаны источник, лицензия, все признаки и целевая переменная; в отчете показаны DAG, remote без секретов, `dvc status`, `dvc pull` и восстановление обеих версий.
