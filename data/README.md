# Описание данных (Wine Quality Dataset)

## Источник и лицензия

- **Название:** Wine Quality Dataset (Cortez et al., 2009)
- **Источник:** [UCI Machine Learning Repository (ID 186)](https://archive.ics.uci.edu/dataset/186/wine+quality)
- **Прямые ссылки загрузки:**
  - Красное вино (`data-v1`): `https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv`
  - Белое вино (добавляется в `data-v2`): `https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-white.csv`
- **Лицензия:** [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/legalcode)

## Версии датасета

| Версия (Git-тег) | Конфигурация | Состав данных | Сырых строк | После очистки дубликатов |
| :--- | :--- | :--- | :---: | :---: |
| **`data-v1`** | `data.include_white: false` | Только красное вино (`winequality-red.csv`) | 1 599 | 1 359 |
| **`data-v2`** | `data.include_white: true` | Красное и белое вино (`winequality-red.csv` + `winequality-white.csv`) | 6 497 | 5 320 |

## Схема данных (признаки и целевая переменная)

В подготовленном датасете (`data/prepared/dataset.csv`, `train.csv`, `test.csv`) имена колонок нормализованы в `snake_case`, удалены дубликаты и добавлен бинарный признак типа вина `is_red`.

### Признаки (12 признаков в prepared-версии)

| Признак | Тип | Описание |
| :--- | :--- | :--- |
| `fixed_acidity` | `float` | Фиксированная кислотность (г/дм³ винной кислоты) |
| `volatile_acidity` | `float` | Летучая кислотность (г/дм³ уксусной кислоты) |
| `citric_acid` | `float` | Лимонная кислота (г/дм³) |
| `residual_sugar` | `float` | Остаточный сахар (г/дм³) |
| `chlorides` | `float` | Хлориды (г/дм³ хлорида натрия) |
| `free_sulfur_dioxide` | `float` | Свободный диоксид серы (мг/дм³) |
| `total_sulfur_dioxide` | `float` | Общий диоксид серы (мг/дм³) |
| `density` | `float` | Плотность (г/см³) |
| `pH` | `float` | Уровень кислотности pH |
| `sulphates` | `float` | Сульфаты (г/дм³ сульфата калия) |
| `alcohol` | `float` | Крепость (% об.) |
| `is_red` | `int` | Признак, добавленный на этапе `prepare`: `1` — красное вино, `0` — белое вино |

### Целевая переменная

| Переменная | Тип | Описание |
| :--- | :--- | :--- |
| `quality` | `int` | Органолептическая оценка качества вина (целое число, шкала от 0 до 10; в данных встречаются значения от 3 до 9) |
