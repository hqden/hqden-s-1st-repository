# Лабораторная работа № 1: Обработка и очистка данных (US Accidents)

Учебный проект по дисциплине «Введение в анализ данных и программирование на Python». Выполнен полный цикл подготовки данных: от развёртывания окружения и сериализации исходного CSV-файла до очистки, бенчмарков производительности и загрузки в реляционные СУБД (SQLite и PostgreSQL) в третьей нормальной форме (3НФ).

## Требования
- **Python:** 3.12.14
- **Менеджер пакетов:** Poetry
- **СУБД:** SQLite (встроенный) и PostgreSQL 19 (для загрузки в серверную БД)
- **Основные библиотеки:** pandas, polars, pyarrow, sqlalchemy, psycopg2-binary, python-dotenv

## Структура проекта
```text
├── data/               # Данные (не попадают в Git)
│   ├── raw/            # Исходный US_Accidents_March23.csv (~2.9 ГБ)
│   ├── interim/        # Промежуточные файлы (source.parquet, срезы)
│   └── processed/      # Очищенные данные и база SQLite
├── docs/               # ER-диаграмма и материалы для отчёта
├── notebooks/          # Jupyter-блокноты (00_colab_overview, 01_overview)
├── sql/                # DDL-скрипты схем БД (3НФ)
│   ├── schema_sqlite.sql
│   └── schema_postgres.sql
├── src/                # Исходный код и модули
│   ├── config.py
│   ├── cleaning.py
│   ├── optimize_types.py
│   ├── benchmark_formats.py
│   ├── benchmark_pandas_polars.py
│   ├── pipeline.py
│   ├── load_sqlite.py
│   └── load_postgres.py
├── .env.example        # Шаблон переменных окружения для PostgreSQL
├── DATASET.md          # Паспорт набора данных
├── pyproject.toml      # Конфигурация Poetry и зависимости
└── poetry.lock         # Зафиксированные версии пакетов
```

## Развёртывание окружения
```powershell
# 1. Клонировать репозиторий
git clone [https://github.com/hqden/hqden-s-1st-repository.git](https://github.com/hqden/hqden-s-1st-repository.git)
cd hqden-s-1st-repository

# 2. Установить зависимости через Poetry
poetry install

# 3. Активировать окружение
poetry shell
```

Для работы с **PostgreSQL** скопируйте `.env.example` в `.env` и заполните свои реквизиты подключения:
```env
PG_HOST=localhost
PG_PORT=5432
PG_DB=us_accidents
PG_USER=postgres
PG_PASSWORD=your_password_here
SQLITE_PATH=data/processed/us_accidents.db
```

## Запуск основных этапов
```powershell
# Сквозной CLI-конвейер (на отладочном срезе)
python src/pipeline.py --sample --output data/interim/sample_clean.parquet

# Бенчмарк pandas vs polars
python src/benchmark_pandas_polars.py

# Загрузка в SQLite (3НФ) и замер запросов
python src/load_sqlite.py

# Загрузка в PostgreSQL (3НФ, COPY) и замер запросов
python src/load_postgres.py
```

## Основные результаты
- **Оптимизация типов:** потребление памяти снижено на **54.1%**.
- **Сравнение pandas и polars:** на цепочке операций в ленивом режиме (`scan_parquet` → фильтр → группировка → сортировка) `polars` отработал за **0.036 с** против **1.865 с** у `pandas` (ускорение **52.41x**).
- **SQLite vs PostgreSQL (7 728 394 строк, 3НФ):**
  - SQLite: загрузка **71.20 с**, объём **1065.64 МБ**, агрегирование **5.633 с**, выборка за 2022 г. с индексом **0.095 с** (без индекса **1.016 с**).
  - PostgreSQL: загрузка (COPY) **237.90 с**, объём **1218.74 МБ**, агрегирование **0.819 с**, выборка за 2022 г. с индексом **0.254 с** (без индекса **0.369 с**).