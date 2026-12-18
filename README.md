# Анализ данных о ДТП в США (US Accidents) — ЛР1–ЛР4

Учебный проект по дисциплине «Введение в анализ данных и программирование на Python». Выполнен полный цикл работы с данными: очистка и загрузка в СУБД (SQLite и PostgreSQL в 3НФ), разведочный анализ (EDA), построение признаков и обучение моделей, а также развёртывание клиент-серверного приложения (REST API на FastAPI + окно на Tkinter).

## Требования
- **Python:** 3.12.14
- **Менеджер пакетов:** Poetry
- **СУБД:** SQLite (встроенный) и PostgreSQL 19 (для загрузки в серверную БД)
- **Основные библиотеки:** pandas, polars, pyarrow, sqlalchemy, psycopg2-binary, python-dotenv, scikit-learn, joblib, fastapi, uvicorn, httpx, pytest
- На Linux дополнительно для окна Tkinter: `sudo apt install python3-tk`

## Структура проекта
```text
├── data/               # Данные (не попадают в Git)
│   ├── raw/            # Исходный US_Accidents_March23.csv (~2.9 ГБ)
│   ├── interim/        # Промежуточные файлы (source.parquet, срезы)
│   └── processed/      # Очищенные данные, features.parquet и база SQLite
├── models/             # Обученные модели и importance.json (не попадают в Git)
├── plots/              # Графики EDA (ЛР2)
├── docs/               # ER-диаграмма, скриншоты и материалы для отчёта
├── notebooks/          # Jupyter-блокноты (00_colab_overview, 01_overview, 03_eda)
├── sql/                # DDL-скрипты схем БД (3НФ)
│   ├── schema_sqlite.sql
│   └── schema_postgres.sql
├── src/                # Исходный код и модули
│   ├── api/            # Сервис FastAPI (config.py, schemas.py, service.py, main.py)
│   ├── desktop/        # Клиент Tkinter (client.py, app.py)
│   ├── config.py
│   ├── cleaning.py
│   ├── optimize_types.py
│   ├── benchmark_formats.py
│   ├── benchmark_pandas_polars.py
│   ├── pipeline.py
│   ├── load_sqlite.py
│   ├── load_postgres.py
│   └── eda.py
├── tests/              # Автотесты сервиса (conftest.py, test_api.py)
├── .env.example        # Шаблон переменных окружения для PostgreSQL
├── DATASET.md          # Паспорт набора данных
├── pyproject.toml      # Конфигурация Poetry и зависимости
└── poetry.lock         # Зафиксированные версии пакетов
```

## Развёртывание окружения
```powershell
# 1. Клонировать репозиторий
git clone https://github.com/hqden/hqden-s-1st-repository.git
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

## Данные и модели
Исходные данные и файлы моделей не хранятся в репозитории.
1. Поместите исходный файл `US_Accidents_March23.csv` в `data/raw/`.
2. Выполните этапы ЛР1–ЛР3 для получения `data/processed/us_accidents_clean.parquet`, витрины `data/processed/features.parquet` (200 000 строк, 27 признаков + 3 служебных/целевых столбца), моделей `models/classifier.joblib`, `models/regressor.joblib` и файла важности признаков `models/importance.json`.

Для сервиса FastAPI (ЛР4) по условию выбора лучшей модели относительно baseline подходит **`models/classifier.joblib`** (RandomForest, **F1 macro 0.8610** против baseline **0.3660**).

## Основные этапы и результаты

### ЛР1. Обработка и очистка данных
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
- **Оптимизация типов:** потребление памяти снижено на **54.1%**.
- **Сравнение pandas и polars:** на цепочке операций в ленивом режиме (`scan_parquet` → фильтр → группировка → сортировка) `polars` отработал за **0.036 с** против **1.865 с** у `pandas` (ускорение **52.41x**).
- **SQLite vs PostgreSQL (7 728 394 строк, 3НФ):**
  - SQLite: загрузка **71.20 с**, объём **1065.64 МБ**, агрегирование **5.633 с**, выборка за 2022 г. с индексом **0.095 с** (без индекса **1.016 с**).
  - PostgreSQL: загрузка (COPY) **237.90 с**, объём **1218.74 МБ**, агрегирование **0.819 с**, выборка за 2022 г. с индексом **0.254 с** (без индекса **0.369 с**).

### ЛР2. Разведочный анализ данных (EDA)
Логика расчётов вынесена в `src/eda.py`, визуализации и отчёт формируются в `notebooks/03_eda.ipynb` (графики сохраняются в `plots/`) на основе `us_accidents_clean.parquet` по столбцам `Distance(mi)`, `Start_Time`, `State`:
- **Распределение `Distance(mi)`:** сильная правосторонняя асимметрия (медиана ~**0.03 миль**, среднее ~**0.56 миль**).
- **Динамика по времени:** рост числа ДТП с 2016 г. с провалом в середине 2020 г. и пиком около **197 000** инцидентов в месяц в 2022 г.
- **Группировка по штатам:** наибольшие медианы `Distance(mi)` у штатов OR и MN (~**0.23 миль**), у десяти штатов медиана равна **0**.
- **Аномалии и бенчмарк:** сравнены правила IQR и 3-sigma; векторизация в `NumPy` на срезе 200 000 строк оказалась быстрее цикла Python примерно в **17.7x**.

### ЛР3. Построение признаков и обучение моделей
Собрана витрина `data/processed/features.parquet` (27 отобранных признаков и 3 служебных/целевых столбца; 13 столбцов отсеяно по корреляции и константности). Топ признаков сохранён в `models/importance.json` (`has_route`, `has_exit`, `Start_Lng`, `Start_Lat`, `city_freq` и др.).
- **Классификация (`Severity >= 3`, F1 macro):**
  - Baseline: **0.3660**
  - Logistic Regression: **0.7680**
  - **RandomForest: 0.8610** (лучшая модель по выигрышу над baseline)
- **Регрессия (`Distance(mi)`, MAE):**
  - Baseline (медиана): **0.0750**
  - Ridge: **0.1319**
  - RandomForest: **0.2162**

### ЛР4. REST API и десктопное приложение

**1. Запуск REST API (FastAPI):**
```powershell
poetry run uvicorn src.api.main:app --reload
```
Интерактивная документация Swagger UI доступна по адресу: `[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)`

**2. Запуск десктопного окна (Tkinter)** — во втором окне терминала:
```powershell
poetry run python -m src.desktop.app
```
Адрес сервера можно переопределить через переменную окружения `API_URL` (по умолчанию `[http://127.0.0.1:8000](http://127.0.0.1:8000)`).

**3. Запуск тестов:**
```powershell
poetry run python -m pytest -q
```

## Частые ошибки (ЛР4)
- **ModuleNotFoundError: No module named 'src' при pytest** — запускайте тесты командой `poetry run python -m pytest -q` (или добавьте `[tool.pytest.ini_options]` с `pythonpath = ["."]` в `pyproject.toml`).
- **Порт 8000 занят** — закройте предыдущий процесс `uvicorn` или запустите на другом порту (`--port 8001` и передайте `$env:API_URL="[http://127.0.0.1:8001](http://127.0.0.1:8001)"`).
- **Модель не загружена (код 503)** — проверьте наличие файла модели в `models/` и путь `MODEL_PATH` в `src/api/config.py`.
- **Окно не открывается на Linux** — установите пакет `python3-tk`.