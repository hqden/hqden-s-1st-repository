import io
import os
import time
from pathlib import Path

import pandas as pd
import psycopg2
from dotenv import load_dotenv

load_dotenv()

CLEAN_PARQUET = Path("data/processed/us_accidents_clean.parquet")
SCHEMA_SQL = Path("sql/schema_postgres.sql")

conn = psycopg2.connect(
    host=os.getenv("PG_HOST", "localhost"),
    port=os.getenv("PG_PORT", "5432"),
    dbname=os.getenv("PG_DB", "us_accidents"),
    user=os.getenv("PG_USER", "postgres"),
    password=os.getenv("PG_PASSWORD", ""),
)
conn.autocommit = False
cur = conn.cursor()

print("1. Создание схемы (3НФ)...")
cur.execute(SCHEMA_SQL.read_text(encoding="utf-8"))
cur.execute(
    "TRUNCATE TABLE accidents, cities, weather_conditions, states RESTART IDENTITY CASCADE;"
)
conn.commit()

print("2. Чтение очищенного Parquet...")
cols = [
    "ID",
    "Source",
    "Severity",
    "Start_Time",
    "End_Time",
    "Start_Lat",
    "Start_Lng",
    "Distance(mi)",
    "City",
    "State",
    "Temperature(F)",
    "Humidity(%)",
    "Pressure(in)",
    "Visibility(mi)",
    "Weather_Condition",
]
df = pd.read_parquet(CLEAN_PARQUET, columns=cols)
print(f"Прочитано строк: {len(df)}")

t0 = time.perf_counter()

print("3. Заполнение справочников (states, weather_conditions, cities)...")
# states
states = sorted(df["State"].dropna().astype(str).unique())
cur.executemany(
    "INSERT INTO states (state_code) VALUES (%s) ON CONFLICT (state_code) DO NOTHING",
    [(s,) for s in states],
)
cur.execute("SELECT state_code, state_id FROM states")
state_map = dict(cur.fetchall())

# weather_conditions
weathers = sorted(df["Weather_Condition"].dropna().astype(str).unique())
cur.executemany(
    "INSERT INTO weather_conditions (condition_name) VALUES (%s) ON CONFLICT (condition_name) DO NOTHING",
    [(w,) for w in weathers],
)
cur.execute("SELECT condition_name, weather_id FROM weather_conditions")
weather_map = dict(cur.fetchall())

# cities
cities_df = df[["City", "State"]].dropna(subset=["City"]).drop_duplicates()
city_pairs = []
for c, s in zip(cities_df["City"].astype(str), cities_df["State"].astype(str)):
    city_pairs.append((c, state_map.get(s)))
city_pairs = list(set(city_pairs))
cur.executemany(
    "INSERT INTO cities (city_name, state_id) VALUES (%s, %s) ON CONFLICT (city_name, state_id) DO NOTHING",
    city_pairs,
)
cur.execute("SELECT city_name, state_id, city_id FROM cities")
city_map = {(c, s): cid for c, s, cid in cur.fetchall()}
conn.commit()

print("4. Потоковая загрузка таблицы accidents через COPY...")
acc = pd.DataFrame(
    {
        "id": df["ID"].astype(str),
        "source": df["Source"].astype(str),
        "severity": df["Severity"].astype("int8"),
        "start_time": df["Start_Time"],
        "end_time": df["End_Time"],
        "start_lat": df["Start_Lat"],
        "start_lng": df["Start_Lng"],
        "distance_mi": df["Distance(mi)"],
        "temperature_f": df["Temperature(F)"],
        "humidity_pct": df["Humidity(%)"],
        "pressure_in": df["Pressure(in)"],
        "visibility_mi": df["Visibility(mi)"],
        "city_id": [
            city_map.get((c, state_map.get(s)))
            for c, s in zip(df["City"].astype(str), df["State"].astype(str))
        ],
        "weather_id": df["Weather_Condition"].astype(str).map(weather_map),
    }
)
acc["city_id"] = acc["city_id"].astype("Int64")
acc["weather_id"] = acc["weather_id"].astype("Int64")
buf = io.StringIO()
acc.to_csv(buf, index=False, header=False, na_rep="\\N")
buf.seek(0)
cur.copy_from(buf, "accidents", sep=",", null="\\N", columns=list(acc.columns))
conn.commit()

load_time = time.perf_counter() - t0

cur.execute("SELECT pg_database_size(current_database()) / (1024.0 * 1024.0)")
db_mb = float(cur.fetchone()[0])

print("\n5. Контрольные запросы (до индекса)...")
t1 = time.perf_counter()
cur.execute("SELECT COUNT(*) FROM accidents")
cnt = cur.fetchone()[0]
t_count = time.perf_counter() - t1

t1 = time.perf_counter()
cur.execute("""
    SELECT s.state_code, COUNT(*) AS total, AVG(a.severity) AS avg_sev
    FROM accidents a
    JOIN cities c ON a.city_id = c.city_id
    JOIN states s ON c.state_id = s.state_id
    GROUP BY s.state_code
    ORDER BY total DESC
    LIMIT 5
""")
agg = cur.fetchall()
t_agg = time.perf_counter() - t1

q_date = """
    SELECT COUNT(*) FROM accidents
    WHERE start_time >= '2022-01-01' AND start_time < '2023-01-01'
"""
t1 = time.perf_counter()
cur.execute(q_date)
cnt_2022 = cur.fetchone()[0]
t_date_no_idx = time.perf_counter() - t1

print("6. Создание индекса на start_time...")
t1 = time.perf_counter()
cur.execute(
    "CREATE INDEX IF NOT EXISTS idx_accidents_start_time ON accidents(start_time)"
)
conn.commit()
t_idx = time.perf_counter() - t1

t1 = time.perf_counter()
cur.execute(q_date)
cnt_2022_idx = cur.fetchone()[0]
t_date_idx = time.perf_counter() - t1

cur.close()
conn.close()

print("\n--- ИТОГИ POSTGRESQL (для Таблицы 9) ---")
print(f"Время загрузки (COPY), с:             {load_time:.2f}")
print(f"Объём БД, МБ:                         {db_mb:.2f}")
print(f"Всего записей:                        {cnt}")
print(f"Запрос с агрегированием, с:           {t_agg:.3f}")
print(f"Выборка за 2022 без индекса, с:       {t_date_no_idx:.3f} (строк: {cnt_2022})")
print(f"Создание индекса, с:                  {t_idx:.2f}")
print(f"Выборка за 2022 с индексом, с:        {t_date_idx:.3f} (строк: {cnt_2022_idx})")
print("\nТоп-5 штатов:", agg)
