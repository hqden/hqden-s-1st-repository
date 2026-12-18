import sqlite3
import time
from pathlib import Path
import pandas as pd

CLEAN_PARQUET = Path("data/processed/us_accidents_clean.parquet")
SCHEMA_SQL = Path("sql/schema_sqlite.sql")
DB_PATH = Path("data/processed/us_accidents.db")

if DB_PATH.exists():
    DB_PATH.unlink()

print("1. Чтение очищенного Parquet...")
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
print(f"Загружено строк: {len(df)}")

conn = sqlite3.connect(DB_PATH)
conn.execute("PRAGMA foreign_keys = ON;")
conn.executescript(SCHEMA_SQL.read_text(encoding="utf-8"))

t0 = time.perf_counter()

print("2. Заполнение справочников (3НФ)...")
# states
states = df["State"].dropna().astype(str).unique()
state_df = pd.DataFrame({"state_code": sorted(states)})
state_df.to_sql("states", conn, if_exists="append", index=False)
state_map = dict(conn.execute("SELECT state_code, state_id FROM states").fetchall())

# weather_conditions
weathers = df["Weather_Condition"].dropna().astype(str).unique()
weather_df = pd.DataFrame({"condition_name": sorted(weathers)})
weather_df.to_sql("weather_conditions", conn, if_exists="append", index=False)
weather_map = dict(
    conn.execute("SELECT condition_name, weather_id FROM weather_conditions").fetchall()
)

# cities
cities_df = df[["City", "State"]].dropna(subset=["City"]).drop_duplicates().copy()
cities_df["city_name"] = cities_df["City"].astype(str)
cities_df["state_id"] = cities_df["State"].astype(str).map(state_map)
cities_df[["city_name", "state_id"]].drop_duplicates().to_sql(
    "cities", conn, if_exists="append", index=False
)
city_rows = conn.execute("SELECT city_name, state_id, city_id FROM cities").fetchall()
city_map = {(c, s): cid for c, s, cid in city_rows}

print("3. Пакетная загрузка таблицы accidents...")
acc = pd.DataFrame(
    {
        "id": df["ID"].astype(str),
        "source": df["Source"].astype(str),
        "severity": df["Severity"].astype("int8"),
        "start_time": df["Start_Time"].astype(str),
        "end_time": df["End_Time"].astype(str),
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

acc.to_sql("accidents", conn, if_exists="append", index=False, chunksize=50_000)
conn.commit()
load_time = time.perf_counter() - t0
db_mb = DB_PATH.stat().st_size / (1024**2)

print("\n4. Контрольные запросы (до индекса)...")
t1 = time.perf_counter()
cnt = conn.execute("SELECT COUNT(*) FROM accidents").fetchone()[0]
t_count = time.perf_counter() - t1

t1 = time.perf_counter()
agg = conn.execute("""
    SELECT s.state_code, COUNT(*) AS total, AVG(a.severity) AS avg_sev
    FROM accidents a
    JOIN cities c ON a.city_id = c.city_id
    JOIN states s ON c.state_id = s.state_id
    GROUP BY s.state_code
    ORDER BY total DESC
    LIMIT 5
""").fetchall()
t_agg = time.perf_counter() - t1

q_date = """
    SELECT COUNT(*) FROM accidents
    WHERE start_time >= '2022-01-01' AND start_time < '2023-01-01'
"""
t1 = time.perf_counter()
cnt_2022 = conn.execute(q_date).fetchone()[0]
t_date_no_idx = time.perf_counter() - t1

print("5. Создание индекса на start_time...")
t1 = time.perf_counter()
conn.execute("CREATE INDEX idx_accidents_start_time ON accidents(start_time);")
conn.commit()
t_idx = time.perf_counter() - t1

t1 = time.perf_counter()
cnt_2022_idx = conn.execute(q_date).fetchone()[0]
t_date_idx = time.perf_counter() - t1

conn.close()

print("\n--- ИТОГИ SQLITE (для Таблицы 9) ---")
print(f"Время загрузки, с:                    {load_time:.2f}")
print(f"Объём БД, МБ:                         {db_mb:.2f}")
print(f"Всего записей:                        {cnt}")
print(f"Запрос с агрегированием, с:           {t_agg:.3f}")
print(f"Выборка за 2022 без индекса, с:       {t_date_no_idx:.3f} (строк: {cnt_2022})")
print(f"Создание индекса, с:                  {t_idx:.2f}")
print(f"Выборка за 2022 с индексом, с:        {t_date_idx:.3f} (строк: {cnt_2022_idx})")
print("\nТоп-5 штатов:", agg)
