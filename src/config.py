from pathlib import Path

RAW_CSV = Path("data/raw/US_Accidents_March23.csv")
INTERIM_PARQUET = Path("data/interim/source.parquet")
PROCESSED_PARQUET = Path("data/processed/us_accidents_opt.parquet")

DATE_COLS = [
    "Start_Time",
    "End_Time",
    "Weather_Timestamp",
]

CATEGORY_COLS = [
    "Source",
    "City",
    "County",
    "State",
    "Timezone",
    "Airport_Code",
    "Wind_Direction",
    "Weather_Condition",
    "Sunrise_Sunset",
    "Civil_Twilight",
    "Nautical_Twilight",
    "Astronomical_Twilight",
]

FLOAT32_COLS = [
    "Start_Lat",
    "Start_Lng",
    "End_Lat",
    "End_Lng",
    "Distance(mi)",
    "Temperature(F)",
    "Wind_Chill(F)",
    "Humidity(%)",
    "Pressure(in)",
    "Visibility(mi)",
    "Wind_Speed(mph)",
    "Precipitation(in)",
]

DROP_COLS = [
    "Country",
    "Turning_Loop",
]
