CREATE TABLE IF NOT EXISTS states (
    state_id INTEGER PRIMARY KEY AUTOINCREMENT,
    state_code TEXT NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS cities (
    city_id INTEGER PRIMARY KEY AUTOINCREMENT,
    city_name TEXT NOT NULL,
    state_id INTEGER,
    UNIQUE(city_name, state_id),
    FOREIGN KEY (state_id) REFERENCES states(state_id)
);

CREATE TABLE IF NOT EXISTS weather_conditions (
    weather_id INTEGER PRIMARY KEY AUTOINCREMENT,
    condition_name TEXT NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS accidents (
    id TEXT PRIMARY KEY,
    source TEXT,
    severity INTEGER NOT NULL,
    start_time TEXT,
    end_time TEXT,
    start_lat REAL,
    start_lng REAL,
    distance_mi REAL,
    temperature_f REAL,
    humidity_pct REAL,
    pressure_in REAL,
    visibility_mi REAL,
    city_id INTEGER,
    weather_id INTEGER,
    FOREIGN KEY (city_id) REFERENCES cities(city_id),
    FOREIGN KEY (weather_id) REFERENCES weather_conditions(weather_id)
);