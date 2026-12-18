CREATE TABLE IF NOT EXISTS states (
    state_id SERIAL PRIMARY KEY,
    state_code VARCHAR(8) NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS cities (
    city_id SERIAL PRIMARY KEY,
    city_name VARCHAR(128) NOT NULL,
    state_id INTEGER REFERENCES states(state_id),
    UNIQUE(city_name, state_id)
);

CREATE TABLE IF NOT EXISTS weather_conditions (
    weather_id SERIAL PRIMARY KEY,
    condition_name VARCHAR(128) NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS accidents (
    id VARCHAR(32) PRIMARY KEY,
    source VARCHAR(32),
    severity SMALLINT NOT NULL,
    start_time TIMESTAMP,
    end_time TIMESTAMP,
    start_lat REAL,
    start_lng REAL,
    distance_mi REAL,
    temperature_f REAL,
    humidity_pct REAL,
    pressure_in REAL,
    visibility_mi REAL,
    city_id INTEGER REFERENCES cities(city_id),
    weather_id INTEGER REFERENCES weather_conditions(weather_id)
);