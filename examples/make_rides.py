"""Write rides.csv, an invented bike-share log with realistic flaws.

The data is synthetic: no real riders, stations or trips. The generator is
seeded, so running it again writes the same file.

    python examples/make_rides.py
"""

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

ROWS = 5_000
CITIES = {"Rabat": 0.38, "Lyon": 0.27, "Porto": 0.21, "Turin": 0.14}
WEATHER = {"clear": 0.55, "cloudy": 0.27, "rain": 0.15, "storm": 0.03}
SPEED = {"clear": 15.5, "cloudy": 15.0, "rain": 12.0, "storm": 9.5}


def rides(rows: int = ROWS, seed: int = 11) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    city = rng.choice(list(CITIES), rows, p=list(CITIES.values()))
    weather = rng.choice(list(WEATHER), rows, p=list(WEATHER.values()))
    electric = rng.random(rows) < 0.45

    # Rides follow the season and the two commuting hours.
    day = np.sort(rng.beta(2.2, 1.8, rows) * 364).astype(int)
    hour = np.where(
        rng.random(rows) < 0.55, rng.normal(8.4, 1.1, rows), rng.normal(17.8, 1.6, rows)
    )
    minutes = np.clip(hour, 0, 23.9) * 60
    started = [
        datetime(2024, 1, 1) + timedelta(days=int(d), minutes=int(m))
        for d, m in zip(day, minutes, strict=True)
    ]

    distance = rng.gamma(2.6, 1.35, rows) + 0.4
    speed = np.array([SPEED[name] for name in weather]) + electric * 4.5 + rng.normal(0, 1.6, rows)
    duration = distance / np.clip(speed, 5, None) * 60
    fare = 1.0 + 0.18 * duration + electric * 0.8 + rng.normal(0, 0.25, rows)
    temperature = 14 + 9 * np.sin((day - 100) / 365 * 2 * np.pi) + rng.normal(0, 3, rows)
    rating = rng.choice([5, 4, 3, 2, 1], rows, p=[0.46, 0.31, 0.13, 0.06, 0.04]).astype(float)

    # The flaws: bikes never docked, sensors that drop out together, ratings
    # that riders skip more often after a long ride, and an export run twice.
    lost = rng.choice(rows, 40, replace=False)
    duration[lost] = rng.uniform(300, 1400, len(lost))
    offline = rng.random(rows) < 0.06
    unrated = rng.random(rows) < 0.08 + 0.35 * (distance > 6)

    df = pl.DataFrame(
        {
            "ride_id": [f"R{100000 + index}" for index in range(rows)],
            "started_at": started,
            "city": city,
            "electric": electric,
            "weather": weather,
            "temperature_c": temperature.round(1),
            "distance_km": distance.round(2),
            "duration_min": duration.round(1),
            "fare_eur": np.clip(fare, 1, None).round(2),
            "battery_pct": np.where(electric, rng.integers(8, 101, rows), np.nan),
            "rating": rating,
            "currency": ["EUR"] * rows,
        }
    ).with_columns(
        pl.when(~pl.Series(offline)).then(pl.col("temperature_c", "distance_km")),
        pl.when(~pl.Series(unrated)).then(pl.col("rating")).cast(pl.Int64),
        pl.col("battery_pct").fill_nan(None).cast(pl.Int64),
    )
    return pl.concat([df, df.sample(60, seed=seed)])


if __name__ == "__main__":
    path = Path(__file__).with_name("rides.csv")
    rides().write_csv(path, datetime_format="%Y-%m-%d %H:%M")
    print(f"Wrote {path}")
