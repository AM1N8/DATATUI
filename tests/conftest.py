import datetime as dt

import numpy as np
import polars as pl
import pytest


@pytest.fixture(scope="session")
def rides() -> pl.DataFrame:
    """A small dataset with every kind of column and known defects.

    ``battery`` and ``range_km`` are missing together, ``fare`` follows
    ``distance``, one distance is absurd, and the last two rows are duplicates.
    """
    rng = np.random.default_rng(7)
    n = 400
    distance = rng.gamma(3.0, 1.5, n).round(2)
    distance[10] = 95.0
    electric = rng.random(n) < 0.6
    df = pl.DataFrame(
        {
            "ride_id": np.arange(1, n + 1),
            "started": [dt.datetime(2024, 3, 1) + dt.timedelta(minutes=37 * i) for i in range(n)],
            "city": rng.choice(["Rabat", "Lyon", "Porto", "Turin"], n, p=[0.5, 0.25, 0.15, 0.1]),
            "electric": electric,
            "distance": distance,
            "fare": (2 + distance * 1.2 + rng.normal(0, 0.4, n)).round(2),
            "battery": np.where(electric, rng.integers(5, 100, n).astype(float), np.nan),
            "range_km": np.where(electric, rng.normal(40, 6, n), np.nan),
            "note": [f"ride number {i} went fine" for i in range(n)],
            "currency": ["EUR"] * n,
        }
    ).with_columns(pl.col("battery", "range_km").fill_nan(None))
    return pl.concat([df, df.tail(2)])


@pytest.fixture(scope="session")
def awkward_frames() -> dict[str, pl.DataFrame]:
    """Inputs that are valid but have broken analysis code before."""
    return {
        "no_rows": pl.DataFrame({"a": [], "b": []}, schema={"a": pl.Float64, "b": pl.String}),
        "no_columns": pl.DataFrame(),
        "one_row": pl.DataFrame({"a": [1], "b": ["x"], "c": [True]}),
        "two_rows": pl.DataFrame({"a": [1, 2], "b": [2.0, 4.0]}),
        "all_null": pl.DataFrame(
            {"x": [None] * 3, "s": [None] * 3, "n": [None] * 3},
            schema={"x": pl.Float64, "s": pl.String, "n": pl.Null},
        ),
        "constant": pl.DataFrame({"k": [7] * 50, "s": ["same"] * 50}),
        "booleans": pl.DataFrame({"f": [True, False, None, True], "n": [1, 2, 3, 4]}),
        "not_finite": pl.DataFrame({"x": [1.0, float("nan"), float("inf"), -4.0] * 5}),
        "nested": pl.DataFrame({"l": [[1, 2], [3]], "s": [{"a": 1}, {"a": 2}], "n": [1.0, 2.0]}),
        "temporal": pl.DataFrame(
            {
                "d": [dt.date(2024, 1, i) for i in range(1, 11)],
                "t": [dt.time(i) for i in range(10)],
                "p": [dt.timedelta(hours=i) for i in range(10)],
            }
        ),
        "decimal": pl.DataFrame({"m": [1, 2, 3, 40]}).cast(pl.Decimal(10, 2)),
        "huge": pl.DataFrame({"h": [1e300, -1e300, 0.0, 5.0] * 4}),
        "odd_names": pl.DataFrame({"": [1, 2, 3], "a b": [3, 1, 2], "[red]": ["[/]", "[b]", "x"]}),
        "wide": pl.DataFrame({f"c{i}": [i, i + 1, i * 2] for i in range(60)}),
    }
