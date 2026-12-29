"""Statistics and missing values, checked against SciPy and worked examples."""

import datetime as dt

import numpy as np
import polars as pl
import pytest
from scipy import stats

from datatui.core.missing import MissingAnalyzer, detect_missing_type
from datatui.core.statistics import StatisticsAnalyzer, analyze_statistics


def test_numeric_statistics_match_scipy(rides):
    values = rides["distance"].to_numpy()
    result = StatisticsAnalyzer(rides).analyze_column("distance")
    assert result.mean == pytest.approx(values.mean())
    assert result.std == pytest.approx(values.std(ddof=1))
    assert result.skewness == pytest.approx(stats.skew(values))
    assert result.kurtosis == pytest.approx(stats.kurtosis(values))
    assert [result.q25, result.median, result.q75] == pytest.approx(
        np.percentile(values, [25, 50, 75])
    )


def test_single_value_has_no_spread():
    result = analyze_statistics(pl.DataFrame({"a": [5]}))["a"]
    assert (result.mean, result.std, result.mode) == (5.0, 0.0, 5.0)


def test_mode_is_empty_when_nothing_repeats():
    assert analyze_statistics(pl.DataFrame({"a": [1.0, 2.0, 3.0]}))["a"].mode is None


def test_categories_and_entropy():
    result = analyze_statistics(pl.DataFrame({"c": ["a", "b"] * 10 + [None]}))["c"]
    assert (result.count, result.null_count, result.unique_count) == (20, 1, 2)
    assert result.entropy == pytest.approx(1.0)
    assert result.top_values == [("a", 10, 50.0), ("b", 10, 50.0)]


def test_booleans_are_summarised_as_categories():
    result = analyze_statistics(pl.DataFrame({"f": [True, True, False]}))["f"]
    assert (result.mode, result.mode_frequency) == ("true", 2)


def test_datetime_range_counts_part_days():
    start = dt.datetime(2024, 1, 1)
    df = pl.DataFrame({"t": [start, start + dt.timedelta(hours=36)]})
    assert analyze_statistics(df)["t"].range_days == pytest.approx(1.5)


@pytest.fixture
def gaps():
    return pl.DataFrame(
        {"a": [1, None, None, 4], "b": ["x", None, None, "y"], "c": [None, 1, 1, 1], "d": [1] * 4}
    )


def test_missing_counts_and_patterns(gaps):
    result = MissingAnalyzer(gaps).analyze_missing()
    assert result["total_missing_values"] == 5
    assert result["complete_rows"] == 1
    assert [(p.columns, p.count) for p in result["patterns"]] == [(["a", "b"], 2), (["c"], 1)]
    assert result["related"][0] == ("a", "b", pytest.approx(1.0))


def test_missing_type_hint(gaps, rides):
    assert detect_missing_type(gaps, "a") == "mar"
    assert detect_missing_type(gaps, "d") == "no_missing"
    assert detect_missing_type(rides, "battery") == "mar"
    alone = pl.DataFrame({"a": [None, 1, 2], "b": [1, 2, 3], "z": [None] * 3})
    assert detect_missing_type(alone, "a") == "mcar"
    assert detect_missing_type(alone, "z") == "all_missing"


def test_matrix_shows_gaps_anywhere_in_the_file():
    df = pl.DataFrame({"a": [1] * 900 + [None] * 100})
    shares = MissingAnalyzer(df).missing_matrix(buckets=10)["a"]
    assert shares == [0.0] * 9 + [1.0]


def test_gap_cause_names_the_column_that_explains_the_gaps(rides):
    analyzer = MissingAnalyzer(rides)
    cause = analyzer.gap_cause("battery")
    assert (cause.column, cause.through) == ("electric", "values")
    assert cause.strength == pytest.approx(1.0)
    assert analyzer.gap_cause("fare") is None, "nothing is missing"


def test_gap_cause_sees_numbers_and_ignores_chance():
    rng = np.random.default_rng(3)
    x, noise = rng.normal(size=2_000), rng.normal(size=2_000)
    city = rng.choice(["a", "b", "c"], 2_000)
    df = pl.DataFrame(
        {
            "x": x,
            "noise": noise,
            "city": city,
            "follows": [None if v > 0.8 else 1.0 for v in x],
            "random": [None if v < 0.2 else 1.0 for v in rng.random(2_000)],
        }
    )
    analyzer = MissingAnalyzer(df)
    assert analyzer.gap_cause("follows").column == "x"
    assert analyzer.gap_cause("random") is None


@pytest.mark.parametrize("name", ["", "[x]", "gap", "value"])
def test_gap_cause_with_awkward_names(name):
    df = pl.DataFrame({name: [1, 2] * 100, "hole": [None, "x"] * 100, "gone": [None, 1] * 100})
    assert MissingAnalyzer(df).gap_cause("hole").column == name
