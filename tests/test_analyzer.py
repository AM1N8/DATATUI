"""The whole analysis: awkward input, quality, insights and caching."""

import json
from concurrent.futures import ThreadPoolExecutor

import polars as pl
import pytest

from datatui.core.analyzer import DataAnalyzer
from datatui.core.distributions import DistributionAnalyzer
from datatui.core.insights import Severity
from datatui.core.serialize import to_jsonable


@pytest.mark.parametrize("name", ["no_rows", "no_columns", "one_row", "two_rows", "all_null",
    "constant", "booleans", "not_finite", "nested", "temporal", "decimal", "huge", "odd_names",
    "wide"])  # fmt: skip
def test_awkward_input_is_analysed_and_serialised(awkward_frames, name):
    df = awkward_frames[name]
    analyzer = DataAnalyzer(df, name)
    result = analyzer.analyze_all()
    assert 0 <= result.quality["overall_score"] <= 100
    json.dumps(to_jsonable(result), allow_nan=False)
    for column in df.columns:
        assert analyzer.get_column_analysis(column)["column_name"] == column


def test_quality_reflects_each_problem(rides):
    clean = pl.DataFrame({"a": range(100), "b": [i * 0.5 for i in range(100)]})
    assert DataAnalyzer(clean).get_data_quality_score()["overall_score"] == 100

    quality = DataAnalyzer(rides).get_data_quality_score()
    assert quality["issues"]["duplicate_rows"] == 2
    assert quality["issues"]["constant_columns"] == 1
    assert quality["completeness_score"] < 90


def test_insights_are_ranked_and_name_the_defects(rides):
    findings = DataAnalyzer(rides).get_insights()
    titles = [finding.title for finding in findings]
    assert [f.severity for f in findings] == sorted(f.severity for f in findings)
    assert "2 duplicate rows" in titles
    assert "battery and range_km go missing together" in titles
    assert "distance tracks fare" in titles
    assert "1 column with a single value" in titles


def test_empty_data_has_one_finding(awkward_frames):
    findings = DataAnalyzer(awkward_frames["no_rows"]).get_insights()
    assert [finding.severity for finding in findings] == [Severity.CRITICAL]


def test_bins_are_part_of_the_cache_key(rides):
    analyzer = DataAnalyzer(rides)
    few = analyzer.analyze_distributions(5)["distributions"]["distance"].histogram
    many = analyzer.analyze_distributions(50)["distributions"]["distance"].histogram
    assert (len(few["counts"]), len(many["counts"])) == (5, 50)


def test_skipping_multivariate_does_not_hide_it_later(rides):
    analyzer = DataAnalyzer(rides)
    assert analyzer.analyze_outliers(skip_multivariate=True)["multivariate"] is None
    multivariate = analyzer.analyze_outliers()["multivariate"]
    assert "ride_id" not in multivariate.columns


def test_concurrent_requests_compute_once(rides, monkeypatch):
    calls = []
    original = DistributionAnalyzer.analyze_all
    monkeypatch.setattr(
        DistributionAnalyzer,
        "analyze_all",
        lambda self, bins: calls.append(bins) or original(self, bins),
    )
    analyzer = DataAnalyzer(rides)
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(lambda _: analyzer.analyze_distributions(), range(8)))
    assert len(calls) == 1
    assert all(result is results[0] for result in results)
