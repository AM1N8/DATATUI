import numpy as np
import polars as pl
import pytest
from scipy import stats

from datatui.core.correlations import CorrelationAnalyzer, trend_line


@pytest.fixture(scope="module")
def related():
    rng = np.random.default_rng(3)
    n = 300
    x = rng.normal(size=n)
    group = rng.choice(["a", "b", "c"], n)
    df = pl.DataFrame(
        {
            "x": x,
            "y": 0.6 * x + rng.normal(size=n),
            "k": [1.0] * n,
            "group": group,
            "flag": x + rng.normal(size=n) > 0,
            "by_group": rng.normal(size=n) + (group == "a") * 2.0,
        }
    )
    return df.with_columns(pl.when(pl.int_range(pl.len()) % 7 > 0).then("y").alias("y"))


@pytest.mark.parametrize(
    ("method", "reference"), [("pearson", stats.pearsonr), ("spearman", stats.spearmanr)]
)
def test_numeric_correlation_matches_scipy_with_nulls(related, method, reference):
    complete = related.select("x", "y").drop_nulls()
    expected = reference(complete["x"].to_numpy(), complete["y"].to_numpy())
    pair = CorrelationAnalyzer(related).pairs(method)["x", "y"]
    assert pair.correlation == pytest.approx(expected.statistic)
    assert pair.p_value == pytest.approx(expected.pvalue, rel=1e-6)


def test_cramers_v_matches_scipy(related):
    table = related.pivot(on="flag", index="group", values="x", aggregate_function="len")
    observed = table.drop("group").to_numpy()
    expected = stats.contingency.association(observed, method="cramer", correction=False)
    pair = CorrelationAnalyzer(related).pairs("cramers_v")["group", "flag"]
    assert pair.correlation == pytest.approx(expected)
    chi2 = stats.chi2_contingency(observed, correction=False)
    assert pair.p_value == pytest.approx(chi2.pvalue)


def test_mixed_pairs_use_the_right_measure(related):
    pairs = CorrelationAnalyzer(related).pairs("mixed")
    x, flag = related["x"].to_numpy(), related["flag"].to_numpy()
    assert pairs["x", "flag"].method == "point_biserial"
    assert pairs["x", "flag"].correlation == pytest.approx(stats.pointbiserialr(flag, x).statistic)

    ratio = pairs["by_group", "group"]
    groups = [g["by_group"].to_numpy() for g in related.partition_by("group")]
    assert ratio.method == "correlation_ratio"
    assert ratio.p_value == pytest.approx(stats.f_oneway(*groups).pvalue, rel=1e-6)


def test_constant_columns_are_undefined_not_zero(related):
    matrix = CorrelationAnalyzer(related).get_correlation_matrix()
    row = matrix["matrix"][matrix["columns"].index("k")]
    assert row[matrix["columns"].index("x")] is None
    assert row[matrix["columns"].index("k")] == 1.0


def test_top_lists_each_pair_once(related):
    top = CorrelationAnalyzer(related).get_top_correlations(n=50)
    keys = [(pair.column1, pair.column2) for pair in top]
    assert len(keys) == len(set(keys))
    strengths = [abs(pair.correlation) for pair in top]
    assert strengths == sorted(strengths, reverse=True)


def test_trend_line_matches_numpy_and_survives_extremes():
    x = np.arange(50.0)
    y = 3 * x + np.random.default_rng(0).normal(size=50)
    slope, intercept, r = trend_line(x, y)
    assert (slope, intercept) == pytest.approx(tuple(np.polyfit(x, y, 1)))
    assert r == pytest.approx(np.corrcoef(x, y)[0, 1])
    assert trend_line(x * 1e300, y * 1e300)[0] == pytest.approx(slope)
    assert trend_line(np.ones(50), y) is None
    assert trend_line(x[:2], y[:2]) is None
