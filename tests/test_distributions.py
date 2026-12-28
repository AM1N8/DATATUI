import numpy as np
import polars as pl
import pytest
from scipy import stats

from datatui.core import distributions as shapes
from datatui.core.distributions import DistributionAnalyzer, lilliefors_p_value


@pytest.mark.parametrize(
    ("draw", "expected"),
    [
        (lambda rng: rng.normal(10, 2, 2000), {"normal", "approximately_normal"}),
        (lambda rng: rng.uniform(0, 1, 2000), {"uniform"}),
        (lambda rng: rng.exponential(3, 2000), {"exponential"}),
        (lambda rng: rng.lognormal(0, 0.8, 2000), {"log_normal"}),
        (lambda rng: rng.gamma(2.5, 1, 2000), {"gamma", "log_normal"}),
        (lambda rng: rng.integers(0, 4, 2000), {"discrete"}),
        (lambda rng: rng.integers(0, 2, 2000), {"binary"}),
        (lambda rng: np.full(50, 3.0), {"constant"}),
        (lambda rng: rng.pareto(1.2, 2000) - 5, {"right_skewed"}),
    ],
)
def test_distribution_type(draw, expected):
    df = pl.DataFrame({"v": draw(np.random.default_rng(11))})
    info = DistributionAnalyzer(df).analyze_column("v")
    assert info.distribution_type in expected


def test_all_four_normality_tests_run():
    values = np.random.default_rng(5).normal(size=500)
    result = shapes.normality(values)
    assert set(shapes.NORMALITY_TESTS) <= set(result)
    assert result["normal_test_count"] == 4
    assert result["shapiro_wilk"]["p_value"] == pytest.approx(stats.shapiro(values).pvalue)


@pytest.mark.parametrize("count", [40, 400])
def test_lilliefors_p_values_are_calibrated(count):
    """Under the null hypothesis, about 5% of samples should have p < 0.05."""
    rng = np.random.default_rng(42)
    p_values = []
    for _ in range(1500):
        sample = np.sort(rng.normal(size=count))
        cdf = stats.norm.cdf((sample - sample.mean()) / sample.std(ddof=1))
        steps = np.arange(count + 1) / count
        distance = max((steps[1:] - cdf).max(), (cdf - steps[:-1]).max())
        p_values.append(lilliefors_p_value(distance, count))
    assert np.mean(np.array(p_values) < 0.05) == pytest.approx(0.05, abs=0.02)
    assert np.mean(np.array(p_values) < 0.5) == pytest.approx(0.5, abs=0.06)


def test_histogram_bins_do_not_split_integers():
    histogram = shapes.histogram(pl.Series(np.repeat(np.arange(47.0), 10)), bins=30)
    assert set(histogram["counts"][:-1]) == {20}
    assert histogram["total_count"] == 470
