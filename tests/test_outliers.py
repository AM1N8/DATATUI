import numpy as np
import polars as pl
from scipy import stats

from datatui.core.outliers import OutlierDetector


def test_outlier_positions_refer_to_original_rows():
    df = pl.DataFrame({"a": [None, None, 1.0, 2.0, 3.0, 2.0, 1.0, 2.0, 3.0, 2.0, 500.0]})
    info = OutlierDetector(df).detect_all()["a"]
    assert info.iqr_outliers == info.mad_outliers == [10]
    assert info.outlier_rows == [10]
    assert info.outlier_values == [500.0]


def test_outlier_counts_match_numpy(rides):
    values = rides["distance"].to_numpy()
    info = OutlierDetector(rides).detect_all()["distance"]
    q1, q3 = np.percentile(values, [25, 75])
    low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    assert info.iqr_outlier_count == ((values < low) | (values > high)).sum()
    assert info.zscore_outlier_count == (np.abs(stats.zscore(values, ddof=1)) > 3).sum()
    mad = stats.median_abs_deviation(values)
    assert info.mad_outlier_count == (0.6745 * np.abs(values - np.median(values)) / mad > 3.5).sum()
    assert info.outlier_values[0] == 95.0


def test_rare_flags_are_not_outliers():
    info = OutlierDetector(pl.DataFrame({"f": [0] * 95 + [1] * 5})).detect_all()["f"]
    assert info.outlier_count == 0


def test_multivariate_finds_an_odd_combination():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, 300)
    df = pl.DataFrame({"x": [*x, 2.8, None], "y": [*(x + rng.normal(0, 0.1, 300)), -2.8, 1.0]})
    info = OutlierDetector(df).detect_multivariate_outliers()
    assert info.total_count == 301
    assert 300 in info.outlier_indices[:3]
    assert info.outlier_scores == sorted(info.outlier_scores, reverse=True)
