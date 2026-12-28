"""Shape of numeric columns: histogram, density, normality and best fit."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import polars as pl
from scipy import stats

from .kinds import DataType, classify_frame, columns_of_kind, numeric_values

__all__ = [
    "NORMALITY_TESTS",
    "DistributionAnalyzer",
    "DistributionInfo",
    "analyze_distributions",
    "get_distribution_summary",
]

NORMALITY_TESTS = {
    "shapiro_wilk": "Shapiro-Wilk",
    "anderson_darling": "Anderson-Darling",
    "dagostino_pearson": "D'Agostino-Pearson",
    "kolmogorov_smirnov": "Kolmogorov-Smirnov",
}

SIGNIFICANCE = 0.05
# Shapiro-Wilk is calibrated up to 5,000 values, and on larger samples every
# test rejects over differences too small to matter. The same cap keeps the
# density and fitting work constant however long the file is.
SAMPLE_SIZE = 5_000
# Largest Kolmogorov-Smirnov distance at which a family still describes the data.
GOOD_FIT = 0.05

FAMILIES = {
    "norm": "normal",
    "uniform": "uniform",
    "expon": "exponential",
    "lognorm": "log_normal",
    "gamma": "gamma",
}


@dataclass
class DistributionInfo:
    column_name: str
    histogram: dict[str, Any] = field(default_factory=dict)
    kde: dict[str, list[float]] | None = None
    normality_tests: dict[str, Any] = field(default_factory=dict)
    best_fit: dict[str, Any] | None = None
    distribution_type: str = "unknown"
    skewness: float = 0.0
    kurtosis: float = 0.0
    is_normal: bool = False
    quartiles: dict[str, float] = field(default_factory=dict)

    @property
    def fit_label(self) -> str:
        """The closest known family, unless even that one is a poor match."""
        if self.best_fit is None:
            return "–"
        if self.best_fit["goodness_of_fit"] == "poor":
            return "none close"
        return self.best_fit["distribution"].replace("_", " ")


class DistributionAnalyzer:
    def __init__(self, df: pl.DataFrame, kinds: dict[str, DataType] | None = None):
        self.df = df
        self.total_rows = len(df)
        kinds = kinds if kinds is not None else classify_frame(df)
        self.numeric_columns = columns_of_kind(kinds, DataType.NUMERIC)

    def analyze_all(self, bins: int = 30) -> dict[str, DistributionInfo]:
        return {name: self.analyze_column(name, bins) for name in self.numeric_columns}

    def analyze_column(self, column: str, bins: int = 30) -> DistributionInfo:
        values = numeric_values(self.df[column])
        if len(values) == 0:
            return DistributionInfo(
                column, histogram={"counts": [], "edges": [], "bin_centers": []}
            )

        sample = _sample(values)
        varied = float(values.min()) < float(values.max())
        tests = normality(sample) if varied else {"is_normal": False, "reason": "constant"}
        best_fit = best_fitting_family(sample) if varied and len(sample) >= 10 else None
        info = DistributionInfo(
            column_name=column,
            histogram=histogram(values, bins),
            kde=density(sample) if varied else None,
            normality_tests=tests,
            best_fit=best_fit,
            skewness=_finite(values.skew()) if len(values) > 2 else 0.0,
            kurtosis=_finite(values.kurtosis()) if len(values) > 3 else 0.0,
            is_normal=tests["is_normal"],
            quartiles=_quartiles(values),
        )
        info.distribution_type = _describe_shape(values, info)
        return info

    def get_distribution_summary(
        self, distributions: dict[str, DistributionInfo] | None = None
    ) -> dict[str, Any]:
        distributions = distributions if distributions is not None else self.analyze_all()
        type_counts: dict[str, int] = {}
        for info in distributions.values():
            type_counts[info.distribution_type] = type_counts.get(info.distribution_type, 0) + 1
        items = distributions.items()
        return {
            "total_numeric_columns": len(distributions),
            "normal_columns": [name for name, info in items if info.is_normal],
            "skewed_columns": [name for name, info in items if abs(info.skewness) > 1],
            "heavy_tailed_columns": [name for name, info in items if info.kurtosis > 3],
            "distribution_type_counts": type_counts,
        }


def _finite(value: float | None) -> float:
    return float(value) if value is not None and math.isfinite(value) else 0.0


def _sample(values: pl.Series) -> np.ndarray:
    if len(values) > SAMPLE_SIZE:
        values = values.sample(SAMPLE_SIZE, seed=42)
    return values.to_numpy()


def _quartiles(values: pl.Series) -> dict[str, float]:
    q25, median, q75 = (float(q) for q in values.quantile([0.25, 0.5, 0.75], "linear"))
    return {
        "min": float(values.min()),
        "q25": q25,
        "median": median,
        "q75": q75,
        "max": float(values.max()),
        "iqr": q75 - q25,
    }


def histogram(values: pl.Series, bins: int = 30) -> dict[str, Any]:
    """Bin the values, keeping bin edges between integers for whole-number data.

    Equal-width bins over integers cover a varying number of them, which draws
    spikes and gaps that are not in the data.
    """
    bins = max(1, bins)
    data = values.to_numpy()
    low, high = float(data.min()), float(data.max())
    span = high - low
    if low == high:
        edges = np.array([low - 0.5, high + 0.5])
    elif span < 1e9 and bool(np.all(data == np.floor(data))):
        width = math.ceil((span + 1) / bins)
        steps = math.ceil((span + 1) / width)
        edges = low - 0.5 + width * np.arange(steps + 1)
    else:
        edges = np.linspace(low, high, bins + 1)
    counts, edges = np.histogram(data, bins=edges)
    return {
        "counts": counts.tolist(),
        "edges": edges.tolist(),
        "bin_centers": ((edges[:-1] + edges[1:]) / 2).tolist(),
        "bin_width": float(edges[1] - edges[0]),
        "total_count": int(counts.sum()),
    }


def density(sample: np.ndarray, points: int = 100) -> dict[str, list[float]] | None:
    """Kernel density estimate over the range of the sample."""
    if len(sample) < 10:
        return None
    try:
        with np.errstate(over="ignore", invalid="ignore"):
            x = np.linspace(sample.min(), sample.max(), points)
            y = stats.gaussian_kde(sample)(x)
    except (np.linalg.LinAlgError, ValueError):
        return None
    return {"x": x.tolist(), "y": y.tolist()} if np.isfinite(y).all() else None


def lilliefors_p_value(statistic: float, count: int) -> float:
    """P-value for a KS test against a normal fitted to the same data.

    The textbook KS p-value assumes known parameters and is far too lenient when
    they are estimated. This is the Dallal-Wilkinson approximation, with
    Stephens' polynomials above 0.1.
    """
    scaled, size = statistic, count
    if count > 100:
        scaled, size = statistic * (count / 100) ** 0.49, 100
    root = math.sqrt(size + 2.78019)
    p_value = math.exp(
        -7.01256 * scaled**2 * (size + 2.78019)
        + 2.99587 * scaled * root
        - 0.122119
        + 0.974598 / math.sqrt(size)
        + 1.67997 / size
    )
    if p_value <= 0.1:
        return p_value

    k = (math.sqrt(count) - 0.01 + 0.85 / math.sqrt(count)) * statistic
    if k <= 0.302:
        p_value = 1.0
    elif k <= 0.5:
        p_value = 2.76773 - 19.828315 * k + 80.709644 * k**2 - 138.55152 * k**3 + 81.218052 * k**4
    elif k <= 0.9:
        p_value = -4.901232 + 40.662806 * k - 97.490286 * k**2 + 94.029866 * k**3 - 32.355711 * k**4
    elif k <= 1.31:
        p_value = 6.198765 - 19.558097 * k + 23.186922 * k**2 - 12.234627 * k**3 + 2.423045 * k**4
    else:
        p_value = 0.0
    return min(1.0, max(0.0, p_value))


def normality(sample: np.ndarray) -> dict[str, Any]:
    """Run the applicable normality tests and take a majority vote."""
    count = len(sample)
    if count < 8 or sample.min() == sample.max():
        return {"is_normal": False, "reason": "insufficient_data"}

    def kolmogorov_smirnov() -> tuple[float, float]:
        result = stats.kstest(sample, "norm", args=(sample.mean(), sample.std(ddof=1)))
        return result.statistic, lilliefors_p_value(result.statistic, count)

    def anderson_darling() -> tuple[float, float]:
        result = stats.anderson(sample, dist="norm", method="interpolate")
        return result.statistic, result.pvalue

    runs = {
        "shapiro_wilk": lambda: stats.shapiro(sample),
        "anderson_darling": anderson_darling,
        "dagostino_pearson": lambda: stats.normaltest(sample),
        "kolmogorov_smirnov": kolmogorov_smirnov,
    }
    results: dict[str, Any] = {}
    for name, run in runs.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            statistic, p_value = run()
        results[name] = {
            "statistic": float(statistic),
            "p_value": float(p_value),
            "is_normal": bool(p_value > SIGNIFICANCE),
        }

    votes = sum(result["is_normal"] for result in results.values())
    return {
        **results,
        "is_normal": votes * 2 >= len(runs),
        "normal_test_count": len(runs),
        "normal_votes": votes,
        "sample_size": count,
    }


def fit_family(sample: np.ndarray, family: str) -> dict[str, Any] | None:
    """Fit one of :data:`FAMILIES` and measure how far it is from the data."""
    if family in ("lognorm", "gamma") and sample.min() <= 0:
        return None
    if family == "expon" and sample.min() < 0:
        return None
    distribution = getattr(stats, family)
    fixed = {"floc": 0} if family in ("lognorm", "gamma") else {}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            parameters = distribution.fit(sample, **fixed)
            distance = float(stats.kstest(sample, distribution(*parameters).cdf).statistic)
    except Exception:  # SciPy raises several unrelated types when a fit diverges
        return None
    return {
        "distribution": FAMILIES[family],
        "parameters": [float(parameter) for parameter in parameters],
        "ks_statistic": distance,
        "goodness_of_fit": "good" if distance < GOOD_FIT else "poor",
    }


def best_fitting_family(sample: np.ndarray) -> dict[str, Any] | None:
    fits = [fit for family in FAMILIES if (fit := fit_family(sample, family))]
    if not fits:
        return None
    closest = min(fit["ks_statistic"] for fit in fits)
    # FAMILIES runs from simplest to most flexible, so near-ties go to the simpler.
    return next(fit for fit in fits if fit["ks_statistic"] <= closest + 0.01)


def _describe_shape(values: pl.Series, info: DistributionInfo) -> str:
    unique = values.n_unique()
    if unique == 1:
        return "constant"
    if unique == 2:
        return "binary"
    if len(values) < 10:
        return "unknown"
    if unique < 10:
        return "discrete"
    if info.is_normal:
        return "normal"
    if info.best_fit and info.best_fit["goodness_of_fit"] == "good":
        family = info.best_fit["distribution"]
        return "approximately_normal" if family == "normal" else family
    if abs(info.skewness) > 1:
        return "right_skewed" if info.skewness > 0 else "left_skewed"
    if info.kurtosis > 3:
        return "heavy_tailed"
    if info.kurtosis < -1:
        return "light_tailed"
    return "irregular"


def analyze_distributions(df: pl.DataFrame, bins: int = 30) -> dict[str, DistributionInfo]:
    return DistributionAnalyzer(df).analyze_all(bins)


def get_distribution_summary(df: pl.DataFrame) -> dict[str, Any]:
    return DistributionAnalyzer(df).get_distribution_summary()
