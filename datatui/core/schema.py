"""Schema detection: storage type, meaning and cardinality of each column."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import Any

import polars as pl

from .kinds import DataType, classify, classify_frame, count_unique

__all__ = [
    "Cardinality",
    "ColumnSchema",
    "DataType",
    "SchemaDetector",
    "SemanticType",
    "detect_schema",
    "get_schema_summary",
]


class SemanticType(Enum):
    NONE = "none"
    ID = "id"
    EMAIL = "email"
    URL = "url"
    PHONE = "phone"
    CURRENCY = "currency"
    ZIPCODE = "zipcode"
    IP_ADDRESS = "ip_address"
    COORDINATE = "coordinate"
    PERCENTAGE = "percentage"


class Cardinality(Enum):
    UNIQUE = "unique"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    CONSTANT = "constant"


@dataclass
class ColumnSchema:
    column_name: str
    dtype: str
    data_type: DataType
    semantic_type: SemanticType
    unique_count: int
    cardinality: Cardinality
    null_count: int
    null_percentage: float
    memory_mb: float
    sample_values: list[Any]


_NAME_TOKEN = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+")
_EMAIL = re.compile(r"^[\w.%+-]+@[\w.-]+\.[a-zA-Z]{2,}$")
_URL = re.compile(r"^(https?://|www\.)\S+$", re.IGNORECASE)
_ZIPCODE = re.compile(r"^\d{5}(-\d{4})?$")
_PHONE = re.compile(r"^\+?[\d\s().-]{7,}(\s?(x|ext\.?)\s?\d{1,6})?$", re.IGNORECASE)
_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}")

# Share of sampled values that must match before a pattern is believed. A
# matching column name lowers the bar, but never replaces the evidence.
_PATTERN_THRESHOLD = 0.8
_HINTED_THRESHOLD = 0.5


def name_tokens(name: str) -> set[str]:
    """Split ``Loan_ID`` or ``userId`` into words, so ``width`` never reads as an id."""
    return {token.lower() for token in _NAME_TOKEN.findall(name)}


def _is_phone(value: str) -> bool:
    if _ISO_DATE.match(value) or not _PHONE.match(value):
        return False
    digits = sum(char.isdigit() for char in re.split(r"x|ext", value, flags=re.IGNORECASE)[0])
    return 7 <= digits <= 15


def _is_ip(value: str) -> bool:
    parts = value.split(".")
    return len(parts) == 4 and all(part.isdigit() and int(part) <= 255 for part in parts)


_TEXT_RULES: list[tuple[SemanticType, set[str], Callable[[str], object]]] = [
    (SemanticType.EMAIL, {"email", "mail"}, _EMAIL.match),
    (SemanticType.URL, {"url", "link", "website", "site"}, _URL.match),
    (SemanticType.IP_ADDRESS, {"ip"}, _is_ip),
    (SemanticType.ZIPCODE, {"zip", "zipcode", "postal", "postcode"}, _ZIPCODE.match),
    (SemanticType.PHONE, {"phone", "tel", "telephone", "mobile"}, _is_phone),
]

_ID_NAMES = {"id", "uuid", "guid"}
_ZIP_NAMES = {"zip", "zipcode", "postcode"}
_CURRENCY_NAMES = {
    "price", "cost", "amount", "salary", "income", "revenue", "fare", "fee", "balance",
}  # fmt: skip
_PERCENT_NAMES = {"percent", "percentage", "pct", "rate"}
_COORDINATE_NAMES = {"lat", "latitude", "lon", "lng", "longitude"}


class SchemaDetector:
    HIGH_CARDINALITY_THRESHOLD = 0.5
    MEDIUM_CARDINALITY_THRESHOLD = 0.1
    PATTERN_SAMPLE = 200

    def __init__(self, df: pl.DataFrame, kinds: dict[str, DataType] | None = None):
        self.df = df
        self.total_rows = len(df)
        self.kinds = kinds if kinds is not None else classify_frame(df)

    def detect_schema(self) -> dict[str, ColumnSchema]:
        return {name: self._analyze_column(name) for name in self.df.columns}

    def _analyze_column(self, column: str) -> ColumnSchema:
        series = self.df[column]
        kind = self.kinds.get(column) or classify(series)
        present = series.drop_nulls()
        unique_count = count_unique(series)
        null_count = series.null_count()
        cardinality = self._detect_cardinality(unique_count, len(present))

        return ColumnSchema(
            column_name=column,
            dtype=str(series.dtype),
            data_type=kind,
            semantic_type=self._detect_semantic_type(present, column, kind, cardinality),
            unique_count=unique_count,
            cardinality=cardinality,
            null_count=null_count,
            null_percentage=null_count / self.total_rows * 100 if self.total_rows else 0.0,
            memory_mb=series.estimated_size() / (1024 * 1024),
            sample_values=present.head(5).to_list(),
        )

    def _detect_semantic_type(
        self,
        present: pl.Series,
        column: str,
        kind: DataType,
        cardinality: Cardinality,
    ) -> SemanticType:
        if len(present) == 0:
            return SemanticType.NONE
        tokens = name_tokens(column)
        if kind is DataType.NUMERIC:
            return self._numeric_semantics(present, tokens)
        if kind in (DataType.TEXT, DataType.CATEGORICAL):
            return self._text_semantics(present, tokens, cardinality)
        return SemanticType.NONE

    def _numeric_semantics(self, present: pl.Series, tokens: set[str]) -> SemanticType:
        if tokens & _ID_NAMES:
            return SemanticType.ID
        if tokens & _ZIP_NAMES:
            return SemanticType.ZIPCODE
        low, high = float(present.min()), float(present.max())
        if tokens & _COORDINATE_NAMES and low >= -180 and high <= 180:
            return SemanticType.COORDINATE
        if tokens & _PERCENT_NAMES and low >= -100 and high <= 100:
            return SemanticType.PERCENTAGE
        if tokens & _CURRENCY_NAMES:
            return SemanticType.CURRENCY
        return SemanticType.NONE

    def _text_semantics(
        self, present: pl.Series, tokens: set[str], cardinality: Cardinality
    ) -> SemanticType:
        sample = [str(value).strip() for value in present.head(self.PATTERN_SAMPLE).to_list()]
        for semantic, hints, matches in _TEXT_RULES:
            share = sum(1 for value in sample if matches(value)) / len(sample)
            if share > (_HINTED_THRESHOLD if tokens & hints else _PATTERN_THRESHOLD):
                return semantic
        if tokens & _ID_NAMES and cardinality in (Cardinality.UNIQUE, Cardinality.HIGH):
            return SemanticType.ID
        return SemanticType.NONE

    def _detect_cardinality(self, unique_count: int, total_count: int) -> Cardinality:
        if unique_count <= 1:
            return Cardinality.CONSTANT
        if unique_count == total_count:
            return Cardinality.UNIQUE
        ratio = unique_count / total_count
        if ratio > self.HIGH_CARDINALITY_THRESHOLD:
            return Cardinality.HIGH
        if ratio > self.MEDIUM_CARDINALITY_THRESHOLD:
            return Cardinality.MEDIUM
        return Cardinality.LOW

    def get_schema_summary(self) -> dict[str, Any]:
        schema = self.detect_schema()
        type_counts: dict[str, int] = {}
        for column in schema.values():
            type_counts[column.data_type.value] = type_counts.get(column.data_type.value, 0) + 1

        return {
            "total_columns": len(schema),
            "total_rows": self.total_rows,
            "total_memory_mb": sum(column.memory_mb for column in schema.values()),
            "type_distribution": type_counts,
            "columns_with_nulls": sum(1 for column in schema.values() if column.null_count),
            "high_cardinality_columns": [
                name
                for name, column in schema.items()
                if column.cardinality in (Cardinality.HIGH, Cardinality.UNIQUE)
            ],
            "constant_columns": [
                name
                for name, column in schema.items()
                if column.cardinality is Cardinality.CONSTANT
            ],
            "columns": schema,
        }


def detect_schema(df: pl.DataFrame) -> dict[str, ColumnSchema]:
    return SchemaDetector(df).detect_schema()


def get_schema_summary(df: pl.DataFrame) -> dict[str, Any]:
    return SchemaDetector(df).get_schema_summary()
