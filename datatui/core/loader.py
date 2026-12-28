"""Read tabular files into Polars, coping with the mess real files arrive in."""

from __future__ import annotations

import codecs
import logging
import re
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import polars as pl

__all__ = ["SUPPORTED_EXTENSIONS", "DataLoader", "DatasetInfo", "LoaderError", "load_dataset"]

logger = logging.getLogger(__name__)

NULL_VALUES = ["", "NA", "N/A", "#N/A", "null", "NULL"]
DELIMITERS = ",;\t|"

_FORMATS = {
    ".csv": "csv",
    ".txt": "csv",
    ".tsv": "tsv",
    ".parquet": "parquet",
    ".pq": "parquet",
    ".xlsx": "excel",
    ".xls": "excel",
    ".json": "json",
    ".jsonl": "jsonl",
    ".ndjson": "jsonl",
    ".arrow": "arrow",
    ".feather": "feather",
}
SUPPORTED_EXTENSIONS = frozenset(_FORMATS)
SAMPLE_BYTES = 256 * 1024

_UNNAMED = re.compile(r"^(|column_\d+|Unnamed: \d+|__UNNAMED__\d*)$")
_DUPLICATED = re.compile(r"_duplicated_\d+$")
_ISO_DATE = r"^\d{4}-\d{2}-\d{2}$"
_ISO_DATETIME = r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(:\d{2}(\.\d+)?)?$"
_DECIMAL_COMMA = r"^[+-]?\d+(,\d+)?$"


class LoaderError(Exception):
    """The file could not be read; the message is safe to show to a user."""


@dataclass
class DatasetInfo:
    file_path: Path
    file_size_mb: float
    format: str
    rows: int
    columns: int
    column_names: list[str]
    load_time_seconds: float
    encoding: str | None = None
    warnings: list[str] = field(default_factory=list)


class DataLoader:
    FORMAT_EXTENSIONS = _FORMATS

    def __init__(self, lazy: bool = False, low_memory: bool = False):
        self.lazy = lazy
        self.low_memory = low_memory
        self.info: DatasetInfo | None = None
        self._encoding: str | None = None
        self._notes: list[str] = []

    def load(
        self, file_path: str | Path, format: str | None = None, **kwargs: Any
    ) -> pl.DataFrame | pl.LazyFrame:
        path = Path(file_path).expanduser()
        if not path.exists():
            raise LoaderError(f"File not found: {path}")
        if not path.is_file():
            raise LoaderError(f"Not a file: {path}")

        started = time.perf_counter()
        self._encoding, self._notes = None, []
        format = format or self._detect_format(path)
        size_mb = path.stat().st_size / (1024 * 1024)

        try:
            df = self._read(path, format, kwargs)
        except LoaderError:
            raise
        except PermissionError as error:
            raise LoaderError(f"Permission denied: {path}") from error
        except Exception as error:
            raise LoaderError(f"Could not read {path.name}: {_first_line(error)}") from error

        if self.lazy:
            schema = df.collect_schema()
            rows, names = -1, schema.names()
        else:
            df = self._clean(df)
            rows, names = len(df), df.columns

        self.info = DatasetInfo(
            file_path=path,
            file_size_mb=size_mb,
            format=format,
            rows=rows,
            columns=len(names),
            column_names=names,
            load_time_seconds=time.perf_counter() - started,
            encoding=self._encoding,
            warnings=[*self._notes, *_structure_warnings(names, rows)],
        )
        logger.info("Loaded %s: %s rows, %s columns", path.name, rows, len(names))
        return df

    # -- formats ---------------------------------------------------------------

    def _detect_format(self, path: Path) -> str:
        suffix = path.suffix.lower()
        if suffix not in _FORMATS:
            self._notes.append(f"'{suffix or path.name}' is not a known format; read it as CSV")
        return _FORMATS.get(suffix, "csv")

    def _read(
        self, path: Path, format: str, options: dict[str, Any]
    ) -> pl.DataFrame | pl.LazyFrame:
        match format:
            case "csv" | "tsv":
                return self._load_csv(path, format, options)
            case "parquet":
                reader = pl.scan_parquet if self.lazy else pl.read_parquet
                df = reader(path, low_memory=self.low_memory, **options)
            case "arrow" | "feather":
                df = pl.scan_ipc(path, **options) if self.lazy else pl.read_ipc(path, **options)
            case "jsonl" if self.lazy:
                df = pl.scan_ndjson(path, **options)
            case "jsonl":
                df = _parse_iso_dates(pl.read_ndjson(path, **options))
            case "json":
                df = _parse_iso_dates(pl.read_json(path, **options))
            case "excel":
                df = self._load_excel(path, options)
            case _:
                raise LoaderError(f"Unsupported format: {format}")
        return df.lazy() if self.lazy else df

    def _load_excel(self, path: Path, options: dict[str, Any]) -> pl.DataFrame:
        if "sheet_name" in options or "sheet_id" in options:
            return pl.read_excel(path, **options)
        sheets = pl.read_excel(path, sheet_id=0, raise_if_empty=False, **options)
        name, df = next(((n, s) for n, s in sheets.items() if s.width), (None, None))
        if df is None:
            raise LoaderError(f"{path.name} has no data in any sheet")
        if len(sheets) > 1:
            self._notes.append(f"Workbook has {len(sheets)} sheets; showing '{name}'")
        return df

    # -- CSV -------------------------------------------------------------------

    def _load_csv(
        self, path: Path, format: str, options: dict[str, Any]
    ) -> pl.DataFrame | pl.LazyFrame:
        if path.stat().st_size == 0:
            raise LoaderError(f"{path.name} is empty")

        options = {
            "infer_schema_length": 10_000,
            "try_parse_dates": True,
            "null_values": NULL_VALUES,
            "low_memory": self.low_memory,
            **options,
        }
        options.pop("encoding", None)
        self._encoding = _detect_encoding(path)
        if not self._encoding.startswith(("utf-16", "utf-32")) and _is_binary(path):
            known = ", ".join(sorted(suffix[1:] for suffix in _FORMATS))
            raise LoaderError(f"{path.name} is not a text file. Supported formats: {known}")
        if "separator" not in options:
            options["separator"] = (
                "\t" if format == "tsv" else _sniff_delimiter(path, self._encoding)
            )

        if self._encoding == "utf-8":
            if self.lazy:
                return pl.scan_csv(path, **options)
            return self._parse_csv(path, options)

        # Polars only reads UTF-8, so anything else is transcoded first.
        converted = _transcode(path, self._encoding)
        try:
            df = self._parse_csv(converted, options)
        finally:
            converted.unlink(missing_ok=True)
        return df.lazy() if self.lazy else df

    def _parse_csv(self, path: Path, options: dict[str, Any]) -> pl.DataFrame:
        """Parse, relaxing one assumption at a time when the strict read fails."""
        attempts: list[tuple[dict[str, Any], str | None]] = [
            ({}, None),
            ({"infer_schema_length": None}, None),
            (
                {"infer_schema_length": None, "truncate_ragged_lines": True},
                "Some rows had extra fields, which were dropped",
            ),
        ]
        error: Exception | None = None
        for changes, note in attempts:
            try:
                df = pl.read_csv(path, **{**options, **changes})
            except pl.exceptions.NoDataError as empty:
                raise LoaderError("The file contains no data") from empty
            except pl.exceptions.PolarsError as failure:
                error = failure
                continue
            if note:
                self._notes.append(note)
            return df
        raise LoaderError(f"Could not parse the file: {_first_line(error)}") from error

    # -- cleanup ---------------------------------------------------------------

    def _clean(self, df: pl.DataFrame) -> pl.DataFrame:
        floats = [name for name in df.columns if df[name].dtype.is_float()]
        nan_count = sum(int(df[name].is_nan().sum() or 0) for name in floats)
        if nan_count:
            df = df.with_columns(pl.col(name).fill_nan(None) for name in floats)
            self._notes.append(f"{nan_count:,} NaN values treated as missing")

        commas = [name for name in df.columns if _uses_decimal_comma(df[name])]
        if commas:
            df = df.with_columns(
                pl.col(name).str.strip_chars().str.replace(",", ".").cast(pl.Float64)
                for name in commas
            )
            self._notes.append(f"Read decimal commas as numbers in: {', '.join(commas)}")
        return df


def _first_line(error: object) -> str:
    return str(error).strip().splitlines()[0] if str(error).strip() else type(error).__name__


def _structure_warnings(names: list[str], rows: int) -> list[str]:
    warnings = []
    if rows == 0:
        warnings.append("Dataset is empty (0 rows)")
    if not names:
        warnings.append("Dataset has no columns")
    if unnamed := sum(1 for name in names if is_unnamed(name)):
        warnings.append(f"{unnamed} unnamed column{'s' if unnamed > 1 else ''}")
    if duplicated := sorted({_DUPLICATED.sub("", n) for n in names if is_duplicate_name(n)}):
        warnings.append(f"Duplicate column names: {', '.join(duplicated)}")
    return warnings


def is_unnamed(name: str) -> bool:
    return bool(_UNNAMED.match(name))


def is_duplicate_name(name: str) -> bool:
    """Polars renames a repeated header ``x`` to ``x_duplicated_0``."""
    return bool(_DUPLICATED.search(name))


def _is_utf8(path: Path) -> bool:
    decoder = codecs.getincrementaldecoder("utf-8")()
    with path.open("rb") as file:
        while chunk := file.read(8 * 1024 * 1024):
            try:
                decoder.decode(chunk)
            except UnicodeDecodeError:
                return False
    try:
        decoder.decode(b"", final=True)
    except UnicodeDecodeError:
        return False
    return True


def _is_binary(path: Path) -> bool:
    """Text never contains NUL, except in UTF-16 and UTF-32, which have a BOM."""
    with path.open("rb") as file:
        return b"\0" in file.read(SAMPLE_BYTES)


def _detect_encoding(path: Path) -> str:
    with path.open("rb") as file:
        sample = file.read(SAMPLE_BYTES)
    if sample.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return "utf-16"
    if _is_utf8(path):
        return "utf-8"

    import chardet

    guess = (chardet.detect(sample)["encoding"] or "").lower()
    # Windows-1252 is a superset of Latin-1 that also covers curly quotes and
    # the euro sign, so it is the better reading of either label.
    if guess in ("", "ascii", "utf-8", "iso-8859-1", "windows-1252"):
        return "cp1252"
    return guess


def _transcode(path: Path, encoding: str) -> Path:
    with (
        path.open("r", encoding=encoding, errors="replace", newline="") as source,
        tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", newline="", suffix=".csv", prefix="datatui_", delete=False
        ) as target,
    ):
        while chunk := source.read(1024 * 1024):
            target.write(chunk)
    return Path(target.name)


def _sniff_delimiter(path: Path, encoding: str) -> str:
    """Pick the delimiter that splits the first lines into the same number of fields."""
    with path.open("r", encoding=encoding, errors="replace") as file:
        lines = [line for line in (file.readline(65_536) for _ in range(20)) if line.strip()]
    outside_quotes = [re.sub(r'"[^"]*"', "", line) for line in lines]

    best, best_score = ",", (0.0, 0)
    for delimiter in DELIMITERS:
        counts = [line.count(delimiter) for line in outside_quotes]
        if not counts or counts[0] == 0:
            continue
        agreement = sum(1 for count in counts if count == counts[0]) / len(counts)
        if (agreement, counts[0]) > best_score:
            best, best_score = delimiter, (agreement, counts[0])
    return best


def _uses_decimal_comma(series: pl.Series) -> bool:
    """Recognise text such as ``1,0833``, but not thousands such as ``1,200``."""
    if series.dtype != pl.String:
        return False
    head = series.drop_nulls().head(200).str.strip_chars()
    if len(head) == 0 or not head.str.contains(_DECIMAL_COMMA).all():
        return False
    values = series.drop_nulls().str.strip_chars()
    if not values.str.contains(_DECIMAL_COMMA).all():
        return False
    fractions = values.str.extract(r",(\d+)$").drop_nulls()
    return len(fractions) > 0 and bool((fractions.str.len_chars() != 3).any())


def _parse_iso_dates(df: pl.DataFrame) -> pl.DataFrame:
    """JSON has no date type, so ISO strings are converted once they all agree."""
    converted = []
    for name in df.columns:
        if df[name].dtype != pl.String:
            continue
        head = df[name].drop_nulls().head(100)
        if len(head) == 0:
            continue
        try:
            if head.str.contains(_ISO_DATE).all():
                converted.append(df[name].str.to_date("%Y-%m-%d"))
            elif head.str.contains(_ISO_DATETIME).all():
                converted.append(df[name].str.to_datetime())
        except pl.exceptions.PolarsError:
            continue
    return df.with_columns(converted) if converted else df


def load_dataset(
    file_path: str | Path, format: str | None = None, lazy: bool = False, **kwargs: Any
) -> pl.DataFrame | pl.LazyFrame:
    loader = DataLoader(lazy=lazy)
    df = loader.load(file_path, format=format, **kwargs)
    for warning in loader.info.warnings if loader.info else []:
        logger.warning(warning)
    return df
