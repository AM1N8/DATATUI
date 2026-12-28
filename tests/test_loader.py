import datetime as dt

import openpyxl
import polars as pl
import pytest

from datatui.core.loader import DataLoader, LoaderError, load_dataset


def load(path, **kwargs):
    loader = DataLoader(**kwargs)
    return loader.load(path), loader.info


@pytest.fixture
def frame():
    return pl.DataFrame({"n": [1, 2, 3], "name": ["a", "b", "c"], "x": [0.5, None, 1.5]})


@pytest.mark.parametrize(
    ("suffix", "write", "format"),
    [
        (".csv", pl.DataFrame.write_csv, "csv"),
        (".tsv", lambda df, p: df.write_csv(p, separator="\t"), "tsv"),
        (".txt", pl.DataFrame.write_csv, "csv"),
        (".parquet", pl.DataFrame.write_parquet, "parquet"),
        (".pq", pl.DataFrame.write_parquet, "parquet"),
        (".json", pl.DataFrame.write_json, "json"),
        (".jsonl", pl.DataFrame.write_ndjson, "jsonl"),
        (".arrow", pl.DataFrame.write_ipc, "arrow"),
        (".feather", pl.DataFrame.write_ipc, "feather"),
    ],
)
@pytest.mark.parametrize("lazy", [False, True])
def test_every_format_round_trips(tmp_path, frame, suffix, write, format, lazy):
    path = tmp_path / f"data{suffix}"
    write(frame, path)
    df, info = load(path, lazy=lazy)
    assert isinstance(df, pl.LazyFrame) is lazy
    assert df.lazy().collect().equals(frame)
    assert info.format == format
    assert info.column_names == ["n", "name", "x"]
    assert info.rows == (-1 if lazy else 3)


def workbook(path, **sheets):
    book = openpyxl.Workbook()
    book.remove(book.active)
    for name, rows in sheets.items():
        sheet = book.create_sheet(name)
        for row in rows:
            sheet.append(row)
    book.save(path)
    return path


def test_excel_uses_the_first_sheet_and_mentions_the_others(tmp_path):
    path = workbook(tmp_path / "b.xlsx", Sales=[["a", "b"], [1, "x"]], Other=[["z"], [9]])
    df, info = load(path)
    assert df.columns == ["a", "b"]
    assert info.warnings == ["Workbook has 2 sheets; showing 'Sales'"]


def test_excel_skips_blank_sheets_and_rejects_blank_workbooks(tmp_path):
    df, _ = load(workbook(tmp_path / "b.xlsx", Blank=[], Data=[["a"], [1]]))
    assert df.columns == ["a"]
    with pytest.raises(LoaderError, match="no data in any sheet"):
        load(workbook(tmp_path / "empty.xlsx", Blank=[]))


@pytest.mark.parametrize("encoding", ["latin-1", "cp1252", "utf-16", "utf-8-sig"])
@pytest.mark.parametrize("lazy", [False, True])
def test_accented_text_survives_any_encoding(tmp_path, encoding, lazy):
    path = tmp_path / "french.csv"
    text = "Désignation,Durée\n" + "Pièce mécanique usée,2\nRéparée à l'été,3\n" * 5
    path.write_bytes(text.encode(encoding))
    df, _ = load(path, lazy=lazy)
    df = df.lazy().collect()
    assert df.columns == ["Désignation", "Durée"]
    assert df["Désignation"][0] == "Pièce mécanique usée"


@pytest.mark.parametrize("delimiter", [",", ";", "\t", "|"])
def test_delimiter_is_detected(tmp_path, delimiter):
    path = tmp_path / "data.csv"
    path.write_text(f'a{delimiter}b\n"x, y; z"{delimiter}1\nq{delimiter}2\n')
    df, _ = load(path)
    assert df.columns == ["a", "b"]
    assert df["a"][0] == "x, y; z"


def test_type_change_after_the_inference_window(tmp_path):
    path = tmp_path / "late.csv"
    path.write_text("a,b\n" + "1,2\n" * 10_050 + "x,3\n")
    df, _ = load(path)
    assert df["a"].dtype == pl.String
    assert df["a"][-1] == "x"


def test_ragged_rows_are_truncated_with_a_note(tmp_path):
    path = tmp_path / "ragged.csv"
    path.write_text("a,b\n1,2\n3,4,5\n")
    df, info = load(path)
    assert df.shape == (2, 2)
    assert "extra fields" in info.warnings[0]


def test_decimal_commas_become_numbers(tmp_path):
    path = tmp_path / "fr.csv"
    path.write_text('hours,thousands,mixed\n"1,0833","1,200","1,5"\n5,"3,400",n/c\n')
    df, info = load(path)
    assert df["hours"].to_list() == [1.0833, 5.0]
    assert df["thousands"].dtype == pl.String
    assert df["mixed"].dtype == pl.String
    assert info.warnings == ["Read decimal commas as numbers in: hours"]


def test_nan_counts_as_missing(tmp_path):
    path = tmp_path / "nan.parquet"
    pl.DataFrame({"x": [1.0, float("nan"), None]}).write_parquet(path)
    df, info = load(path)
    assert df["x"].null_count() == 2
    assert info.warnings == ["1 NaN values treated as missing"]


def test_json_iso_strings_become_dates(tmp_path):
    path = tmp_path / "d.json"
    path.write_text('[{"d":"2024-01-02","t":"2024-01-02T10:30:00","s":"2024-13-99"}]')
    df, _ = load(path)
    assert df["d"][0] == dt.date(2024, 1, 2)
    assert df["t"][0] == dt.datetime(2024, 1, 2, 10, 30)
    assert df["s"].dtype == pl.String


def test_structural_warnings(tmp_path):
    path = tmp_path / "odd.csv"
    path.write_text(",a,a\n")
    df, info = load(path)
    assert df.width == 3
    assert info.warnings == [
        "Dataset is empty (0 rows)",
        "1 unnamed column",
        "Duplicate column names: a",
    ]


def test_errors_are_short_and_readable(tmp_path):
    with pytest.raises(LoaderError, match="File not found"):
        load(tmp_path / "nope.csv")
    with pytest.raises(LoaderError, match="Not a file"):
        load(tmp_path)
    (tmp_path / "empty.csv").touch()
    with pytest.raises(LoaderError, match=r"empty\.csv is empty"):
        load(tmp_path / "empty.csv")
    (tmp_path / "bad.parquet").write_text("not parquet")
    with pytest.raises(LoaderError, match=r"Could not read bad\.parquet") as failure:
        load(tmp_path / "bad.parquet")
    assert "\n" not in str(failure.value)
    with pytest.raises(LoaderError, match="Unsupported format"):
        load_dataset(tmp_path / "empty.csv", format="sqlite")


def test_no_temporary_files_left_behind(tmp_path, monkeypatch):
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path / "tmp"))
    (tmp_path / "tmp").mkdir()
    path = tmp_path / "latin.csv"
    path.write_bytes("é,b\nà,2\n".encode("latin-1"))
    load(path)
    assert list((tmp_path / "tmp").iterdir()) == []


@pytest.mark.parametrize("name", ["photo.png", "renamed.csv"])
def test_binary_files_are_refused_by_name(tmp_path, name):
    path = tmp_path / name
    path.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + bytes(range(256)) * 4)
    with pytest.raises(LoaderError, match=f"{name} is not a text file. Supported formats: .*csv"):
        DataLoader().load(path)


def test_unknown_extension_is_read_as_csv_with_a_note(tmp_path):
    path = tmp_path / "table.dat"
    path.write_text("a,b\n1,2\n")
    loader = DataLoader()
    assert loader.load(path).columns == ["a", "b"]
    assert "'.dat' is not a known format" in loader.info.warnings[0]
