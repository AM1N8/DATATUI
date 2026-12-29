# Architecture

DataTUI has three front ends (the explorer, the command line and the report) over one analysis core.
The core knows nothing about how its results are shown.

```
 file ─▶ core/loader ─▶ core/analyzer ─┬─▶ tui/       interactive explorer
                          │            ├─▶ cli/       commands, JSON, TSV
                          │            └─▶ reports/   one HTML file
                          │
                          ├─ kinds, schema, statistics, missing,
                          │  outliers, correlations, distributions
                          └─ insights: what is worth saying, ranked
```

| Module | Responsibility |
|---|---|
| `core/loader.py` | Reads a file and describes problems as `LoaderError`, whose message is safe to show |
| `core/kinds.py` | Decides once whether a column is numeric, categorical, text and so on |
| `core/analyzer.py` | Runs each analysis at most once per dataset and shares it between threads |
| `core/insights.py` | Turns results into findings, each naming the view that holds the evidence |
| `palette.py` | Every colour, for the terminal, the images and the report |
| `formatting.py` | Every number, date and name, so they read the same everywhere |
| `render.py` | Results as Rich tables, used by both the commands and the explorer |
| `visualizers/terminal.py` | Charts drawn with block and braille characters |
| `visualizers/plots.py` | The same charts as Matplotlib figures |
| `visualizers/catalog.py` | Describes each plot once: its fields, preview and exporter |
| `tui/views/base.py` | What views share: loading, filtering, sorting, details, errors |

## Decisions worth knowing

- **Results are cached, not recomputed.** `DataAnalyzer` guards each result with its own lock, so a
  view that needs correlations while the sidebar is computing them waits instead of starting again.
- **The interface never analyses on its main thread.** `View.analyse` and `TableView.detail` run in
  workers and must not touch widgets; `View.show` receives the result on the main thread.
- **A plot is declared, not coded twice.** The Plots view builds its form, and the command line checks
  its options, from the fields in `catalog.py`.
- **Data is never treated as markup.** Column names and values are wrapped in `Text`, escaped in the
  report, and kept away from Matplotlib's maths parser, so a column may be called `[b]` or `$x$`.
- **Colour is never the only signal.** Kinds have glyphs, severities have marks, gauges change
  weight. The chart colours are chosen to stay distinct with colour blindness.

## Adding to it

- **A view:** subclass `TableView` in `tui/views/`, define `HEADINGS`, `rows` and `detail`, and list it
  in `tui/views/__init__.py`. Its number key, sidebar entry and palette command follow from that.
- **A plot:** write a preview and an exporter, then add a `PlotType` to `catalog.py`.
- **A finding:** add a rule to `core/insights.py`. All three front ends will show it.
- **A setting:** add a field to `Settings` in `config.py`.

## Tests

`tests/test_tui.py` drives the real application without a terminal, at several sizes and with
awkward files. Statistics are checked against SciPy or worked examples. `tests/conftest.py` holds a
small dataset with known defects and a set of inputs that have broken the code before.
