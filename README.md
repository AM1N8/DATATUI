<p align="center">
  <img src="assets/logo_TUI.png" alt="DataTUI" width="460">
</p>

<p align="center">
  <b>Understand a dataset without leaving the terminal.</b><br>
  An interactive explorer, a scriptable command line and a shareable report, from one file.
</p>

![A tour of the interface: findings, missing values, correlations, distributions and plots](assets/screenshots/tour.gif)

Point DataTUI at a CSV, Parquet, Excel or JSON file. It works out what each column is, grades the
data, and tells you what deserves attention: gaps, duplicates, outliers, columns that repeat each
other. Every claim leads to the evidence behind it.

## Quick start

You need Python 3.11 or newer and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/AM1N8/DATATUI.git
cd DATATUI
uv run datatui tui examples/rides.csv
```

To have `datatui` available everywhere:

```bash
uv tool install git+https://github.com/AM1N8/DATATUI.git
```

`pip install git+https://github.com/AM1N8/DATATUI.git` works too.

## The explorer

`datatui tui FILE` opens eight views. Each one starts with what it found, in a sentence, then lists
the results and explains the highlighted row beside them.

| View | What it answers |
|---|---|
| **1 Overview** | How good is this data, and what should I look at first? |
| **2 Schema** | What does each column hold, and how is it stored? |
| **3 Statistics** | What is typical, lowest and highest? |
| **4 Missing** | Where are the gaps, and which column explains them? |
| **5 Outliers** | Which values and rows stand apart, by three methods? |
| **6 Correlations** | Which columns move together, whatever their types? |
| **7 Distributions** | What shape is each number, and could it be normal? |
| **8 Plots** | Ten kinds of plot, previewed live and saved as PNG, SVG or PDF |

It looks for the reason behind gaps, not just their number. Here it has found that `electric`
decides whether `battery_pct` has a value:

![The Missing view, explaining the gaps in battery_pct](assets/screenshots/missing.png)

Press <kbd>enter</kbd> on a column to see everything known about it in one place:

![Everything about one column](assets/screenshots/column.png)

The layout adapts to the terminal, from about 50 columns to full screen, and comes in dark, light
and high contrast. Marks and shapes back up every colour.

<p>
  <img src="assets/screenshots/light.png" alt="The Distributions view in the light theme" width="62%">
  <img src="assets/screenshots/small.png" alt="The same view in high contrast at 80 by 24" width="36%">
</p>

### Keys

| Key | Action |
|---|---|
| <kbd>1</kbd> to <kbd>8</kbd>, <kbd>[</kbd> <kbd>]</kbd> | go to a view |
| <kbd>enter</kbd> | open the highlighted finding, column or pair |
| <kbd>/</kbd> | filter by name |
| <kbd>s</kbd>, <kbd>S</kbd> | sort by the next column, reverse the order |
| <kbd>m</kbd> | change the measure, in Correlations |
| <kbd>+</kbd>, <kbd>-</kbd> | more or fewer bins, in Distributions |
| <kbd>x</kbd> | save the image, in Plots |
| <kbd>e</kbd> | export the HTML report |
| <kbd>r</kbd> | read the file again |
| <kbd>t</kbd> | change the theme |
| <kbd>ctrl</kbd>+<kbd>p</kbd> | search every command and column |
| <kbd>?</kbd>, <kbd>q</kbd> | help, quit |

The mouse works as well: click a view, a row or a heading.

## The command line

The same analyses are available as commands, for a quick look or a script.

```bash
datatui inspect data.csv                      # size, quality, findings and first rows
datatui missing data.csv                      # gaps, and what explains them
datatui outliers data.csv --column price      # one column in detail
datatui visualize data.csv --type scatter --x distance_km --y fare_eur --preview
datatui visualize data.csv                    # a gallery of plots in ./plots
datatui report data.csv --open                # one HTML file that works offline
```

![The output of datatui missing](assets/screenshots/command.png)

The analysis commands take `--json` for structured results and `--quiet` for bare tab-separated
values:

```bash
datatui schema data.parquet --json | jq '.columns | keys'
datatui missing data.csv --quiet | sort -k2 -n -r | head -3
```

Run `datatui --help` for the full list, or `datatui COMMAND --help` for one command.

## Files it reads

CSV, TSV and other delimited text, JSON, JSON Lines, Parquet, Arrow, Feather and Excel (`.xlsx` and
`.xls`). The delimiter and the text encoding are detected. Repeated or empty column names are
repaired, and you are told when that happens.

## Settings

`datatui config --init` creates a settings file, and `datatui config` shows what is in use.

```toml
theme = "dark"          # dark, light or contrast
bins = 30               # histogram bins, 2 to 200
plot_dir = "plots"
plot_format = "png"     # png, svg or pdf
dpi = 200               # 30 to 1200, for png only
```

An environment variable such as `DATATUI_THEME=light` overrides the file, and a command option
overrides both.

## How the results are worked out

- **Quality** is a score out of 100: 40% completeness (the average of filled cells and fully filled
  rows), 20% rows that are not duplicates, 20% values within the normal range, and 20% a clean schema.
- **Outliers** are found by interquartile range, z-score and median absolute deviation. Unusual rows
  come from an isolation forest over the numeric columns.
- **Correlations** use Pearson and Spearman between numbers, Cramér's V between categories, and the
  correlation ratio between a number and a category.
- **Gaps** are compared with the values and the gaps of every other column. The match is a hint, not
  a proof of cause.
- **Large files** are sampled where every row would add time but not insight: normality tests, the
  causes of gaps, and the points in scatter plots. The search for unusual rows stops at 100,000 rows.

A Parquet file of 1 million rows by 15 columns opened in 0.3 seconds on the development machine, and
the views were all ready after about 7. Work happens in the background, so the interface stays
responsive meanwhile. The whole file has to fit in memory.

## Development

```bash
uv sync                                       # install everything
uv run pytest -n auto                         # run the tests
uv run ruff check && uv run ruff format --check
uv run python scripts/screenshots.py          # redraw the pictures above
```

[ARCHITECTURE.md](ARCHITECTURE.md) explains how the code is laid out and where to add to it.
`examples/rides.csv` is invented data; `examples/make_rides.py` writes it.

Built with [Textual](https://textual.textualize.io), [Rich](https://rich.readthedocs.io),
[Polars](https://pola.rs), [SciPy](https://scipy.org), [scikit-learn](https://scikit-learn.org) and
[Matplotlib](https://matplotlib.org).
