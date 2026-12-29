"""Draw the pictures in the README by driving the real application.

Needs Chromium (or Chrome) to turn Textual's SVG screenshots into PNG, and
ImageMagick for the animated tour.

    uv run python scripts/screenshots.py
"""

import asyncio
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from rich.console import Console
from rich.text import Text

from datatui.tui.app import DatatuiApp

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "examples" / "rides.csv"
OUTPUT = ROOT / "assets" / "screenshots"

# Name, terminal size, theme, and the keys that lead there.
STILLS = [
    ("overview", (132, 38), "dark", ["1"]),
    ("missing", (132, 38), "dark", ["4"]),
    ("correlations", (132, 38), "dark", ["6"]),
    ("plots", (132, 38), "dark", ["8", "down", "down", "down", "down"]),
    ("column", (132, 38), "dark", ["3", *["down"] * 8, "enter"]),
    ("light", (132, 38), "light", ["7", "down"]),
    ("small", (80, 24), "contrast", ["7"]),
]

# Keys and how long to stay on what they show, in hundredths of a second.
TOUR = [
    ("1", 220), ("down", 90), ("enter", 260), ("down", 170), ("5", 130), ("down", 170),
    ("6", 200), ("down", 130), ("m", 170), ("7", 130), ("down", 130), ("plus", 90), ("plus", 130),
    ("enter", 240), ("escape", 60), ("8", 130), ("down", 90), ("down", 90), ("down", 90),
    ("down", 200), ("t", 170), ("1", 200),
]  # fmt: skip


async def settle(app, pilot):
    for _ in range(3):
        await pilot.pause(0.08)
        await app.workers.wait_for_complete()
    await pilot.pause(0.7)  # lets the score finish counting up


async def capture(size, theme, steps):
    """Yield the screen as SVG after each group of keys."""
    app = DatatuiApp(DATA, theme=theme)
    async with app.run_test(size=size) as pilot:
        await settle(app, pilot)
        for keys in steps:
            await pilot.press(*keys)
            await settle(app, pilot)
            yield app.export_screenshot(title="datatui examples/rides.csv")


def command_output(*arguments: str) -> str:
    """Run a command as in a terminal 100 columns wide, and return it as SVG."""
    environment = {**os.environ, "FORCE_COLOR": "1", "COLORTERM": "truecolor", "COLUMNS": "100"}
    result = subprocess.run(
        [sys.executable, "-m", "datatui", *arguments, str(DATA.relative_to(ROOT))],
        cwd=ROOT, env=environment, capture_output=True, text=True, check=True,
    )  # fmt: skip
    console = Console(record=True, width=100, file=open(os.devnull, "w"))  # noqa: SIM115
    console.print(Text(f"$ datatui {' '.join(arguments)} examples/rides.csv\n", "bold"))
    console.print(Text.from_ansi(result.stdout))
    return console.export_svg(title="datatui")


def rasterise(browser: str, svg: str, path: Path, scale: float = 1.0) -> None:
    """Draw with a browser: other converters misplace the characters."""
    width, height = (float(part) for part in svg.split('viewBox="0 0 ')[1].split('"')[0].split())
    with tempfile.TemporaryDirectory(prefix="datatui-") as folder:
        page = Path(folder, "page.html")
        page.write_text(f"<body style='margin:0;overflow:hidden'>{svg}</body>", encoding="utf-8")
        subprocess.run(
            [
                browser, "--headless=new", "--disable-gpu", "--hide-scrollbars",
                f"--user-data-dir={folder}/profile", "--default-background-color=00000000",
                f"--force-device-scale-factor={scale}",
                f"--window-size={int(width + 0.99)},{int(height + 0.99)}",
                f"--screenshot={path}", page.as_uri(),
            ],
            check=True, capture_output=True, timeout=60,
        )  # fmt: skip


async def main() -> None:
    names = ("chromium", "chromium-browser", "google-chrome", "chrome")
    browser = next(filter(None, map(shutil.which, names)), None)
    if browser is None:
        sys.exit("Chromium or Chrome is needed to draw the screenshots")
    OUTPUT.mkdir(parents=True, exist_ok=True)

    pictures: dict[Path, str] = {OUTPUT / "command.png": command_output("missing")}
    for name, size, theme, keys in STILLS:
        async for svg in capture(size, theme, [keys]):
            pictures[OUTPUT / f"{name}.png"] = svg

    with tempfile.TemporaryDirectory(prefix="datatui-tour-") as folder:
        frames = []
        async for svg in capture((112, 32), "dark", [[key] for key, _ in TOUR]):
            frames.append(Path(folder, f"{len(frames):03}.png"))
            pictures[frames[-1]] = svg
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(lambda item: rasterise(browser, item[1], item[0]), pictures.items()))
        for path in OUTPUT.glob("*.png"):
            if magick := shutil.which("magick"):
                # The pictures use few colours, so a palette keeps them small.
                subprocess.run(
                    [magick, path, "+dither", "-colors", "255", f"PNG8:{path}"], check=True
                )
        if magick := shutil.which("magick"):
            timed = [part for (_, delay), f in zip(TOUR, frames, strict=True)
                     for part in ("-delay", str(delay), str(f))]  # fmt: skip
            subprocess.run(
                [magick, *timed, "-loop", "0", "-background", "#0b1420", "-alpha", "remove",
                 "+dither", "-colors", "96", "-layers", "optimize", OUTPUT / "tour.gif"],
                check=True,
            )  # fmt: skip
    for path in sorted(OUTPUT.iterdir()):
        print(f"{path.relative_to(ROOT)}  {path.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    asyncio.run(main())
