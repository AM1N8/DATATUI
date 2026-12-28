"""DataTUI: understand a dataset without leaving the terminal."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("datatui")
except PackageNotFoundError:  # running from a source tree that was never installed
    __version__ = "0.0.0"

__all__ = ["__version__"]
