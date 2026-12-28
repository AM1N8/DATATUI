"""The views, in the order of the sidebar."""

from datatui.tui.views.base import View
from datatui.tui.views.correlations import CorrelationsView
from datatui.tui.views.distributions import DistributionsView
from datatui.tui.views.missing import MissingView
from datatui.tui.views.outliers import OutliersView
from datatui.tui.views.overview import OverviewView
from datatui.tui.views.plots import PlotsView
from datatui.tui.views.schema import SchemaView
from datatui.tui.views.statistics import StatisticsView

__all__ = ["GROUPS", "VIEWS"]

GROUPS: list[tuple[str, list[type[View]]]] = [
    ("Explore", [OverviewView, SchemaView, StatisticsView]),
    ("Diagnose", [MissingView, OutliersView, CorrelationsView, DistributionsView]),
    ("Export", [PlotsView]),
]

VIEWS: list[type[View]] = [view for _, views in GROUPS for view in views]
