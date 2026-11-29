"""Outputs by FEBio's names: the registry of plot variables and log data.

    registry    FEBio's plot variable names, their types and producers

Design note: docs/design/output.md.
"""

from .registry import PLOT_VARIABLES, PlotVariable, plot_variable, register, requested

__all__ = ["PLOT_VARIABLES", "PlotVariable", "plot_variable", "register", "requested"]
