"""Outputs by FEBio's names: the registry of plot variables and log data.

    registry    FEBio's plot variable names, their types and producers
    logdata     FEBio's <logfile> records and log names, and the writer

Design note: docs/design/output.md.
"""

from .logdata import log_records, read_data_file, write_logfile
from .registry import PLOT_VARIABLES, PlotVariable, plot_variable, produced, register, requested

__all__ = [
    "PLOT_VARIABLES",
    "PlotVariable",
    "log_records",
    "plot_variable",
    "produced",
    "read_data_file",
    "register",
    "requested",
    "write_logfile",
]
