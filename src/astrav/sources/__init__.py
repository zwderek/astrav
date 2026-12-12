"""Layer 4 candidate ingestion SourcePlugins."""

from astrav.sources.coldcase import ColdCaseTableSource
from astrav.sources.controls import (
    GaiaDr4ControlSource,
    build_gaia_dr4_control_pool_adql,
    evaluate_control_match_balance,
    fetch_gaia_dr4_control_pool,
    match_controls,
    write_control_catalog,
)
from astrav.sources.sweep import PreRegisteredSweepSource

__all__ = [
    "ColdCaseTableSource",
    "GaiaDr4ControlSource",
    "PreRegisteredSweepSource",
    "build_gaia_dr4_control_pool_adql",
    "evaluate_control_match_balance",
    "fetch_gaia_dr4_control_pool",
    "match_controls",
    "write_control_catalog",
]
