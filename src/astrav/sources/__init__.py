"""Layer 4 candidate ingestion SourcePlugins."""

from astrav.sources.coldcase import ColdCaseTableSource
from astrav.sources.controls import (
    GaiaDr4ControlSource,
    assign_stratified_splits,
    build_gaia_allwise_control_pool_adql,
    build_gaia_dr4_control_pool_adql,
    compute_w1_w3_excess,
    compute_w3_snr,
    evaluate_control_match_balance,
    fetch_gaia_dr4_control_pool,
    fit_clean_w1_w3_locus,
    match_controls,
    match_controls_with_split,
    match_excess_controls,
    write_control_catalog,
)
from astrav.sources.sweep import PreRegisteredSweepSource

__all__ = [
    "ColdCaseTableSource",
    "GaiaDr4ControlSource",
    "PreRegisteredSweepSource",
    "assign_stratified_splits",
    "build_gaia_allwise_control_pool_adql",
    "build_gaia_dr4_control_pool_adql",
    "compute_w1_w3_excess",
    "compute_w3_snr",
    "evaluate_control_match_balance",
    "fetch_gaia_dr4_control_pool",
    "fit_clean_w1_w3_locus",
    "match_controls",
    "match_controls_with_split",
    "match_excess_controls",
    "write_control_catalog",
]
