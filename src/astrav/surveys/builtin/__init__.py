"""Built-in survey plugins registered under ``astrav.surveys`` entry points."""

from astrav.surveys.builtin.gaia_dr4 import (
    DATAMODEL_GAIA,
    DATAMODEL_STANDARD,
    DR3_NEIGHBOURHOOD_TABLE,
    OBMT_NS_THRESHOLD,
    GaiaDr4SurveyPlugin,
    build_dr3_upload_votable,
    compute_bp_rp_excess_factor,
    compute_neighbor_ratios,
    normalize_gaia_dr4_obmt,
)
from astrav.surveys.builtin.legacy import TIER_RESOLUTION_ARCSEC, LegacyDr10SurveyPlugin
from astrav.surveys.builtin.neowise import (
    NeowiseSurveyPlugin,
    compute_neowise_lightcurve_stats,
    compute_stetson_j,
    compute_w4_cirrus_variance,
    evaluate_comotion_gate,
)
from astrav.surveys.builtin.radio import RadioCutoutSurveyPlugin, measure_radio_cutout_snr
from astrav.surveys.builtin.vetting import VettingSurveyPlugin

__all__ = [
    "DATAMODEL_GAIA",
    "DATAMODEL_STANDARD",
    "DR3_NEIGHBOURHOOD_TABLE",
    "OBMT_NS_THRESHOLD",
    "TIER_RESOLUTION_ARCSEC",
    "GaiaDr4SurveyPlugin",
    "LegacyDr10SurveyPlugin",
    "NeowiseSurveyPlugin",
    "RadioCutoutSurveyPlugin",
    "VettingSurveyPlugin",
    "build_dr3_upload_votable",
    "compute_bp_rp_excess_factor",
    "compute_neighbor_ratios",
    "compute_neowise_lightcurve_stats",
    "compute_stetson_j",
    "compute_w4_cirrus_variance",
    "evaluate_comotion_gate",
    "measure_radio_cutout_snr",
    "normalize_gaia_dr4_obmt",
]
