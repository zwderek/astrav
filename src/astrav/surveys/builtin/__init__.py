"""Built-in survey plugins registered under ``astrav.surveys`` entry points."""

from astrav.surveys.builtin.gaia_dr4 import (
    DATAMODEL_GAIA,
    DATAMODEL_STANDARD,
    DR3_NEIGHBOURHOOD_TABLE,
    OBMT_NS_THRESHOLD,
    GaiaDr4SurveyPlugin,
    normalize_gaia_dr4_obmt,
)
from astrav.surveys.builtin.legacy import LegacyDr10SurveyPlugin
from astrav.surveys.builtin.neowise import NeowiseSurveyPlugin
from astrav.surveys.builtin.radio import RadioCutoutSurveyPlugin

__all__ = [
    "DATAMODEL_GAIA",
    "DATAMODEL_STANDARD",
    "DR3_NEIGHBOURHOOD_TABLE",
    "OBMT_NS_THRESHOLD",
    "GaiaDr4SurveyPlugin",
    "LegacyDr10SurveyPlugin",
    "NeowiseSurveyPlugin",
    "RadioCutoutSurveyPlugin",
    "normalize_gaia_dr4_obmt",
]
