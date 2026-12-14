"""Offline unit tests for MocSurveyRouter default 11 sky masks and Euclid DR1 MOC loading."""

from __future__ import annotations

from pathlib import Path

import astropy.units as u
import pytest
from astropy.coordinates import SkyCoord

from astrav.surveys.moc_router import (
    EUCLID_DR1_MOC_FILENAME,
    LOTSS_DR2_MOC_FILENAME,
    MocSurveyRouter,
    ensure_lotss_dr2_moc,
    icrs_to_galactic,
    load_euclid_dr1_moc,
    load_lotss_dr2_moc,
)

EXPECTED_SURVEYS = [
    "5xmm_dr15",
    "decaps2",
    "erosita_de_dr2",
    "euclid_dr1_foundation",
    "legacy_dr10",
    "lotss",
    "panstarrs1",
    "racs",
    "sdss5_dr20_valis",
    "vhs_ukidss",
    "vlass",
]


@pytest.mark.unit
def test_default_11_surveys_and_exact_boundaries(tmp_path: Path) -> None:
    """All 11 default survey masks register and obey exact declination and Galactic bounds."""
    # Create a synthetic cached Euclid DR1-Foundation MOC around (53.12, -27.81).
    euclid_cone = MocSurveyRouter.cone_moc(53.12, -27.81, 1.0, max_depth=8)
    euclid_cone.save(str(tmp_path / EUCLID_DR1_MOC_FILENAME), format="fits", overwrite=True)

    loaded_euclid = load_euclid_dr1_moc(tmp_path)
    assert loaded_euclid is not None

    router = MocSurveyRouter.with_default_surveys(moc_dir=tmp_path)
    assert router.registered_surveys() == EXPECTED_SURVEYS

    # Euclid hit at (53.12, -27.81): also dec > -30 (PS1), dec > -40 (VLASS), dec <= 0 (VHS).
    assert router.covers("euclid_dr1_foundation", 53.12, -27.81)
    assert not router.covers("euclid_dr1_foundation", 200.0, 50.0)

    # Pan-STARRS1 exact dec > -30 boundary.
    assert router.covers("panstarrs1", 100.0, -29.9)
    assert not router.covers("panstarrs1", 100.0, -30.0)

    # VLASS (dec > -40) vs RACS (dec <= -40) strict complementarity.
    assert router.covers("vlass", 120.0, -39.99)
    assert not router.covers("racs", 120.0, -39.99)
    assert not router.covers("vlass", 120.0, -40.0)
    assert router.covers("racs", 120.0, -40.0)
    assert router.covers("racs", 120.0, -75.0)

    # LoTSS exact dec > 0 boundary.
    assert router.covers("lotss", 180.0, 0.01)
    assert not router.covers("lotss", 180.0, 0.0)

    # eROSITA-DE DR2 exact Western Galactic hemisphere (180 < l < 360).
    west_gal = SkyCoord(l=270.0 * u.deg, b=30.0 * u.deg, frame="galactic").icrs
    east_gal = SkyCoord(l=90.0 * u.deg, b=30.0 * u.deg, frame="galactic").icrs
    assert router.covers("erosita_de_dr2", float(west_gal.ra.deg), float(west_gal.dec.deg))
    assert not router.covers("erosita_de_dr2", float(east_gal.ra.deg), float(east_gal.dec.deg))

    # DECaPS2 southern Galactic plane (|b| <= 10, l in [240, 360) U [0, 5]).
    decaps_pt = SkyCoord(l=290.0 * u.deg, b=2.0 * u.deg, frame="galactic").icrs
    assert router.covers("decaps2", float(decaps_pt.ra.deg), float(decaps_pt.dec.deg))
    assert not router.covers("legacy_dr10", float(decaps_pt.ra.deg), float(decaps_pt.dec.deg))

    # All-sky archives.
    assert router.covers("5xmm_dr15", 10.0, -80.0)
    assert router.covers("sdss5_dr20_valis", 10.0, -80.0)

    l_deg, b_deg = icrs_to_galactic(float(west_gal.ra.deg), float(west_gal.dec.deg))
    assert l_deg == pytest.approx(270.0, abs=1e-4)
    assert b_deg == pytest.approx(30.0, abs=1e-4)


@pytest.mark.unit
def test_lotss_dr2_moc_routing_and_offline_fallback(tmp_path: Path) -> None:
    """Cached LoTSS DR2 MOC skips out-of-footprint dec > 0 targets; offline ensure returns None."""
    # Offline / unreachable URL returns None cleanly without raising.
    assert (
        ensure_lotss_dr2_moc(tmp_path, url="http://127.0.0.1:1/unreachable.fits", timeout_s=0.2)
        is None
    )
    assert load_lotss_dr2_moc(tmp_path) is None

    # Save a synthetic LoTSS DR2 MOC covering only a 2-deg cone around (210.0, 50.0).
    lotss_cone = MocSurveyRouter.cone_moc(210.0, 50.0, 2.0, max_depth=8)
    lotss_path = tmp_path / LOTSS_DR2_MOC_FILENAME
    lotss_cone.save(str(lotss_path), format="fits", overwrite=True)

    assert load_lotss_dr2_moc(tmp_path) is not None
    assert ensure_lotss_dr2_moc(tmp_path) == lotss_path

    router = MocSurveyRouter.with_default_surveys(moc_dir=tmp_path)
    assert router.covers("lotss", 210.0, 50.0) is True
    # Northern dec > 0 target outside the LoTSS DR2 footprint must NOT be routed to LoTSS.
    assert router.covers("lotss", 10.0, 25.0) is False
    assert router.covers("lotss", 180.0, -10.0) is False
