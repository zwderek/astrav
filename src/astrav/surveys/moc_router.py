"""Sky footprint routing using ``mocpy``, ``cdshealpix``, and exact coordinate sky masks."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import astropy.units as u
import cdshealpix
import httpx
from astropy.coordinates import Latitude, Longitude, SkyCoord
from mocpy import MOC

EUCLID_DR1_MOC_FILENAME = "euclid_dr1_foundation.moc.fits"
LEGACY_DR10_MOC_FILENAME = "legacy_dr10.moc.fits"
LEGACY_DR10_MOC_URL = (
    "https://alasky.cds.unistra.fr/DESI-legacy-surveys/DR10/"
    "CDS_P_DESI-Legacy-Surveys_DR10_color/Moc.fits"
)
LOTSS_DR2_MOC_FILENAME = "lotss_dr2.moc.fits"
LOTSS_DR2_MOC_URL = "https://hips.astron.nl/ASTRON/P/lotss_dr2_high/Moc.fits"
UKIDSS_LAS_MOC_FILENAME = "ukidss_las.moc.fits"
UKIDSS_LAS_MOC_URL = "https://alasky.cds.unistra.fr/WFAU/wfau.roe.ac.uk_P_UKIDSS_LAS_K/Moc.fits"

SkyMaskPredicate = Callable[[float, float, float, float], bool]


def coerce_sky_angles(ra_deg: float, dec_deg: float) -> tuple[Longitude, Latitude]:
    """Strictly coerce scalar degrees to ``astropy.coordinates.Longitude`` / ``Latitude``."""
    return Longitude(ra_deg, unit=u.deg), Latitude(dec_deg, unit=u.deg)


def icrs_to_galactic(ra_deg: float, dec_deg: float) -> tuple[float, float]:
    """Convert ICRS ``(ra_deg, dec_deg)`` to Galactic ``(l_deg, b_deg)`` in degrees."""
    lon, lat = coerce_sky_angles(ra_deg, dec_deg)
    gal = SkyCoord(ra=lon, dec=lat, frame="icrs").galactic
    return float(gal.l.deg) % 360.0, float(gal.b.deg)


def healpix_nested_index(ra_deg: float, dec_deg: float, *, depth: int = 8) -> int:
    """Compute the nested HEALPix cell index using strict ``Longitude``/``Latitude`` types."""
    lon, lat = coerce_sky_angles(ra_deg, dec_deg)
    ipix: Any = cdshealpix.lonlat_to_healpix(lon, lat, depth)
    return int(ipix.flat[0]) if hasattr(ipix, "flat") else int(ipix)


def _legacy_dr10_mask(_ra: float, dec: float, _l: float, b: float) -> bool:
    """DESI Legacy Imaging Surveys DR10 offline fallback footprint (|b| > 17.5 deg)."""
    if dec <= 32.0 and abs(b) > 17.5:
        return True
    return 32.0 < dec <= 84.0 and b > 17.5


def _decaps2_mask(_ra: float, dec: float, l_deg: float, b: float) -> bool:
    """DECaPS2 southern Galactic plane survey (|b| <= 10, l in [240, 360) U [0, 5])."""
    return dec < -10.0 and abs(b) <= 10.0 and (l_deg >= 240.0 or l_deg <= 5.0)


def _panstarrs1_mask(_ra: float, dec: float, _l: float, _b: float) -> bool:
    """Pan-STARRS1 3pi footprint (dec > -30 deg)."""
    return dec > -30.0


def _vhs_ukidss_mask(_ra: float, dec: float, _l: float, _b: float) -> bool:
    """Combined VHS (dec <= 0) and UKIDSS (0 < dec <= 60) near-infrared sky coverage."""
    return dec <= 60.0


def _vlass_mask(_ra: float, dec: float, _l: float, _b: float) -> bool:
    """VLASS radio survey footprint (dec > -40 deg)."""
    return dec > -40.0


def _racs_mask(_ra: float, dec: float, _l: float, _b: float) -> bool:
    """ASKAP RACS southern radio survey footprint (dec <= -40 deg)."""
    return dec <= -40.0


def _lotss_mask(_ra: float, dec: float, _l: float, _b: float) -> bool:
    """LOFAR LoTSS northern radio survey footprint (dec > 0 deg)."""
    return dec > 0.0


def _erosita_de_dr2_mask(_ra: float, _dec: float, l_deg: float, _b: float) -> bool:
    """eROSITA-DE Western Galactic hemisphere footprint (180 < l < 360 deg)."""
    return 180.0 < l_deg < 360.0


def _all_sky_mask(_ra: float, _dec: float, _l: float, _b: float) -> bool:
    """All-sky pointed or dual-hemisphere archive availability mask."""
    return True


DEFAULT_ANALYTIC_MASKS: dict[str, SkyMaskPredicate] = {
    "legacy_dr10": _legacy_dr10_mask,
    "decaps2": _decaps2_mask,
    "panstarrs1": _panstarrs1_mask,
    "vhs_ukidss": _vhs_ukidss_mask,
    "vlass": _vlass_mask,
    "racs": _racs_mask,
    "lotss": _lotss_mask,
    "erosita_de_dr2": _erosita_de_dr2_mask,
    "5xmm_dr15": _all_sky_mask,
    "sdss5_dr20_valis": _all_sky_mask,
}


def load_legacy_dr10_moc(moc_dir: str | Path = "./data/mocs") -> MOC | None:
    """Load cached official DESI Legacy Surveys DR10 MOC from disk if available."""
    candidate = Path(moc_dir) / LEGACY_DR10_MOC_FILENAME
    if candidate.exists():
        try:
            return _load_spatial_moc_fits(candidate)
        except Exception:
            return None
    return None


def ensure_legacy_dr10_moc(
    moc_dir: str | Path = "./data/mocs",
    *,
    url: str = LEGACY_DR10_MOC_URL,
    timeout_s: float = 30.0,
) -> Path | None:
    """Download and cache the official DESI Legacy DR10 MOC FITS file, returning None if offline."""
    base = Path(moc_dir)
    target = base / LEGACY_DR10_MOC_FILENAME
    if target.exists():
        try:
            _load_spatial_moc_fits(target)
            return target
        except Exception:
            target.unlink(missing_ok=True)
    try:
        with httpx.Client(timeout=timeout_s, follow_redirects=True) as client:
            resp = client.get(url)
        if resp.status_code != 200 or not resp.content.startswith(b"SIMPLE  ="):
            return None
        base.mkdir(parents=True, exist_ok=True)
        tmp_path = target.with_suffix(".fits.tmp")
        tmp_path.write_bytes(resp.content)
        spatial_moc = _load_spatial_moc_fits(tmp_path)
        spatial_moc.save(str(tmp_path), format="fits", overwrite=True)
        tmp_path.replace(target)
        return target
    except Exception:
        return None


def load_lotss_dr2_moc(moc_dir: str | Path = "./data/mocs") -> MOC | None:
    """Load cached official LOFAR LoTSS DR2 MOC from disk if available."""
    base = Path(moc_dir)
    for filename in (LOTSS_DR2_MOC_FILENAME, "lotss.moc.fits"):
        candidate = base / filename
        if candidate.exists():
            try:
                return MOC.from_fits(str(candidate))
            except Exception:
                return None
    return None


def ensure_lotss_dr2_moc(
    moc_dir: str | Path = "./data/mocs",
    *,
    url: str = LOTSS_DR2_MOC_URL,
    timeout_s: float = 30.0,
) -> Path | None:
    """Download and cache the official LoTSS DR2 MOC FITS file, returning None if offline."""
    base = Path(moc_dir)
    target = base / LOTSS_DR2_MOC_FILENAME
    if target.exists():
        try:
            MOC.from_fits(str(target))
            return target
        except Exception:
            target.unlink(missing_ok=True)
    try:
        with httpx.Client(timeout=timeout_s, follow_redirects=True) as client:
            resp = client.get(url)
        if resp.status_code != 200 or not resp.content.startswith(b"SIMPLE  ="):
            return None
        base.mkdir(parents=True, exist_ok=True)
        tmp_path = target.with_suffix(".fits.tmp")
        tmp_path.write_bytes(resp.content)
        MOC.from_fits(str(tmp_path))
        tmp_path.replace(target)
        return target
    except Exception:
        return None


def _load_spatial_moc_fits(path: Path) -> MOC:
    """Load a spatial FITS MOC, projecting space-time MOCs (STMOC) onto sky space if needed."""
    try:
        return MOC.from_fits(str(path))
    except Exception:
        from mocpy import STMOC

        stmoc = STMOC.from_fits(str(path))
        return stmoc.query_by_time(stmoc.min_time, stmoc.max_time)


def load_ukidss_las_moc(moc_dir: str | Path = "./data/mocs") -> MOC | None:
    """Load cached official UKIDSS LAS K MOC from disk if available."""
    base = Path(moc_dir)
    for filename in (UKIDSS_LAS_MOC_FILENAME, "ukidss_las_k.moc.fits"):
        candidate = base / filename
        if candidate.exists():
            try:
                return _load_spatial_moc_fits(candidate)
            except Exception:
                return None
    return None


def ensure_ukidss_las_moc(
    moc_dir: str | Path = "./data/mocs",
    *,
    url: str = UKIDSS_LAS_MOC_URL,
    timeout_s: float = 30.0,
) -> Path | None:
    """Download and cache the official UKIDSS LAS K MOC FITS file, returning None if offline."""
    base = Path(moc_dir)
    target = base / UKIDSS_LAS_MOC_FILENAME
    if target.exists():
        try:
            _load_spatial_moc_fits(target)
            return target
        except Exception:
            target.unlink(missing_ok=True)
    try:
        with httpx.Client(timeout=timeout_s, follow_redirects=True) as client:
            resp = client.get(url)
        if resp.status_code != 200 or not resp.content.startswith(b"SIMPLE  ="):
            return None
        base.mkdir(parents=True, exist_ok=True)
        tmp_path = target.with_suffix(".fits.tmp")
        tmp_path.write_bytes(resp.content)
        spatial_moc = _load_spatial_moc_fits(tmp_path)
        spatial_moc.save(str(tmp_path), format="fits", overwrite=True)
        tmp_path.replace(target)
        return target
    except Exception:
        return None


def load_euclid_dr1_moc(moc_dir: str | Path = "./data/mocs") -> MOC | None:
    """Load cached official Euclid DR1-Foundation MOC (or union of wide + deep) from disk."""
    base = Path(moc_dir)
    combined = base / EUCLID_DR1_MOC_FILENAME
    if combined.exists():
        return MOC.from_fits(str(combined))

    wide = base / "euclid_dr1_wide.moc.moc.fits"
    deep = base / "euclid_dr1_deep.moc.moc.fits"
    loaded: list[MOC] = []
    if wide.exists():
        loaded.append(MOC.from_fits(str(wide)))
    if deep.exists():
        loaded.append(MOC.from_fits(str(deep)))
    if not loaded:
        return None
    merged = loaded[0] if len(loaded) == 1 else loaded[0].union(loaded[1])
    combined.parent.mkdir(parents=True, exist_ok=True)
    merged.save(str(combined), format="fits", overwrite=True)
    return merged


class MocSurveyRouter:
    """Concrete MOC and analytic sky-mask router selecting surveys covering a sky coordinate."""

    def __init__(
        self,
        footprints: dict[str, MOC] | None = None,
        masks: dict[str, SkyMaskPredicate] | None = None,
    ) -> None:
        self._footprints: dict[str, MOC] = dict(footprints or {})
        self._masks: dict[str, SkyMaskPredicate] = dict(masks or {})

    @staticmethod
    def cone_moc(
        ra_deg: float,
        dec_deg: float,
        radius_deg: float,
        *,
        max_depth: int = 8,
    ) -> MOC:
        """Build a ``mocpy.MOC`` cone footprint around ``(ra_deg, dec_deg)``."""
        lon, lat = coerce_sky_angles(ra_deg, dec_deg)
        return MOC.from_cone(
            lon=lon,
            lat=lat,
            radius=radius_deg * u.deg,
            max_depth=max_depth,
        )

    @classmethod
    def with_default_surveys(
        cls,
        *,
        moc_dir: str | Path = "./data/mocs",
    ) -> MocSurveyRouter:
        """Build a router pre-populated with all 11 default survey coverage masks."""
        router = cls()
        router.register_default_surveys(moc_dir=moc_dir)
        return router

    def register_footprint(self, survey_name: str, footprint: MOC) -> None:
        """Register an explicit ``mocpy.MOC`` footprint for ``survey_name``."""
        self._footprints[survey_name] = footprint
        self._masks.pop(survey_name, None)

    def register_moc_file(self, survey_name: str, moc_path: str | Path) -> MOC:
        """Load a FITS MOC from ``moc_path`` and register it for ``survey_name``."""
        moc = MOC.from_fits(str(moc_path))
        self.register_footprint(survey_name, moc)
        return moc

    def register_mask(self, survey_name: str, predicate: SkyMaskPredicate) -> None:
        """Register an exact ``(ra, dec, l, b) -> bool`` sky mask for ``survey_name``."""
        self._masks[survey_name] = predicate
        self._footprints.pop(survey_name, None)

    def register_cone(
        self,
        survey_name: str,
        *,
        ra_deg: float,
        dec_deg: float,
        radius_deg: float,
        max_depth: int = 8,
    ) -> MOC:
        """Register a cone footprint for ``survey_name`` and return the created ``MOC``."""
        moc = self.cone_moc(ra_deg, dec_deg, radius_deg, max_depth=max_depth)
        self.register_footprint(survey_name, moc)
        return moc

    def register_default_surveys(self, *, moc_dir: str | Path = "./data/mocs") -> list[str]:
        """Register all 11 standard survey masks plus cached Euclid DR1-Foundation MOC."""
        base = Path(moc_dir)
        euclid_moc = load_euclid_dr1_moc(base)
        if euclid_moc is not None:
            self.register_footprint("euclid_dr1_foundation", euclid_moc)
        else:
            self.register_footprint("euclid_dr1_foundation", MOC.new_empty(max_depth=13))

        for name, predicate in DEFAULT_ANALYTIC_MASKS.items():
            if name == "legacy_dr10":
                legacy_moc = load_legacy_dr10_moc(base)
                if legacy_moc is not None:
                    self.register_footprint("legacy_dr10", legacy_moc)
                    continue
            if name == "lotss":
                lotss_moc = load_lotss_dr2_moc(base)
                if lotss_moc is not None:
                    self.register_footprint("lotss", lotss_moc)
                    continue
            if name == "vhs_ukidss":
                ukidss_moc = load_ukidss_las_moc(base)
                if ukidss_moc is not None:
                    self.register_mask(
                        "vhs_ukidss",
                        lambda ra, dec, _l, _b, _moc=ukidss_moc: (
                            True
                            if dec <= 0.0
                            else bool(_moc.contains_lonlat(*coerce_sky_angles(ra, dec)))
                        ),
                    )
                    continue
            moc_file = base / f"{name}.moc.fits"
            if moc_file.exists():
                self.register_moc_file(name, moc_file)
            else:
                self.register_mask(name, predicate)
        return self.registered_surveys()

    def registered_surveys(self) -> list[str]:
        """Return sorted names of all registered MOC and analytic sky masks."""
        return sorted(set(self._footprints) | set(self._masks))

    def covers(self, survey_name: str, ra_deg: float, dec_deg: float) -> bool:
        """Return True if ``survey_name`` is registered and covers ``(ra_deg, dec_deg)``."""
        lon, lat = coerce_sky_angles(ra_deg, dec_deg)
        if survey_name in self._footprints:
            contains: Any = self._footprints[survey_name].contains_lonlat(lon, lat)
            return bool(contains)
        if survey_name in self._masks:
            l_deg, b_deg = icrs_to_galactic(float(lon.deg), float(lat.deg))
            return bool(self._masks[survey_name](float(lon.deg), float(lat.deg), l_deg, b_deg))
        return False

    def surveys_covering(self, ra_deg: float, dec_deg: float) -> list[str]:
        """Return sorted survey names whose registered footprint or mask covers ``(ra, dec)``."""
        lon, lat = coerce_sky_angles(ra_deg, dec_deg)
        ra_val = float(lon.deg)
        dec_val = float(lat.deg)
        gal_coords: tuple[float, float] | None = None

        matched: list[str] = []
        for name in self.registered_surveys():
            if name in self._footprints:
                contains: Any = self._footprints[name].contains_lonlat(lon, lat)
                if bool(contains):
                    matched.append(name)
            elif name in self._masks:
                if gal_coords is None:
                    gal_coords = icrs_to_galactic(ra_val, dec_val)
                if self._masks[name](ra_val, dec_val, gal_coords[0], gal_coords[1]):
                    matched.append(name)
        return matched
