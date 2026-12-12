"""Sky footprint routing using ``mocpy`` and ``cdshealpix`` with strict astropy angle types."""

from __future__ import annotations

from typing import Any

import astropy.units as u
import cdshealpix
from astropy.coordinates import Latitude, Longitude
from mocpy import MOC


def coerce_sky_angles(ra_deg: float, dec_deg: float) -> tuple[Longitude, Latitude]:
    """Strictly coerce scalar degrees to ``astropy.coordinates.Longitude`` / ``Latitude``."""
    return Longitude(ra_deg, unit=u.deg), Latitude(dec_deg, unit=u.deg)


def healpix_nested_index(ra_deg: float, dec_deg: float, *, depth: int = 8) -> int:
    """Compute the nested HEALPix cell index using strict ``Longitude``/``Latitude`` types."""
    lon, lat = coerce_sky_angles(ra_deg, dec_deg)
    ipix: Any = cdshealpix.lonlat_to_healpix(lon, lat, depth)
    return int(ipix.flat[0]) if hasattr(ipix, "flat") else int(ipix)


class MocSurveyRouter:
    """Concrete MOC footprint router selecting surveys covering a sky coordinate."""

    def __init__(self, footprints: dict[str, MOC] | None = None) -> None:
        self._footprints: dict[str, MOC] = dict(footprints or {})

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

    def register_footprint(self, survey_name: str, footprint: MOC) -> None:
        """Register an explicit MOC footprint for ``survey_name``."""
        self._footprints[survey_name] = footprint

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

    def surveys_covering(self, ra_deg: float, dec_deg: float) -> list[str]:
        """Return sorted survey names whose registered MOC contains ``(ra_deg, dec_deg)``."""
        lon, lat = coerce_sky_angles(ra_deg, dec_deg)
        matched: list[str] = []
        for name in sorted(self._footprints):
            contains: Any = self._footprints[name].contains_lonlat(lon, lat)
            if bool(contains):
                matched.append(name)
        return matched
