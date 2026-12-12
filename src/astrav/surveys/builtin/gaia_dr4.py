"""Built-in ESA Gaia DR4 SurveyPlugin with DR3 neighbourhood cross-match and OBMT ns guard."""

from __future__ import annotations

import math
from statistics import median
from typing import Any

from astrav.core.plugins import SurveyClientProtocol
from astrav.core.schemas import CandidateRecord, SurveyPayload

DATAMODEL_GAIA = "GAIA"
DATAMODEL_STANDARD = "STANDARD"
DR3_NEIGHBOURHOOD_TABLE = "gaiadr4.dr3_neighbourhood"
GAIA_DR4_TAP_ENDPOINT = "https://gea.esac.esa.int/tap-server/tap/sync"
OBMT_NS_THRESHOLD = 1e12


def _parse_finite_float(val: Any) -> float | None:
    if isinstance(val, bool):
        return None
    if isinstance(val, int | float):
        num = float(val)
        return num if math.isfinite(num) else None
    if isinstance(val, str):
        text = val.strip()
        if not text:
            return None
        try:
            num = float(text)
        except ValueError:
            return None
        return num if math.isfinite(num) else None
    return None


def normalize_gaia_dr4_obmt(
    records: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], bool]:
    """Detect and correct the Gaia DR4 OBMT nanosecond bug when median(observation_time) > 1e12."""
    samples: list[float] = []
    for rec in records:
        val = rec.get("observation_time")
        if isinstance(val, list):
            for item in val:
                parsed = _parse_finite_float(item)
                if parsed is not None:
                    samples.append(parsed)
        else:
            parsed = _parse_finite_float(val)
            if parsed is not None:
                samples.append(parsed)

    if not samples or median(samples) <= OBMT_NS_THRESHOLD:
        return [dict(r) for r in records], False

    corrected: list[dict[str, Any]] = []
    for rec in records:
        updated = dict(rec)
        val = updated.get("observation_time")
        if isinstance(val, list):
            new_list: list[Any] = []
            for item in val:
                parsed = _parse_finite_float(item)
                new_list.append((parsed / 1e9) if parsed is not None else item)
            updated["observation_time"] = new_list
            updated["obmt_unit"] = "s_corrected_from_ns"
        else:
            parsed = _parse_finite_float(val)
            if parsed is not None:
                updated["observation_time"] = parsed / 1e9
                updated["obmt_unit"] = "s_corrected_from_ns"
        corrected.append(updated)
    return corrected, True


class GaiaDr4SurveyPlugin:
    """ESA Gaia DR4 survey plugin with ``dr3_neighbourhood`` and OBMT nanosecond guard."""

    name: str = "gaia_dr4"
    host: str = "gea.esac.esa.int"

    def __init__(
        self,
        *,
        datamodel: str = DATAMODEL_GAIA,
        radius_arcsec: float = 5.0,
        maxrec: int = 2000,
    ) -> None:
        if datamodel not in (DATAMODEL_GAIA, DATAMODEL_STANDARD):
            msg = f"Invalid Gaia datamodel {datamodel!r}; use DATAMODEL_GAIA or DATAMODEL_STANDARD."
            raise ValueError(msg)
        self.datamodel = datamodel
        self.radius_arcsec = radius_arcsec
        self.maxrec = maxrec

    def build_adql(self, candidate: CandidateRecord) -> str:
        """Build Gaia DR4 ADQL query referencing ``gaiadr4.dr3_neighbourhood``."""
        if candidate.gaia_source_id is not None:
            return (
                "SELECT n.dr3_source_id, n.dr4_source_id, n.angular_distance, "
                "g.ra, g.dec, g.phot_g_mean_mag, g.observation_time "
                f"FROM {DR3_NEIGHBOURHOOD_TABLE} AS n "
                "JOIN gaiadr4.gaia_source AS g ON g.source_id = n.dr4_source_id "
                f"WHERE n.dr3_source_id = {candidate.gaia_source_id}"
            )
        radius_deg = self.radius_arcsec / 3600.0
        return (
            "SELECT g.source_id, g.ra, g.dec, g.phot_g_mean_mag, g.observation_time "
            "FROM gaiadr4.gaia_source AS g "
            f"WHERE 1 = CONTAINS(POINT('ICRS', g.ra, g.dec), "
            f"CIRCLE('ICRS', {candidate.ra_deg:.6f}, {candidate.dec_deg:.6f}, {radius_deg:.6f}))"
        )

    async def fetch(
        self,
        candidate: CandidateRecord,
        client: SurveyClientProtocol,
    ) -> SurveyPayload:
        """Query ESA Gaia DR4 via ``SurveyClient`` and apply the OBMT nanosecond guard."""
        payload = await client.query_tap(
            self.name,
            self.host,
            GAIA_DR4_TAP_ENDPOINT,
            self.build_adql(candidate),
            candidate_id=candidate.candidate_id,
            maxrec=self.maxrec,
        )
        corrected_records, obmt_fixed = normalize_gaia_dr4_obmt(payload.records)
        warnings = list(payload.warnings)
        warnings.append(f"datamodel={self.datamodel}")
        if obmt_fixed:
            warnings.append("gaia_dr4_obmt_ns_bug_corrected")
        return payload.model_copy(update={"records": corrected_records, "warnings": warnings})
