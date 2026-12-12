"""Built-in IRSA NEOWISE-R multi-epoch infrared photometry SurveyPlugin."""

from __future__ import annotations

from astrav.core.plugins import SurveyClientProtocol
from astrav.core.schemas import CandidateRecord, SurveyPayload

NEOWISE_TAP_ENDPOINT = "https://irsa.ipac.caltech.edu/TAP/sync"


class NeowiseSurveyPlugin:
    """Thin IRSA NEOWISE-R TAP plugin (<35 LOC core logic)."""

    name: str = "neowise"
    host: str = "irsa.ipac.caltech.edu"

    def __init__(self, *, radius_arcsec: float = 3.0, maxrec: int = 2000) -> None:
        self.radius_arcsec = radius_arcsec
        self.maxrec = maxrec

    async def fetch(
        self,
        candidate: CandidateRecord,
        client: SurveyClientProtocol,
    ) -> SurveyPayload:
        """Query IRSA NEOWISE-R multi-epoch photometry around the candidate sky position."""
        radius_deg = self.radius_arcsec / 3600.0
        adql = (
            "SELECT mjd, w1mpro, w1sigmpro, w2mpro, w2sigmpro, cc_flags, qual_frame "
            "FROM neowiser_p1bs_psd "
            "WHERE CONTAINS(POINT('ICRS', ra, dec), "
            f"CIRCLE('ICRS', {candidate.ra_deg:.6f}, {candidate.dec_deg:.6f}, "
            f"{radius_deg:.6f})) = 1"
        )
        return await client.query_tap(
            self.name,
            self.host,
            NEOWISE_TAP_ENDPOINT,
            adql,
            candidate_id=candidate.candidate_id,
            maxrec=self.maxrec,
        )
