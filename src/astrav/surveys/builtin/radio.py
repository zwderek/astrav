"""Built-in VLASS/CIRADA radio cutout SurveyPlugin."""

from __future__ import annotations

from astrav.core.plugins import SurveyClientProtocol
from astrav.core.schemas import CandidateRecord, SurveyPayload


class RadioCutoutSurveyPlugin:
    """Thin radio cutout survey plugin (VLASS / CIRADA)."""

    name: str = "radio_cutout"
    host: str = "cirada.ca"

    def __init__(self, *, radius_arcsec: float = 30.0) -> None:
        self.radius_arcsec = radius_arcsec

    async def fetch(
        self,
        candidate: CandidateRecord,
        client: SurveyClientProtocol,
    ) -> SurveyPayload:
        """Fetch a VLASS/CIRADA radio cutout via ``SurveyClient``."""
        url = (
            "https://cirada.ca/vlass/cutout"
            f"?ra={candidate.ra_deg:.6f}&dec={candidate.dec_deg:.6f}"
            f"&radius={self.radius_arcsec:.2f}"
        )
        return await client.fetch_cutout(
            self.name,
            self.host,
            url,
            candidate_id=candidate.candidate_id,
            artifact_name=f"{candidate.candidate_id}_radio.fits",
        )
