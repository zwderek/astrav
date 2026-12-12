"""Built-in DESI Legacy Imaging Surveys DR10 cutout SurveyPlugin."""

from __future__ import annotations

from astrav.core.plugins import SurveyClientProtocol
from astrav.core.schemas import CandidateRecord, SurveyPayload


class LegacyDr10SurveyPlugin:
    """Thin Legacy Survey DR10 FITS cutout plugin."""

    name: str = "legacy_dr10"
    host: str = "www.legacysurvey.org"

    def __init__(self, *, size_px: int = 64, layer: str = "ls-dr10") -> None:
        self.size_px = size_px
        self.layer = layer

    async def fetch(
        self,
        candidate: CandidateRecord,
        client: SurveyClientProtocol,
    ) -> SurveyPayload:
        """Fetch a DESI Legacy Survey DR10 FITS cutout via ``SurveyClient``."""
        url = (
            "https://www.legacysurvey.org/viewer/fits-cutout"
            f"?ra={candidate.ra_deg:.6f}&dec={candidate.dec_deg:.6f}"
            f"&size={self.size_px}&layer={self.layer}"
        )
        return await client.fetch_cutout(
            self.name,
            self.host,
            url,
            candidate_id=candidate.candidate_id,
            artifact_name=f"{candidate.candidate_id}_legacy_dr10.fits",
        )
