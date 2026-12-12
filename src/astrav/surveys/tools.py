"""Plane A bounded read-only network survey tools registered into ``GUARDRAIL_TOOL_REGISTRY``."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from astrav.core.schemas import FetchStatus
from astrav.core.tools import ToolSpec
from astrav.surveys.client import SurveyClient


class LiteratureAliasInput(BaseModel):
    """Strictly bounded sky cone query for literature / catalog alias clearance."""

    model_config = ConfigDict(allow_inf_nan=False, frozen=True)

    candidate_id: str = Field(min_length=1)
    ra_deg: float = Field(ge=0.0, lt=360.0)
    dec_deg: float = Field(ge=-90.0, le=90.0)
    radius_arcsec: float = Field(default=5.0, gt=0.0, le=120.0)


class LiteratureAliasOutput(BaseModel):
    """Structured result of bounded literature alias clearance."""

    model_config = ConfigDict(allow_inf_nan=False, frozen=True)

    candidate_id: str
    status: FetchStatus
    match_count: int = Field(ge=0)
    aliases: list[str] = Field(default_factory=list)
    query_sha256: str = ""


class BoundedCutoutInput(BaseModel):
    """Strictly bounded read-only archival cutout fetch request."""

    model_config = ConfigDict(allow_inf_nan=False, frozen=True)

    candidate_id: str = Field(min_length=1)
    survey: str = Field(default="legacy_dr10", pattern=r"^(legacy_dr10|radio_cutout|neowise)$")
    ra_deg: float = Field(ge=0.0, lt=360.0)
    dec_deg: float = Field(ge=-90.0, le=90.0)
    radius_arcsec: float = Field(default=30.0, gt=0.0, le=120.0)


class BoundedCutoutOutput(BaseModel):
    """Structured result of bounded archival cutout retrieval."""

    model_config = ConfigDict(allow_inf_nan=False, frozen=True)

    candidate_id: str
    survey: str
    status: FetchStatus
    artifact_path: str | None = None
    query_sha256: str = ""


def build_network_survey_tools(client: SurveyClient) -> dict[str, ToolSpec]:
    """Assemble Plane A network-required ``ToolSpec`` entries backed by ``SurveyClient``."""

    async def _literature_alias_clearance(req: LiteratureAliasInput) -> LiteratureAliasOutput:
        radius_deg = req.radius_arcsec / 3600.0
        adql = (
            "SELECT TOP 20 main_id, otype FROM basic "
            f"WHERE CONTAINS(POINT('ICRS', ra, dec), "
            f"CIRCLE('ICRS', {req.ra_deg:.6f}, {req.dec_deg:.6f}, {radius_deg:.6f})) = 1"
        )
        payload = await client.query_tap(
            "simbad_alias",
            "simbad.cds.unistra.fr",
            "https://simbad.cds.unistra.fr/simbad/sim-tap/sync",
            adql,
            candidate_id=req.candidate_id,
            maxrec=50,
        )
        aliases = [str(r.get("main_id", "")) for r in payload.records if r.get("main_id")]
        return LiteratureAliasOutput(
            candidate_id=req.candidate_id,
            status=payload.status,
            match_count=payload.row_count,
            aliases=aliases,
            query_sha256=payload.query_sha256,
        )

    async def _bounded_cutout_fetch(req: BoundedCutoutInput) -> BoundedCutoutOutput:
        if req.survey == "legacy_dr10":
            host = "www.legacysurvey.org"
            url = (
                "https://www.legacysurvey.org/viewer/fits-cutout"
                f"?ra={req.ra_deg:.6f}&dec={req.dec_deg:.6f}&size=64&layer=ls-dr10"
            )
            artifact_name = f"{req.candidate_id}_legacy_dr10.fits"
        elif req.survey == "radio_cutout":
            host = "cirada.ca"
            url = (
                "https://cirada.ca/vlass/cutout"
                f"?ra={req.ra_deg:.6f}&dec={req.dec_deg:.6f}&radius={req.radius_arcsec:.2f}"
            )
            artifact_name = f"{req.candidate_id}_radio.fits"
        else:
            host = "irsa.ipac.caltech.edu"
            url = (
                "https://irsa.ipac.caltech.edu/ibe/data/wise/neowise/cutout"
                f"?ra={req.ra_deg:.6f}&dec={req.dec_deg:.6f}&radius={req.radius_arcsec:.2f}"
            )
            artifact_name = f"{req.candidate_id}_neowise.fits"

        payload = await client.fetch_cutout(
            req.survey,
            host,
            url,
            candidate_id=req.candidate_id,
            artifact_name=artifact_name,
        )
        return BoundedCutoutOutput(
            candidate_id=req.candidate_id,
            survey=req.survey,
            status=payload.status,
            artifact_path=payload.artifacts.get(artifact_name),
            query_sha256=payload.query_sha256,
        )

    specs = [
        ToolSpec(
            name="literature_alias_clearance",
            description="Read-only SIMBAD/catalog alias cone lookup (radius <= 120 arcsec).",
            input_model=LiteratureAliasInput,
            output_model=LiteratureAliasOutput,
            handler=_literature_alias_clearance,
            network_required=True,
            read_only=True,
        ),
        ToolSpec(
            name="bounded_cutout_fetch",
            description="Read-only archival cutout fetch clamped to radius <= 120 arcsec.",
            input_model=BoundedCutoutInput,
            output_model=BoundedCutoutOutput,
            handler=_bounded_cutout_fetch,
            network_required=True,
            read_only=True,
        ),
    ]
    return {spec.name: spec for spec in specs}
