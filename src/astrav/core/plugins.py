"""Three public ``entry_points`` plugin Protocols and discovery helpers."""

from __future__ import annotations

from collections.abc import Iterator
from importlib.metadata import EntryPoint, entry_points
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from astrav.core.schemas import (
    CandidateRecord,
    FalsifierOutput,
    SelectionManifest,
    SurveyPayload,
)
from astrav.core.tools import ToolSpec

SURVEY_ENTRY_POINT_GROUP = "astrav.surveys"
FALSIFIER_ENTRY_POINT_GROUP = "astrav.falsifiers"
SOURCE_ENTRY_POINT_GROUP = "astrav.sources"


@runtime_checkable
class SurveyClientProtocol(Protocol):
    """Core-managed archive client surface injected into SurveyPlugin implementations."""

    async def query_tap(
        self,
        survey_name: str,
        host: str,
        endpoint: str,
        adql: str,
        *,
        candidate_id: str,
        maxrec: int,
    ) -> SurveyPayload:
        """Execute a rate-limited ADQL TAP query with ``MAXREC`` truncation protection."""
        ...

    async def fetch_cutout(
        self,
        survey_name: str,
        host: str,
        url: str,
        *,
        candidate_id: str,
        artifact_name: str,
    ) -> SurveyPayload:
        """Download a bounded image cutout through the shared rate-limit and cache layer."""
        ...


@runtime_checkable
class SurveyPlugin(Protocol):
    """Public plugin contract for ``astrav.surveys`` entry points."""

    name: str
    host: str

    async def fetch(
        self,
        candidate: CandidateRecord,
        client: SurveyClientProtocol,
    ) -> SurveyPayload:
        """Fetch archival catalog rows or cutouts for one candidate using ``client``."""
        ...


@runtime_checkable
class FalsifierPlugin(Protocol):
    """Public Plane B plugin contract for ``astrav.falsifiers`` entry points."""

    name: str
    description: str

    def run(self, candidate: CandidateRecord, artifact_dir: Path) -> FalsifierOutput:
        """Run this deterministic offline falsifier against staged candidate artifacts."""
        ...

    def to_tool_spec(self) -> ToolSpec:
        """Export this falsifier as an offline ``ToolSpec`` for ``OFFLINE_GUARDRAIL_TOOLS``."""
        ...


@runtime_checkable
class SourcePlugin(Protocol):
    """Public candidate ingestion contract for ``astrav.sources`` entry points."""

    name: str

    def iter_candidates(self, manifest: SelectionManifest) -> Iterator[CandidateRecord]:
        """Yield ``CandidateRecord`` targets selected by ``manifest``."""
        ...


def discover_entry_points(group: str) -> dict[str, EntryPoint]:
    """Return discovered ``importlib.metadata`` entry points keyed by plugin name."""
    return {ep.name: ep for ep in entry_points(group=group)}


def load_plugins(group: str, *, instantiate: bool = True) -> dict[str, Any]:
    """Load all registered plugins for an ASTRA-V entry-point group."""
    loaded: dict[str, Any] = {}
    for name, ep in discover_entry_points(group).items():
        obj = ep.load()
        loaded[name] = obj() if (instantiate and callable(obj)) else obj
    return loaded
