"""Layer 5 Plane B guardrails: air-gapped deterministic physics and verification.

This package must never import network, database, cloud, UI, MCP, or LLM packages.
Submodules are imported explicitly (``astrav.guardrails.sed``, ``.blends``, ``.cutouts``,
``.provenance``, ``.registry``, ``.cli``) so that ``import astrav.guardrails`` stays cheap.
"""

from __future__ import annotations

PLANE_B_FORBIDDEN_ROOTS: frozenset[str] = frozenset(
    {
        "anthropic",
        "astroquery",
        "boto3",
        "duckdb",
        "fastmcp",
        "fsspec",
        "google",
        "httpx",
        "marimo",
        "mcp",
        "openai",
        "polars",
        "psycopg",
        "pyarrow",
        "pydantic_ai",
        "pydantic_evals",
        "requests",
        "rich",
        "s3fs",
        "typer",
        "urllib3",
    }
)
"""Root package names that Plane B (``astrav.guardrails``) must never import."""

# Single-source Plane B batch input and output layout contract.
BATCH_MANIFEST_FILE = "batch.json"
ASTROMETRY_FILE = "astrometry.json"
PHOTOMETRY_FILE = "photometry.json"
BLEND_FILE = "blend.json"
VARIABILITY_FILE = "variability.json"
CUTOUT_SUFFIX = ".fits.fz"
DEFAULT_CUTOUT_BANDS: tuple[str, ...] = ("wise_w1", "wise_w3", "wise_w4")
EVIDENCE_PACKET_FILE = "evidence_packet.json"
DOSSIER_FILE = "dossier.json"
METRICS_FILE = "metrics.json"
RESULT_FILE = "result.json"
PACKETS_DIR = "evidence_packets"
CONTACT_SHEETS_DIR = "contact_sheets"
SHA256SUMS_NAME = "SHA256SUMS"


def cutout_filename(band: str) -> str:
    """Return the canonical compressed FITS filename for ``band``."""
    return f"{band}{CUTOUT_SUFFIX}"


__all__ = [
    "ASTROMETRY_FILE",
    "BATCH_MANIFEST_FILE",
    "BLEND_FILE",
    "CONTACT_SHEETS_DIR",
    "CUTOUT_SUFFIX",
    "DEFAULT_CUTOUT_BANDS",
    "DOSSIER_FILE",
    "EVIDENCE_PACKET_FILE",
    "METRICS_FILE",
    "PACKETS_DIR",
    "PHOTOMETRY_FILE",
    "PLANE_B_FORBIDDEN_ROOTS",
    "RESULT_FILE",
    "SHA256SUMS_NAME",
    "VARIABILITY_FILE",
    "cutout_filename",
]
