"""ASTRA-V: Archival Scientific Triage, Reproducible Analysis & Verification."""

import os

# Must run before any submodule imports polars to bound Rayon thread pools on 16 GB hosts.
os.environ.setdefault("POLARS_MAX_THREADS", "4")

__version__ = "0.1.0"

__all__ = ["__version__"]
