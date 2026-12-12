"""OFFLINE_GUARDRAIL_TOOLS registry, entry-point names, and Plane B air-gap tests."""

from __future__ import annotations

import ast
import importlib
import json
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
from pydantic import BaseModel

from astrav.core.plugins import FALSIFIER_ENTRY_POINT_GROUP, FalsifierPlugin, discover_entry_points
from astrav.core.tools import ToolRegistry, ToolSpec
from astrav.guardrails import PLANE_B_FORBIDDEN_ROOTS
from astrav.guardrails.registry import (
    DEFAULT_BATCH_FALSIFIERS,
    FALSIFIER_LOAD_ERRORS,
    FALSIFIER_PLUGINS,
    OFFLINE_GUARDRAIL_TOOLS,
    TOOL_LOAD_ERRORS,
    build_offline_guardrail_tools,
)

pytestmark = pytest.mark.unit

GUARDRAILS_SRC = Path(importlib.import_module("astrav.guardrails").__file__ or "").parent
EXPECTED_TOOLS = {
    "ast_static_guard",
    "cutout_aperture_metrics",
    "hotdog_blend_prior",
    "provenance_number_lock",
    "sed_grid_bic",
    "trial_ledger_bonferroni",
}
HIGHER_LAYERS = (
    "astrav.agents",
    "astrav.cli",
    "astrav.evals",
    "astrav.mcp",
    "astrav.pipeline",
    "astrav.sandbox",
    "astrav.sources",
    "astrav.stores",
    "astrav.surveys",
    "astrav.ui",
)


def test_offline_tools_are_complete_and_offline() -> None:
    assert isinstance(OFFLINE_GUARDRAIL_TOOLS, dict)
    assert set(OFFLINE_GUARDRAIL_TOOLS) >= EXPECTED_TOOLS
    for name, spec in OFFLINE_GUARDRAIL_TOOLS.items():
        assert isinstance(spec, ToolSpec)
        assert spec.name == name
        assert spec.network_required is False
        assert spec.read_only is True
        assert issubclass(spec.input_model, BaseModel)
        assert issubclass(spec.output_model, BaseModel)
        json.dumps(spec.input_model.model_json_schema(), allow_nan=False)
        json.dumps(spec.output_model.model_json_schema(), allow_nan=False)
    assert TOOL_LOAD_ERRORS == {}
    assert FALSIFIER_LOAD_ERRORS == {}


def test_tools_load_into_core_tool_registry() -> None:
    registry = ToolRegistry(list(OFFLINE_GUARDRAIL_TOOLS.values()))
    assert registry.offline_only().keys() == OFFLINE_GUARDRAIL_TOOLS.keys()
    out = registry.validate_and_call(
        "trial_ledger_bonferroni", {"p_value": 0.001, "n_effective_trials": 20}
    )
    assert out.model_dump()["p_bonferroni"] == pytest.approx(0.02)
    guard = registry.validate_and_call("ast_static_guard", {"source": "import socket"})
    assert guard.model_dump()["passed"] is False


def test_builtin_falsifiers_implement_protocol() -> None:
    assert set(DEFAULT_BATCH_FALSIFIERS) <= set(FALSIFIER_PLUGINS)
    for name, plugin in FALSIFIER_PLUGINS.items():
        assert isinstance(plugin, FalsifierPlugin)
        assert plugin.name == name
        assert plugin.to_tool_spec().name == name


def test_pyproject_falsifier_entry_points_resolve(repo_root: Path) -> None:
    pyproject = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    group = pyproject["project"]["entry-points"][FALSIFIER_ENTRY_POINT_GROUP]
    assert group == {
        "sed_grid_bic": "astrav.guardrails.sed:GridBicSedFalsifier",
        "hotdog_blend_prior": "astrav.guardrails.blends:HotDogBlendFalsifier",
        "provenance_lock": "astrav.guardrails.provenance:ProvenanceNumberLockFalsifier",
    }
    for target in group.values():
        module_name, _, attr = target.partition(":")
        plugin = getattr(importlib.import_module(module_name), attr)()
        assert isinstance(plugin, FalsifierPlugin)
        assert plugin.to_tool_spec().network_required is False
    assert pyproject["project"]["scripts"]["astrav-sandbox"] == "astrav.guardrails.cli:main"


def test_installed_entry_points_load() -> None:
    eps = discover_entry_points(FALSIFIER_ENTRY_POINT_GROUP)
    for name in ("sed_grid_bic", "hotdog_blend_prior", "provenance_lock"):
        assert name in eps, f"entry point {name!r} is not installed"
        assert isinstance(eps[name].load()(), FalsifierPlugin)


def test_registry_can_skip_entry_points() -> None:
    tools, errors = build_offline_guardrail_tools(include_entry_points=False)
    assert set(tools) == EXPECTED_TOOLS
    assert errors == {}


def _imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            names.add(node.module)
    return names


@pytest.mark.parametrize("path", sorted(GUARDRAILS_SRC.glob("*.py")), ids=lambda p: p.name)
def test_static_plane_b_air_gap(path: Path) -> None:
    for module in _imported_modules(path):
        root = module.split(".", 1)[0]
        assert root not in PLANE_B_FORBIDDEN_ROOTS, f"{path.name} imports {module}"
        assert "pyplot" not in module, f"{path.name} imports {module}"
        assert not module.startswith(HIGHER_LAYERS), f"{path.name} imports {module}"


def test_cli_uses_stdlib_argparse_only() -> None:
    modules = _imported_modules(GUARDRAILS_SRC / "cli.py")
    assert "argparse" in modules
    assert not modules & {"click", "typer", "rich", "fire", "docopt"}


def test_runtime_import_graph_is_air_gapped() -> None:
    code = (
        "import sys, json\n"
        "import astrav.guardrails.cli, astrav.guardrails.registry\n"
        "roots = {m.split('.', 1)[0] for m in sys.modules}\n"
        "print(json.dumps({'roots': sorted(roots),"
        " 'pyplot': 'matplotlib.pyplot' in sys.modules,"
        " 'astrav': sorted(m for m in sys.modules if m.startswith('astrav.'))}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=120
    )
    report = json.loads(proc.stdout.strip().splitlines()[-1])
    leaked = sorted(set(report["roots"]) & PLANE_B_FORBIDDEN_ROOTS)
    assert leaked == [], f"Plane B import graph leaked: {leaked}"
    assert report["pyplot"] is False
    assert all(m.startswith(("astrav.core", "astrav.guardrails")) for m in report["astrav"])


def test_plane_b_layout_contract_single_source() -> None:
    from astrav import guardrails
    from astrav.guardrails import astrometry, blends, canonical, cli, cutouts, provenance, sed

    assert guardrails.BATCH_MANIFEST_FILE == "batch.json"
    assert guardrails.ASTROMETRY_FILE == astrometry.ASTROMETRY_FILE == "astrometry.json"
    assert guardrails.PHOTOMETRY_FILE == sed.PHOTOMETRY_FILE == "photometry.json"
    assert guardrails.BLEND_FILE == blends.BLEND_FILE == "blend.json"
    assert guardrails.CUTOUT_SUFFIX == cutouts.CUTOUT_SUFFIX == ".fits.fz"
    assert guardrails.DEFAULT_CUTOUT_BANDS == ("wise_w1", "wise_w3", "wise_w4")
    assert guardrails.cutout_filename("wise_w4") == "wise_w4.fits.fz"
    assert guardrails.EVIDENCE_PACKET_FILE == provenance.EVIDENCE_PACKET_FILE
    assert guardrails.DOSSIER_FILE == provenance.DOSSIER_FILE
    assert guardrails.METRICS_FILE == cli.METRICS_FILE == "metrics.json"
    assert guardrails.RESULT_FILE == cli.RESULT_FILE == "result.json"
    assert guardrails.PACKETS_DIR == cli.PACKETS_DIR == "evidence_packets"
    assert guardrails.CONTACT_SHEETS_DIR == cli.CONTACT_SHEETS_DIR == "contact_sheets"
    assert guardrails.SHA256SUMS_NAME == canonical.SHA256SUMS_NAME == "SHA256SUMS"
