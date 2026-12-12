"""AST / No-RNG static guard tests."""

from __future__ import annotations

import keyword

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from astrav.guardrails.ast_guard import (
    DYNAMIC_NAMES,
    FORBIDDEN_MODULES,
    AstGuardError,
    AstGuardInput,
    assert_safe_source,
    check_source,
    is_forbidden_module,
    run_ast_guard_tool,
)

pytestmark = pytest.mark.unit

SAFE_SCRIPT = """
import math
import numpy as np
from astropy import units as u
from numpy.linalg import lstsq

def snr(flux, noise):
    try:
        return flux / noise
    except ZeroDivisionError as exc:
        raise ValueError("noise must be non-zero") from exc

values = np.linspace(0.0, 1.0, 5)
print(math.sqrt(2.0), lstsq, u.mJy, values.mean())
"""


def rules(source: str) -> set[str]:
    return {v.rule for v in check_source(source).violations}


def in_function(handler: str) -> str:
    """Wrap an ``except`` clause in a function with a ``try`` block."""
    body = handler.replace("\n", "\n    ")
    return f"def f():\n    try:\n        return 1 / 0\n    {body}\n"


def test_safe_script_passes() -> None:
    report = check_source(SAFE_SCRIPT)
    assert report.passed
    assert report.violations == []
    assert len(report.source_sha256) == 64


@pytest.mark.parametrize(
    "source",
    [
        "import random",
        "import random as rnd",
        "from random import gauss",
        "import numpy.random",
        "from numpy import random",
        "from numpy.random import default_rng",
        "import numpy as np\nrng = np.random.default_rng(0)",
        "import numpy\nnumpy.random.seed(1)",
        "import urllib.request",
        "from urllib.parse import quote",
        "import requests",
        "import socket",
        "from socket import create_connection",
        "import subprocess",
        "from subprocess import run",
        "import httpx",
        "import http.client",
    ],
)
def test_forbidden_modules_are_rejected(source: str) -> None:
    report = check_source(source)
    assert not report.passed
    assert "forbidden-module" in {v.rule for v in report.violations}


@pytest.mark.parametrize(
    ("source", "rule"),
    [
        ("import os\nos.system('ls')", "forbidden-call"),
        ("from os import system\nsystem('ls')", "forbidden-call"),
        ("import os\nos.popen('ls')", "forbidden-call"),
        ("import importlib\nimportlib.import_module('socket')", "forbidden-call"),
        ("eval('1 + 1')", "dynamic-code"),
        ("exec('x = 1')", "dynamic-code"),
        ("__import__('socket')", "dynamic-code"),
        ("from math import *", "star-import"),
        ("from . import sibling", "relative-import"),
    ],
)
def test_escape_hatches_are_rejected(source: str, rule: str) -> None:
    assert rule in rules(source)


def test_bare_except_fallback_is_rejected() -> None:
    source = "try:\n    x = 1 / 0\nexcept:\n    x = 0.0\n"
    report = check_source(source)
    assert not report.passed
    assert [v.rule for v in report.violations] == ["bare-except"]
    assert report.violations[0].lineno == 3


@pytest.mark.parametrize(
    "handler",
    [
        "except Exception:\n    pass",
        "except BaseException:\n    ...",
        "except (ValueError, Exception):\n    return None",
        "except Exception as exc:\n    'ignored'",
    ],
)
def test_silent_broad_except_is_rejected(handler: str) -> None:
    assert "silent-broad-except" in rules(in_function(handler))


@pytest.mark.parametrize(
    "handler",
    [
        "except ValueError:\n    pass",
        "except Exception as exc:\n    raise RuntimeError('boom') from exc",
        "except ZeroDivisionError:\n    return 0.0",
    ],
)
def test_narrow_or_reraising_handlers_are_allowed(handler: str) -> None:
    assert check_source(in_function(handler)).passed


def test_syntax_error_is_reported_not_raised() -> None:
    report = check_source("def broken(:\n    pass\n")
    assert not report.passed
    assert report.violations[0].rule == "syntax-error"


def test_violations_are_sorted_and_deterministic() -> None:
    source = "import socket\nimport random\ntry:\n    pass\nexcept:\n    pass\n"
    first = check_source(source)
    second = check_source(source)
    assert first == second
    assert [v.lineno for v in first.violations] == [1, 2, 5]


def test_assert_safe_source_raises_with_report() -> None:
    with pytest.raises(AstGuardError) as info:
        assert_safe_source("import numpy as np\nnp.random.normal()")
    assert info.value.report.violations[0].rule == "forbidden-module"
    assert assert_safe_source(SAFE_SCRIPT).passed


def test_tool_handler_matches_check_source() -> None:
    inp = AstGuardInput(source="import random", filename="script.py")
    assert run_ast_guard_tool(inp) == check_source("import random", filename="script.py")


def test_submodule_matching_is_prefix_exact() -> None:
    assert is_forbidden_module("numpy.random")
    assert is_forbidden_module("numpy.random.mtrand")
    assert is_forbidden_module("urllib.request")
    assert not is_forbidden_module("numpy")
    assert not is_forbidden_module("randomness")
    assert not is_forbidden_module("socketserver_helpers")


identifiers = st.from_regex(r"[a-z][a-z0-9_]{0,10}", fullmatch=True).filter(
    lambda s: not keyword.iskeyword(s) and s not in {"np", "numpy", *DYNAMIC_NAMES}
)


@settings(max_examples=60, deadline=None)
@given(module=st.sampled_from(sorted(FORBIDDEN_MODULES)), alias=identifiers)
def test_any_forbidden_module_with_any_alias_is_rejected(module: str, alias: str) -> None:
    assert not check_source(f"import {module} as {alias}").passed
    parent, _, leaf = module.rpartition(".")
    if parent:
        assert not check_source(f"from {parent} import {leaf} as {alias}").passed


@settings(max_examples=60, deadline=None)
@given(
    module=st.sampled_from(["math", "statistics", "numpy.linalg", "astropy.units", "fractions"]),
    alias=identifiers,
)
def test_safe_modules_with_any_alias_pass(module: str, alias: str) -> None:
    assert check_source(f"import {module} as {alias}\nprint({alias})").passed


@settings(max_examples=100, deadline=None)
@given(source=st.text(max_size=300))
def test_arbitrary_text_never_raises(source: str) -> None:
    report = check_source(source)
    assert report.passed == (not report.violations)


@pytest.mark.parametrize(
    ("source", "expected_rule"),
    [
        ("import secrets\nx = secrets.randbelow(10)", "forbidden-module"),
        ("import os\ndata = os.urandom(8)", "forbidden-call"),
        ("from os import urandom\ndata = urandom(8)", "forbidden-call"),
        ("import uuid\nuid = uuid.uuid4()", "forbidden-call"),
        ("from uuid import uuid4\nuid = uuid4()", "forbidden-call"),
        ("f = eval\nf('1 + 1')", "dynamic-code"),
        ("g = exec\ng('x = 1')", "dynamic-code"),
        ("c = compile\nc('1', '<x>', 'eval')", "dynamic-code"),
        ("imp = __import__\nimp('os')", "dynamic-code"),
        ("b = __builtins__\nprint(b)", "dynamic-code"),
        ("def f(obj):\n    return obj.__builtins__", "dynamic-code"),
        ("import builtins\nbuiltins.exec('x = 1')", "forbidden-module"),
        ("import importlib\nimportlib.__import__('os')", "forbidden-call"),
        ("import ctypes", "forbidden-module"),
        ("import marshal", "forbidden-module"),
        ("import multiprocessing", "forbidden-module"),
        ("import pickle", "forbidden-module"),
        ("import asyncio\nasyncio.create_subprocess_exec('ls')", "forbidden-call"),
        ("import asyncio\nasyncio.create_subprocess_shell('ls')", "forbidden-call"),
        ("import os\nos.posix_spawn('/bin/sh', ['sh'], {})", "forbidden-call"),
        ("import os\nos.posix_spawnp('sh', ['sh'], {})", "forbidden-call"),
        ("import os\nos.execvpe('sh', ['sh'], {})", "forbidden-call"),
        ("import os\nos.execlpe('sh', 'sh', {})", "forbidden-call"),
        ("import os\nos.forkpty()", "forbidden-call"),
        ("import os\nos.spawnle(os.P_WAIT, '/bin/sh', 'sh', {})", "forbidden-call"),
        ("import os\nos.spawnlp(os.P_WAIT, 'sh', 'sh')", "forbidden-call"),
        ("import os\nos.spawnlpe(os.P_WAIT, 'sh', 'sh', {})", "forbidden-call"),
        ("import os\nos.spawnve(os.P_WAIT, '/bin/sh', ['sh'], {})", "forbidden-call"),
        ("import os\nos.spawnvp(os.P_WAIT, 'sh', ['sh'])", "forbidden-call"),
        ("import os\nos.spawnvpe(os.P_WAIT, 'sh', ['sh'], {})", "forbidden-call"),
    ],
)
def test_rng_dynamic_and_process_bypasses_are_rejected(source: str, expected_rule: str) -> None:
    report = check_source(source)
    assert not report.passed
    assert expected_rule in {v.rule for v in report.violations}
