"""AST / No-RNG static validator for analysis scripts executed in Plane B.

The guard parses source code without executing it and rejects:

- imports or attribute use of random-number, network, and process modules
  (``random``, ``numpy.random``, ``urllib``, ``requests``, ``socket``, ``subprocess``, ...);
- shell escapes such as ``os.system`` and dynamic code (``eval``, ``exec``, ``__import__``);
- bare ``except:`` clauses and silent broad ``except Exception: pass`` fallbacks.
"""

from __future__ import annotations

import ast
import hashlib

from pydantic import BaseModel, ConfigDict, Field

FORBIDDEN_MODULES: frozenset[str] = frozenset(
    {
        "aiohttp",
        "asyncio.subprocess",
        "builtins",
        "ctypes",
        "ftplib",
        "http.client",
        "http.server",
        "httpx",
        "marshal",
        "multiprocessing",
        "numpy.random",
        "pickle",
        "pty",
        "random",
        "requests",
        "secrets",
        "smtplib",
        "socket",
        "ssl",
        "subprocess",
        "telnetlib",
        "urllib",
        "urllib3",
        "xmlrpc",
    }
)
"""Modules (and all their submodules) that analysis scripts must never touch."""

FORBIDDEN_CALLS: frozenset[str] = frozenset(
    {
        "asyncio.create_subprocess_exec",
        "asyncio.create_subprocess_shell",
        "importlib.__import__",
        "importlib.import_module",
        "os.execl",
        "os.execle",
        "os.execlp",
        "os.execlpe",
        "os.execv",
        "os.execve",
        "os.execvp",
        "os.execvpe",
        "os.fork",
        "os.forkpty",
        "os.popen",
        "os.posix_spawn",
        "os.posix_spawnp",
        "os.spawnl",
        "os.spawnle",
        "os.spawnlp",
        "os.spawnlpe",
        "os.spawnv",
        "os.spawnve",
        "os.spawnvp",
        "os.spawnvpe",
        "os.system",
        "os.urandom",
        "uuid.uuid4",
    }
)
"""Fully qualified callables that analysis scripts must never reference."""

DYNAMIC_BUILTINS: frozenset[str] = frozenset({"__import__", "compile", "eval", "exec"})
"""Builtins that execute or import code dynamically and so escape static checks."""

DYNAMIC_NAMES: frozenset[str] = DYNAMIC_BUILTINS | {"__builtins__"}
"""All identifier and attribute names blocked as dynamic-code escape hatches."""

BROAD_EXCEPTIONS: frozenset[str] = frozenset({"BaseException", "Exception"})

MAX_SOURCE_CHARS = 500_000


class AstViolation(BaseModel):
    """One static-analysis rule violation."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    rule: str = Field(min_length=1)
    detail: str = Field(min_length=1)
    lineno: int = Field(ge=0)
    col_offset: int = Field(ge=0)


class AstGuardInput(BaseModel):
    """Tool input for ``ast_static_guard``."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    source: str = Field(max_length=MAX_SOURCE_CHARS)
    filename: str = Field(default="<analysis_script>", min_length=1, max_length=255)


class AstGuardReport(BaseModel):
    """Result of a static AST guard run."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    passed: bool
    filename: str
    source_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    violations: list[AstViolation] = Field(default_factory=list)


class AstGuardError(ValueError):
    """Raised by ``assert_safe_source`` when a script violates a guard rule."""

    def __init__(self, report: AstGuardReport) -> None:
        self.report = report
        rules = ", ".join(f"{v.rule}@{v.lineno}" for v in report.violations)
        super().__init__(f"AST guard rejected {report.filename}: {rules}")


def is_forbidden_module(module: str) -> bool:
    """Return ``True`` if ``module`` equals or is a submodule of a forbidden module."""
    return any(module == bad or module.startswith(bad + ".") for bad in FORBIDDEN_MODULES)


def _is_silent_body(body: list[ast.stmt]) -> bool:
    """Return ``True`` if a handler body only swallows the error."""
    for stmt in body:
        if isinstance(stmt, ast.Pass | ast.Continue | ast.Break):
            continue
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
            continue
        if isinstance(stmt, ast.Return) and (
            stmt.value is None
            or (isinstance(stmt.value, ast.Constant) and stmt.value.value is None)
        ):
            continue
        return False
    return True


def _handler_names(node: ast.expr | None) -> list[str]:
    if node is None:
        return []
    if isinstance(node, ast.Tuple):
        names: list[str] = []
        for elt in node.elts:
            names.extend(_handler_names(elt))
        return names
    if isinstance(node, ast.Name):
        return [node.id]
    if isinstance(node, ast.Attribute):
        return [node.attr]
    return []


class _GuardVisitor(ast.NodeVisitor):
    """Collect violations while tracking import aliases (``import numpy as np``)."""

    def __init__(self) -> None:
        self.aliases: dict[str, str] = {}
        self.violations: list[AstViolation] = []

    def _add(self, node: ast.AST, rule: str, detail: str) -> None:
        self.violations.append(
            AstViolation(
                rule=rule,
                detail=detail,
                lineno=int(getattr(node, "lineno", 0)),
                col_offset=int(getattr(node, "col_offset", 0)),
            )
        )

    def _check_qualified(self, node: ast.AST, qualified: str) -> bool:
        if is_forbidden_module(qualified):
            self._add(node, "forbidden-module", f"use of forbidden module {qualified!r}")
            return True
        if qualified in FORBIDDEN_CALLS:
            self._add(node, "forbidden-call", f"use of forbidden callable {qualified!r}")
            return True
        return False

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            if self._check_qualified(node, alias.name):
                continue
            if alias.asname is not None:
                self.aliases[alias.asname] = alias.name
            else:
                root = alias.name.split(".", 1)[0]
                self.aliases[root] = root

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level:
            self._add(node, "relative-import", "relative imports are not allowed")
            return
        module = node.module or ""
        if self._check_qualified(node, module):
            return
        for alias in node.names:
            if alias.name == "*":
                self._add(node, "star-import", f"star import from {module!r}")
                continue
            qualified = f"{module}.{alias.name}"
            if self._check_qualified(node, qualified):
                continue
            self.aliases[alias.asname or alias.name] = qualified

    def _resolve(self, node: ast.expr) -> str | None:
        parts: list[str] = []
        current: ast.expr = node
        while isinstance(current, ast.Attribute):
            parts.append(current.attr)
            current = current.value
        if not isinstance(current, ast.Name):
            return None
        base = self.aliases.get(current.id)
        if base is None:
            return None
        parts.append(base)
        return ".".join(reversed(parts))

    def visit_Attribute(self, node: ast.Attribute) -> None:
        qualified = self._resolve(node)
        if qualified is not None and self._check_qualified(node, qualified):
            return
        if node.attr in DYNAMIC_NAMES:
            self._add(node, "dynamic-code", f"dynamic code attribute {node.attr!r}")
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id in DYNAMIC_NAMES:
            self._add(node, "dynamic-code", f"dynamic code builtin {node.id!r}")
        qualified = self.aliases.get(node.id)
        if qualified is not None and qualified in FORBIDDEN_CALLS:
            self._add(node, "forbidden-call", f"use of forbidden callable {qualified!r}")

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        if node.type is None:
            self._add(node, "bare-except", "bare 'except:' fallback hides errors")
        elif any(n in BROAD_EXCEPTIONS for n in _handler_names(node.type)) and _is_silent_body(
            node.body
        ):
            self._add(node, "silent-broad-except", "broad exception is caught and ignored")
        self.generic_visit(node)


def check_source(source: str, filename: str = "<analysis_script>") -> AstGuardReport:
    """Statically check ``source`` and return a report. Never executes the code."""
    digest = hashlib.sha256(source.encode("utf-8", errors="surrogatepass")).hexdigest()
    violations: list[AstViolation]
    try:
        tree = ast.parse(source, filename=filename)
    except (SyntaxError, ValueError) as exc:
        lineno = getattr(exc, "lineno", None) or 0
        offset = getattr(exc, "offset", None) or 0
        violations = [
            AstViolation(
                rule="syntax-error",
                detail=f"source does not parse: {type(exc).__name__}",
                lineno=max(int(lineno), 0),
                col_offset=max(int(offset), 0),
            )
        ]
    else:
        visitor = _GuardVisitor()
        visitor.visit(tree)
        violations = sorted(
            visitor.violations, key=lambda v: (v.lineno, v.col_offset, v.rule, v.detail)
        )
    return AstGuardReport(
        passed=not violations,
        filename=filename,
        source_sha256=digest,
        violations=violations,
    )


def assert_safe_source(source: str, filename: str = "<analysis_script>") -> AstGuardReport:
    """Return the report if ``source`` is safe; raise ``AstGuardError`` otherwise."""
    report = check_source(source, filename=filename)
    if not report.passed:
        raise AstGuardError(report)
    return report


def run_ast_guard_tool(inp: AstGuardInput) -> AstGuardReport:
    """``ToolSpec`` handler for ``ast_static_guard``."""
    return check_source(inp.source, filename=inp.filename)
