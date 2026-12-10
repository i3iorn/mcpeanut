"""Package boundary enforcement for the peanut-* libraries.

The monorepo's whole point is that these packages compose along
one declared dependency DAG. That only stays true if something
checks it: a stray ``import`` in a leaf package turns ``peanut-
core`` into a cycle for every consumer, and an undeclared
cross-package import works fine under pytest's permissive
``pythonpath`` while breaking real installs.

Rules under test, all derived from each package's own
``pyproject.toml`` declarations rather than a second hand-kept
list:

- a package may import only itself and the ``peanut-*``
  distributions it declares in ``[project].dependencies``;
- the leaf packages (core/logging/presentation) declare no
  peanut dependencies and must import none;
- no package may import the ``mcpeanut`` application — the
  dependency arrow points app -> libraries, never back;
- inside a package, submodules refer to their own package
  relatively, not by absolute ``peanut_<self>`` imports (which
  route through the package root and invite import cycles —
  the llama.cpp adapter importing ``peanut_providers`` root for
  its error types was the live example).
"""

from __future__ import annotations

import ast
import re
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PACKAGES_ROOT = REPO_ROOT / "packages"

LEAF_PACKAGES = {"peanut_core", "peanut_logging", "peanut_presentation"}


def _module_name(dist_name: str) -> str:
    return dist_name.replace("-", "_")


def _declared_peanut_deps(pyproject: Path) -> set[str]:
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    declared: set[str] = set()
    for dependency in data["project"].get("dependencies", []):
        match = re.match(r"([A-Za-z0-9_.\-]+)", dependency)
        if match and match.group(1).startswith("peanut-"):
            declared.add(_module_name(match.group(1)))
    return declared


def _package_dirs() -> list[tuple[str, Path]]:
    """(module name, package dir) for each peanut-* package."""

    found = []
    for pyproject in sorted(PACKAGES_ROOT.glob("*/pyproject.toml")):
        data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
        found.append((_module_name(data["project"]["name"]), pyproject.parent))
    return found


def _absolute_import_roots(py_path: Path) -> set[str]:
    """Top-level roots of absolute imports in one file (relative
    imports resolve inside the same package by construction)."""

    tree = ast.parse(py_path.read_text(encoding="utf-8"))
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            roots.add(node.module.split(".")[0])
    return roots


def _package_imports(package_dir: Path) -> dict[str, set[str]]:
    """Imported top-level roots per source file in one package."""

    per_file: dict[str, set[str]] = {}
    for py_path in sorted(package_dir.rglob("*.py")):
        if "src" not in py_path.parts:
            continue
        per_file[py_path.relative_to(package_dir).as_posix()] = (
            _absolute_import_roots(py_path)
        )
    return per_file


def test_package_imports_match_declared_dependencies():
    violations: list[str] = []

    for module, package_dir in _package_dirs():
        allowed = _declared_peanut_deps(package_dir / "pyproject.toml") | {module}

        for rel_path, roots in _package_imports(package_dir).items():
            peanut_roots = {r for r in roots if r.startswith("peanut_")}
            for root in sorted(peanut_roots - allowed):
                violations.append(
                    f"{module}/{rel_path} imports {root} "
                    "but does not declare it in pyproject.toml"
                )

    assert violations == []


def test_leaf_packages_import_no_peanut_packages():
    for module, package_dir in _package_dirs():
        if module not in LEAF_PACKAGES:
            continue

        for rel_path, roots in _package_imports(package_dir).items():
            external = {r for r in roots if r.startswith("peanut_") and r != module}
            assert external == set(), (
                f"leaf package {module}/{rel_path} imports {sorted(external)}"
            )


def test_packages_never_import_the_application():
    violations: list[str] = []

    for module, package_dir in _package_dirs():
        for rel_path, roots in _package_imports(package_dir).items():
            if "mcpeanut" in roots:
                violations.append(f"{module}/{rel_path} imports mcpeanut")

    assert violations == []


def test_submodules_refer_to_own_package_relatively():
    violations: list[str] = []

    for module, package_dir in _package_dirs():
        for rel_path, roots in _package_imports(package_dir).items():
            if rel_path.endswith("__init__.py"):
                continue
            if module in roots:
                violations.append(
                    f"{module}/{rel_path} imports its own package "
                    f"({module}) by absolute name; use a relative import"
                )

    assert violations == []
