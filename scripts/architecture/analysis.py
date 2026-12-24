#!/usr/bin/env python3
"""AST dependency graph and architecture rules for INGOT."""
from __future__ import annotations

import argparse
import ast
from collections import defaultdict, deque
from dataclasses import dataclass
import json
from pathlib import Path
import re
import sys
from typing import Iterable

LIMIT_BYTES = 20 * 1024
BASELINE_PATH = Path("scripts/architecture/baseline.json")
NON_KERNEL_PREFIXES = (
    "ingot.adapters", "ingot.reports", "ingot.validation",
    "ingot.ore_definitions", "ingot.provenance",
)
EXECUTABLE_ENTRYPOINT_MODULES = {"ingot._calendar_worker"}
NON_KERNEL_MODULES = {
    "ingot.cli", "ingot.cli_calibration", "ingot.__main__", "ingot.engine",
} | EXECUTABLE_ENTRYPOINT_MODULES
BOUNDARIES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("adapter", ("ingot.adapters",)),
    ("XML reader/definition", ("ingot.ore_definitions",)),
    ("CLI", ("ingot.cli", "ingot.cli_calibration", "ingot.__main__", "ingot._calendar_worker")),
    ("report writer", ("ingot.reports",)),
    ("validation/oracle", ("ingot.validation",)),
    ("test/oracle fixture", ("tests", "test", "oracle_records")),
    ("XML parser", ("xml.etree", "lxml.etree", "defusedxml")),
)
EXAMPLE_PATTERNS = (
    re.compile(r"(?i)(?:^|[/\\])(?:ORE[/\\])?Examples(?:[/\\]|$)"),
    re.compile(r"(?i)(?:^|[/\\])tests[/\\](?:fixtures|oracle_records)(?:[/\\]|$)"),
    re.compile(r"^(?:ORE )?Example[ _-]?\d+(?:[/\\][A-Za-z0-9_.-]+)*$", re.IGNORECASE),
    re.compile(r"^(?:Swap|Trade|CapFloor|FXForward|Option|Swaption)_[A-Za-z0-9]+$"),
    re.compile(r"^[A-Z]{3}\d{1,2}[DMY]$"),
    re.compile(r"^Yield/[A-Z]{3}/[A-Z]{3}\d{1,2}[DMY]$"),
    re.compile(r"^(?:ZERO|MM|IR_SWAP)/[A-Z0-9_-]+(?:/[A-Z0-9_.-]+){2,}$"),
    re.compile(r"^exposure_trade_(?:Swap|Trade|CapFloor|FXForward|Option|Swaption)_[A-Za-z0-9]+\.csv$"),
)
CURRENCY_NAME = re.compile(
    r"(?:^|_)(?:base_|settlement_|payment_|quote_|trade_)?(?:currency|ccy)(?:_|$)",
    re.IGNORECASE,
)
CURRENCY_CODE = re.compile(r"^[A-Z]{3}$")


@dataclass(frozen=True)
class Module:
    name: str
    path: Path
    tree: ast.Module
    is_package: bool


@dataclass(frozen=True)
class ImportEdge:
    source: str
    target: str
    line: int
    type_checking: bool = False


@dataclass(frozen=True)
class Finding:
    rule: str
    module: str
    subject: str
    line: int | None = None
    detail: str = ""

    @property
    def key(self) -> tuple[str, str, str]:
        return self.rule, self.module, self.subject

    def as_dict(self) -> dict[str, object]:
        return {"rule": self.rule, "module": self.module, "subject": self.subject,
                "line": self.line, "detail": self.detail}


def _module_name(root: Path, path: Path) -> tuple[str, bool]:
    parts = list(path.relative_to(root / "src").with_suffix("").parts)
    is_package = parts[-1] == "__init__"
    if is_package:
        parts.pop()
    return ".".join(parts), is_package


def load_modules(root: Path) -> dict[str, Module]:
    modules: dict[str, Module] = {}
    for path in sorted((root / "src").rglob("*.py")):
        name, is_package = _module_name(root, path)
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except SyntaxError as exc:
            raise ValueError(f"cannot parse {path}: {exc}") from exc
        modules[name] = Module(name, path, tree, is_package)
    return modules


def _is_type_checking(node: ast.expr) -> bool:
    if isinstance(node, ast.Name):
        return node.id == "TYPE_CHECKING"
    return isinstance(node, ast.Attribute) and node.attr == "TYPE_CHECKING"


class _Imports(ast.NodeVisitor):
    def __init__(self, module: Module, known: set[str]) -> None:
        self.module = module
        self.known = known
        self.type_depth = 0
        self.internal: list[ImportEdge] = []
        self.external: list[ImportEdge] = []

    def _add(self, target: str, line: int) -> None:
        edge = ImportEdge(self.module.name, target, line, self.type_depth > 0)
        (self.internal if target in self.known else self.external).append(edge)

    def visit_If(self, node: ast.If) -> None:
        if _is_type_checking(node.test):
            self.type_depth += 1
            for statement in node.body:
                self.visit(statement)
            self.type_depth -= 1
            for statement in node.orelse:
                self.visit(statement)
        else:
            self.generic_visit(node)

    def visit_Import(self, node: ast.Import) -> None:
        for item in node.names:
            self._add(item.name, node.lineno)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level:
            package = self.module.name if self.module.is_package else self.module.name.rpartition(".")[0]
            components = package.split(".") if package else []
            base = ".".join(components[:max(0, len(components) - node.level + 1)])
            target = ".".join(part for part in (base, node.module or "") if part)
        else:
            target = node.module or ""
        # `from . import name` in a package initializer reads its active
        # namespace. Record real child modules below, but not a self edge.
        package_self = node.level == 1 and node.module is None and self.module.is_package
        if target and not package_self:
            self._add(target, node.lineno)
        for item in node.names:
            child = ".".join(part for part in (target, item.name) if part)
            if item.name != "*" and child in self.known:
                self._add(child, node.lineno)


def collect_imports(modules: dict[str, Module]) -> tuple[list[ImportEdge], list[ImportEdge]]:
    known = set(modules)
    internal: list[ImportEdge] = []
    external: list[ImportEdge] = []
    for module in modules.values():
        visitor = _Imports(module, known)
        visitor.visit(module.tree)
        internal.extend(visitor.internal)
        external.extend(visitor.external)
    return internal, external


def _matches(module: str, prefixes: Iterable[str]) -> bool:
    return any(module == prefix or module.startswith(prefix + ".") for prefix in prefixes)


def _boundary(target: str) -> str | None:
    for label, prefixes in BOUNDARIES:
        if _matches(target, prefixes):
            return label
    return None


def _is_kernel(module: str) -> bool:
    return module not in NON_KERNEL_MODULES and not _matches(module, NON_KERNEL_PREFIXES)


def _shortest_paths(
    start: str,
    graph: dict[str, tuple[tuple[str, str | None], ...]],
    external: dict[str, tuple[tuple[str, str], ...]],
) -> dict[str, tuple[str, ...]]:
    found: dict[str, tuple[str, ...]] = {}
    queue = deque([(start, (start,))])
    visited = {start}
    while queue:
        node, path = queue.popleft()
        for target, label in graph.get(node, ()):
            next_path = path + (target,)
            if label:
                found.setdefault(label, next_path)
            elif target not in visited:
                visited.add(target)
                queue.append((target, next_path))
        for target, label in external.get(node, ()):
            found.setdefault(label, path + (target,))
    return found


def _boundary_findings(modules: dict[str, Module], edges: list[ImportEdge],
                       external_edges: list[ImportEdge]) -> list[Finding]:
    runtime = [edge for edge in edges if not edge.type_checking]
    external_runtime = [edge for edge in external_edges if not edge.type_checking]
    graph_targets: dict[str, set[str]] = defaultdict(set)
    for edge in runtime:
        graph_targets[edge.source].add(edge.target)
    # Precompute deterministic neighbors and boundary labels once. The old
    # traversal sorted and rescanned every external edge at every BFS node,
    # repeated for each kernel source in a large package tree.
    graph = {
        source: tuple((target, _boundary(target)) for target in sorted(targets))
        for source, targets in graph_targets.items()
    }
    external_by_source: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for edge in external_runtime:
        label = _boundary(edge.target)
        if label:
            external_by_source[edge.source].append((edge.target, label))
    external = {
        source: tuple(sorted(edges)) for source, edges in external_by_source.items()
    }

    findings: list[Finding] = []
    for edge in runtime + external_runtime:
        label = _boundary(edge.target)
        if _is_kernel(edge.source) and label:
            findings.append(Finding("core-boundary-direct", edge.source,
                                    f"{label}: {edge.source} -> {edge.target}", edge.line))

    owners: dict[str, list[str]] = defaultdict(list)
    for source in modules:
        if _is_kernel(source):
            parts = source.split(".")
            owner = "ingot." + parts[1] if len(parts) > 1 else "ingot.root"
            owners[owner].append(source)
    for owner, sources in sorted(owners.items()):
        best: dict[str, tuple[str, ...]] = {}
        for source in sources:
            for label, path in _shortest_paths(source, graph, external).items():
                if len(path) <= 2:
                    continue
                prior = best.get(label)
                if prior is None or (len(path), path) < (len(prior), prior):
                    best[label] = path
        for label, path in sorted(best.items()):
            findings.append(Finding("core-boundary-transitive", owner,
                                    f"{label}: " + " -> ".join(path)))
    return findings


def _cycles(modules: dict[str, Module], edges: list[ImportEdge]) -> list[Finding]:
    graph: dict[str, set[str]] = defaultdict(set)
    for edge in edges:
        if not edge.type_checking:
            graph[edge.source].add(edge.target)
    next_index = 0
    indices: dict[str, int] = {}
    low: dict[str, int] = {}
    stack: list[str] = []
    active: set[str] = set()
    groups: list[tuple[str, ...]] = []

    def visit(node: str) -> None:
        nonlocal next_index
        indices[node] = low[node] = next_index
        next_index += 1
        stack.append(node)
        active.add(node)
        for child in sorted(graph.get(node, ())):
            if child not in indices:
                visit(child)
                low[node] = min(low[node], low[child])
            elif child in active:
                low[node] = min(low[node], indices[child])
        if low[node] == indices[node]:
            component = []
            while True:
                item = stack.pop()
                active.remove(item)
                component.append(item)
                if item == node:
                    break
            if len(component) > 1 or node in graph.get(node, set()):
                groups.append(tuple(sorted(component)))

    for node in sorted(modules):
        if node not in indices:
            visit(node)
    return [Finding("runtime-import-cycle", group[0], " <-> ".join(group))
            for group in sorted(groups)]


def _executable_strings(tree: ast.AST) -> Iterable[tuple[str, int]]:
    class Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.items: list[tuple[str, int]] = []

        def _body(self, body: list[ast.stmt]) -> None:
            for index, statement in enumerate(body):
                docstring = (index == 0 and isinstance(statement, ast.Expr)
                             and isinstance(statement.value, ast.Constant)
                             and isinstance(statement.value.value, str))
                if not docstring:
                    self.visit(statement)

        def visit_Module(self, node: ast.Module) -> None:
            self._body(node.body)

        def visit_ClassDef(self, node: ast.ClassDef) -> None:
            self._body(node.body)

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            self._body(node.body)

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
            self._body(node.body)

        def visit_Constant(self, node: ast.Constant) -> None:
            if isinstance(node.value, str):
                self.items.append((node.value, getattr(node, "lineno", 1)))

    visitor = Visitor()
    visitor.visit(tree)
    yield from visitor.items


def _example_findings(modules: dict[str, Module]) -> list[Finding]:
    findings = []
    for name, module in modules.items():
        if _matches(name, ("ingot.adapters",)):
            continue
        for value, line in _executable_strings(module.tree):
            if any(pattern.search(value) for pattern in EXAMPLE_PATTERNS):
                findings.append(Finding("direct-example-reference", name, value, line))
    return findings


def _currency_findings(module: Module) -> list[Finding]:
    if _matches(module.name, ("ingot.conventions",)):
        return []
    findings: list[Finding] = []

    def currency_name(name: str) -> bool:
        return bool(CURRENCY_NAME.search(name))

    def add(name: str, value: ast.AST, line: int) -> None:
        if (currency_name(name) and isinstance(value, ast.Constant)
                and isinstance(value.value, str) and CURRENCY_CODE.fullmatch(value.value)):
            findings.append(Finding("currency-default", module.name, f"{name}={value.value}", line,
                                    "currency literal is used as a default/fallback outside the convention registry"))

    for node in ast.walk(module.tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = list(node.args.posonlyargs) + list(node.args.args)
            if node.args.defaults:
                for arg, value in zip(args[-len(node.args.defaults):], node.args.defaults):
                    add(arg.arg, value, getattr(value, "lineno", node.lineno))
            for arg, value in zip(node.args.kwonlyargs, node.args.kw_defaults):
                if value is not None:
                    add(arg.arg, value, getattr(value, "lineno", node.lineno))
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            value = node.value
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if value is not None:
                for target in targets:
                    if isinstance(target, ast.Name):
                        add(target.id, value, getattr(value, "lineno", node.lineno))
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in {"get", "setdefault"} and len(node.args) >= 2:
                key, fallback = node.args[:2]
                name = key.value if isinstance(key, ast.Constant) and isinstance(key.value, str) else (
                    key.id if isinstance(key, ast.Name) else "")
                if currency_name(name):
                    add(name, fallback, getattr(fallback, "lineno", node.lineno))
        elif isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or) and len(node.values) > 1:
            fallback = node.values[-1]
            if not isinstance(fallback, ast.Constant) or not isinstance(fallback.value, str):
                continue
            for candidate in node.values[:-1]:
                name = candidate.id if isinstance(candidate, ast.Name) else (
                    candidate.attr if isinstance(candidate, ast.Attribute) else "")
                if (isinstance(candidate, ast.Call) and isinstance(candidate.func, ast.Attribute)
                        and candidate.func.attr in {"get", "setdefault"} and candidate.args):
                    key = candidate.args[0]
                    name = key.value if isinstance(key, ast.Constant) and isinstance(key.value, str) else (
                        key.id if isinstance(key, ast.Name) else "")
                if currency_name(name):
                    add("currency_fallback", fallback, getattr(fallback, "lineno", node.lineno))
                    break
    return findings


def _facades(modules: dict[str, Module], edges: list[ImportEdge]) -> list[Finding]:
    imports: dict[str, list[ImportEdge]] = defaultdict(list)
    for edge in edges:
        if not edge.type_checking:
            imports[edge.source].append(edge)
    findings = []
    for name, module in modules.items():
        if module.is_package or not any(part.startswith("_") and not part.startswith("__")
                                        for part in name.split(".")):
            continue
        body = list(module.tree.body)
        if (body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)):
            body.pop(0)
        forwarding = all(
            isinstance(statement, (ast.Import, ast.ImportFrom))
            or (isinstance(statement, ast.Assign) and all(
                isinstance(target, ast.Name) and target.id == "__all__"
                for target in statement.targets))
            for statement in body
        )
        targets = sorted({edge.target for edge in imports.get(name, [])})
        if forwarding and targets:
            findings.append(Finding("private-forwarding-facade", name, ", ".join(targets)))
    return findings


def scan(root: Path) -> list[Finding]:
    modules = load_modules(root)
    edges, external = collect_imports(modules)
    findings = _boundary_findings(modules, edges, external)
    findings.extend(_cycles(modules, edges))
    findings.extend(_example_findings(modules))
    for module in modules.values():
        findings.extend(_currency_findings(module))
    findings.extend(_facades(modules, edges))
    for name, module in modules.items():
        size = module.path.stat().st_size
        if size > LIMIT_BYTES:
            findings.append(Finding("module-over-20kb", name, f"{size} bytes (limit {LIMIT_BYTES})"))
    unique = {finding.key: finding for finding in findings}
    return sorted(unique.values(), key=lambda finding: (finding.rule, finding.module, finding.subject))
