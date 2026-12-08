# Automated architecture gate

The gate in `scripts/architecture/check_architecture.py` checks the Python import graph with the standard library AST. It runs against `src/ingot` and has no runtime dependency on INGOT, QuantLib, pytest, or ORE.

Run it from the repository root:

```sh
python scripts/architecture/check_architecture.py
```

Use `--verbose` to list accepted debt and `--json` for a machine-readable report. The gate exits nonzero for any new finding, any stale baseline entry, an invalid baseline, or Python syntax that prevents a module from being parsed.

## Checks

- **Kernel boundaries:** direct and transitive runtime imports from core modules into adapters, ORE definition/XML readers, CLI, reports, validation, test/oracle fixtures, or XML parsers. `TYPE_CHECKING` imports are excluded. Direct findings name the exact edge; each package's transitive finding includes an exact shortest witness path to the boundary.
- **Runtime cycles:** strongly connected import components. Imports inside a positive `TYPE_CHECKING` block do not count.
- **Private forwarding facades:** private modules whose executable contents only re-export internal imports (and optional `__all__`).
- **Direct example references:** executable string literals containing selected ORE example paths, fixture/oracle paths, exact trade IDs, curve IDs, and ORE curve/quote identifiers outside `adapters/`. Prose and docstrings are ignored.
- **Currency defaults:** three-letter currency literals used as function defaults or currency-keyed fallbacks/assignments. Plain currency values in typed configuration are allowed. Literals in `ingot.conventions` are exempt because that package owns registered conventions; this is a path-specific exception, not a general currency exemption.
- **Module size:** production modules under `src/ingot` larger than 20 KiB (20,480 bytes).

The currency and identity checks deliberately distinguish values from defaults. `ValuationContext` and `MarketSnapshot` tests construct a CHF request with separate configured discount and projection curve IDs, and resolve USD-SOFR and GBP-SONIA conventions. A synthetic typed request is relabeled from EUR to CAD while preserving explicit alternate curve and convention identities; the static gate allows both configurations.

## Baseline

`scripts/architecture/baseline.json` records exact existing findings at frozen commit `c0178d3`. Every entry has a rule, module, exact subject, and reason. Wildcards are rejected. A new finding fails the gate; when a finding is fixed, its stale entry also fails until removed. This makes baseline debt shrink as fixes are integrated and prevents a folder-wide or rule-wide waiver.

Frozen baseline counts:

| Rule | Findings |
|---|---:|
| Direct core boundary imports | 74 |
| Transitive core boundary paths | 18 |
| Currency defaults/fallbacks | 5 |
| Direct example references | 123 |
| Modules over 20 KiB | 2 |
| Runtime import cycles | 2 |
| **Total** | **224** |

These are recorded violations, not accepted architecture. In particular, the direct-reference count is per exact module and literal; it does not permit additional identifiers in those modules.

## Historical architecture cleanup

At baseline `460f5ac`, the market-builder pass resolved 55 exact findings by moving Exposure and CurveBuilding source selection, XML validation, and pinned recipe details into `adapters/market_inputs`. A follow-up ownership correction keeps the resolved helper construction and coupon cashflows in adapters, while reusable dated-node construction, explicit-as-of helper bootstrapping, compounded and resettable basis valuation, and bracketed root solving live in `market_builders`. The helper bootstrap receives its as-of date, day counter, and extrapolation policy explicitly. At that checkpoint the gate had 42 inherited findings, with no new or stale entries.

## Verified current checkpoint

At exact `0de5f0a9acadf71504177cd5c4b0836ad3786024`, the architecture gate passed with **zero current, zero new and zero stale findings**. The baseline is empty. This is a static dependency / source discipline check, not numeric or production certification. See [current status](current-status.md) and [AGENTS ownership rules](../AGENTS.md).

## Focused tests

```sh
python scripts/run_unit_tests_parallel.py tests/unit/architecture --workers 1
```

The focused suite exercises direct and transitive imports, `TYPE_CHECKING`, cycle and facade mutations, exact example detection, strict size boundaries, currency relabeling, alternate curve/convention identity, and baseline wildcard rejection. It does not run the native ORE oracle or establish fresh pricing parity.
