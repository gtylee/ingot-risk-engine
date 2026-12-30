# INGOT

INGOT is an independent Python pricing, exposure and risk engine, centred on
rates and FX with separately scoped credit, inflation, bond and equity capabilities. You can supply a typed portfolio in Python or
run a supported ORE XML case through the command line. INGOT uses QuantLib for
financial conventions and numerical routines. The native ORE executable is
only needed for independent comparisons.

## Get started

From the root of this checkout, use uv and Python 3.11 or later. In a POSIX shell:

```sh
uv sync --locked
. .venv/bin/activate
python examples/native_python_pricing.py
```

The example prices a synthetic USD swap. One curve forecasts its quarterly
floating coupons and another discounts the payments. Positive NPV is value
to the fixed-rate payer. You should see:

```text
sample-swap: USD 9,133.22
Priced 5 contractual cashflows
```

**Next example.** Run `python examples/native_python_xva.py` to build curves
from GBP quotes and inspect CVA, DVA and the effect of a one-basis-point bump.
[Pricing example](examples/native_python_pricing.py) · [All examples](examples/README.md) · [Native API guide](docs/native-python-api.md) · [Worked notebooks](notebooks/README.md)

**Already have ORE XML?** Try the [included EUR swap case](docs/cli-compatibility.md#try-the-included-eur-swap)
to produce `npv.csv` and `flows.csv`. For original-report cases, an exit code of
zero can accompany incomplete supplemental reports. Check the manifest before
using the results. [CLI completion rules](docs/cli-compatibility.md#interpreting-completion)

## Scope and evidence

INGOT is developer-stage software. Parsing ORE XML does not establish that
every setting or product combination is implemented. Check the source-bound
manifest and [scoped XML contract evidence](docs/ore-xml-contract-inventory.md).
Independent comparisons cover specific portfolios, market conventions, analytics
and reports. Validate the combinations you intend to use in production.
[Capabilities, limitations and native comparisons](docs/current-status.md) ·
[Paired collateral/MPOR and saved-cube replay](docs/ccs-paired-nolag-saved.md)

This README follows its checkout. A release wheel and a later commit on
`main` can print the same version. For release behaviour, use the docs at
the matching tag. Install this project from its checkout or an explicit
release artifact. [Tagged releases](https://github.com/gtylee/ingot-risk-engine/releases) ·
[0.3.0 release notes](docs/release-0.3.0.md) · [Installation and package checks](docs/packaging.md)

## Explore further

- **Performance.** On the documented 84-swap, 2,048-path lean CLI run, INGOT
  took 13.40 seconds and native ORE took 252.59 seconds. All 89 XVA rows
  matched byte for byte. ORE wrote additional reports and the run excluded
  cube dumps. [Workload, timings and report sizes](docs/performance.md#matched-lean-cli-benchmark-9-december-2026)
- **Large linear books and derivatives.** Explore netting-set cashflow
  compression or use the optional CPU Torch backend to differentiate supported
  objectives. Each has its own input and output contract.
  [Portfolio compression](docs/super-swap-compression.md) · [AAD scope](docs/aad-architecture.md)
- **Engine and validation.** [Developer walkthrough](docs/developer-walkthrough.md) ·
  [Portable test setup](docs/parallel-unit-tests.md) · [Documentation index](docs/README.md)

## Licence

Ingot’s original code is released under [BSD 3-Clause](LICENSE). Third-party material retains its own terms; see [Third-party notices](THIRD_PARTY_NOTICES.md).
