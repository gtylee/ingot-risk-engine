# Exact linear portfolio compression ("super swaps")

## What this changes

For a portfolio of vanilla local fixed/term-floating IRS and plain deliverable FX forwards, each live cashflow has the form

```
(known signed amount + signed rate coefficient × named index fixing)
    × conditional discount factor × valuation-currency conversion
```

An indexed coupon's constant coefficient includes its contractual spread; its slope includes the signed notional and coupon accrual. A historical fixing contributes a known amount, while a future fixing remains path-dependent and is captured on its exact fixing date. Fixed coupons and FX deliveries contribute known signed amounts.

Instead of valuing every identical payoff repeatedly, the compiler sums these signed coefficients **only within a legal netting set, counterparty, currency and the full resolved cashflow/curve/fixing geometry**. Distinct contractual keys remain in the audit. A second pass coalesces exactly identical valuation shapes (for example, deterministic signed amounts on the same currency, discount role and delivery date). The scenario grid still includes every original future fixing and payment, including precisely cancelled cashflows. This preserves the original common-random-number paths.

Valuation produces only `[netting set, path, date]` marks; currency conversion happens before adding currencies in the same legal net. The established exposure kernels calculate raw/deflated EPE, ENE and PFE from these marks, and the static credit model calculates CVA/DVA. No per-trade cube is materialized. It is deliberately not a synthetic trade-ID result.

## Calling the native API

Compile your portfolio once, independently of the numerical model and scenario configuration. Then create an executable typed request:

```python
from ingot import (
    prepare_compressed_portfolio,
    CompressedAnalyticsRequest,
    run,
)

# portfolio: original typed swaps and deliverable FX forwards.
# The compression only needs the source valuation conventions,
# named curve roles and observed historical fixings.
compressed = prepare_compressed_portfolio(
    portfolio=portfolio,
    context=context,
    market_configuration=market_configuration,
    fixings=market.fixings,
    settings=settings,
)

# Model, market curve values, scenarios, static credit, and backend
# belong to the executable request, not the compressed portfolio.
request = CompressedAnalyticsRequest(
    portfolio=compressed,
    market=market,
    model=model,
    scenario=scenario,
    credit=credit,
    spots=spots,
    model_kind="lgm",
    backend="numpy",          # or "torch-cpu"
)
result = run(request=request)

print(compressed.audit.contribution_count)
print(len(compressed.buckets), len(compressed.pricing_buckets))
print(result.npv, result.xva.cva, result.xva.dva)
print(result.profiles)
print(result.raw_net_cube.netting_sets)

# Inspect one original source trade without reconstructing its whole book:
trade_id = portfolio.trades[0].trade_id
print(compressed.audit.contributions_for(trade_id))
one_trade = result.drilldown(trade_id)
```

A compressed portfolio retains its immutable original trade/context/curve-role/fixing source, all resolved contractual bucket identities, exactly summed constant/slope coefficients, and compact immutable CSR membership containing original trade, leg and coupon coordinates. Its identity binds all coefficients, membership, source and event geometry. The executable request has a separate identity binding the selected market curve values, model parameters, scenarios, credit, spot quotes and backend. Reuse the same compressed portfolio when changing model parameters, market curve values or scenario counts; recompile if the original trades, valuation date, named curve roles or historical fixings change. The compiler factory validates the audit-to-contract-to-pricing arithmetic and prevents accidental dataclass replacement of compiled economics.

The generic `ingot.run(request)` dispatch currently supports the native multicurrency LGM implementation for compressed requests. Other models fail closed until explicitly implemented. The ordinary uncompressed API remains unchanged.

**Qualification:** these are float64 economic net exposures. Linearity changes summation order; it does not reproduce native ORE's per-trade float32 cube rounding, per-trade report files, trade allocation or per-trade XVA. Economic agreement is verified with explicit numerical tolerances, not byte equality. Compression does not change the model or approximate the payoff. It does not claim a speedup for arbitrary portfolios: unique legal netting agreements, unaligned schedules and diverse curves reduce sharing.

## Scope

The supported compressed execution implementation binds the existing typed native multicurrency LGM engine: explicit dated curves, model parameters, exact term index fixings, deliverable contractual FX maturities, ex-payment marks, and static uncollateralized bilateral credit. The model and ordinary APIs are unchanged. Overnight coupons, at-par or projected today fixings, CCS, option/exercise payoffs, active CSA/MPOR, non-unit gearing, XML moving-tenor scenario markets, and AAD are **not** supported by this compression entrypoint. Neither report compatibility nor new product coverage is implied.

The supplied workspace size bounds a single vectorized cashflow/bond batch. Storage also includes net-mark arrays, source path arrays, exact fixing vectors, and row-level bond references. It is not a global RSS cap. Source trade audit storage grows linearly with live contributions; path valuation work grows chiefly with the remaining pricing shapes and event dates, not the original trade count.

## Reproducible synthetic performance evidence

The script `scripts/benchmark_super_swaps.py` constructs a deterministic synthetic dated-curve source book, with five configured currencies, five legal netting sets, distinct curve/model clocks, 160 resolved schedule geometries (four quarterly starts, two to five year tenors), varied rates/spreads/notionals/directions, and 80% local IRS / 20% deliverable FX forwards. It constructs complete fixing/payment grids and fills observations to exactly 243 dates. Every measured path is generated and valued; no result is loaded from a reference cube.

Run fresh processes, one CPU thread, from the repository root:

```bash
export PYTHONPATH="$PWD/src:$PWD"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
python scripts/benchmark_super_swaps.py --trades 100 --paths 2048 --compare
python scripts/benchmark_super_swaps.py --trades 1000 --paths 2048
python scripts/benchmark_super_swaps.py --trades 10000 --paths 2048
python scripts/benchmark_super_swaps.py --trades 100000 --paths 2048
python scripts/benchmark_super_swaps.py --trades 100000 --paths 2048 --backend torch-cpu
```

Measured on Apple Silicon (Python 3.13.3, QuantLib 1.44, NumPy 2.1.1, optional Torch 2.7.1 CPU; single fresh process per run):

| Original trades | Live contributions | Contract buckets | Pricing shapes | Compile (s) | Simulate + price + profiles/XVA (s) | Peak RSS GiB |
|---:|---:|---:|---:|---:|---:|---:|
| 100 | 1,720 | 798 | 777 | 0.108 | 2.160 | 0.332 |
| 1,000 | 17,200 | 1,347 | 1,196 | 0.160 | 2.478 | 0.328 |
| 10,000 | 172,000 | 1,500 | 1,250 | 0.330 | 2.602 | 0.353 |
| 100,000 | 1,720,000 | 1,500 | 1,250 | 2.004 | 2.473 | 0.555 |
| 100,000 (Torch CPU) | 1,720,000 | 1,500 | 1,250 | 1.988 | 3.569 | 0.729 |

Synthetic request construction is separate (100k: about 2.09 seconds). At the 100k scale, 1,720,000 contractual contributions become 1,250 pricing shapes (1,376:1). The audit retains approximately 49 MB of numeric arrays. The calculation stores 2,488,320 legal-net coordinates (five nets × 2,048 paths × 243 dates) per cube, rather than the hypothetical 49,766,400,000 trade coordinates. The latter cube was **not** generated, so no 100k uncompressed runtime or speed ratio is claimed.

The independent ordinary native run on the same 100-trade request and CRN grid took 6.616s and produced all 49.77 million trade marks; compressed compile+evaluation took 2.268s. All raw and deflated net marks, EPE/ENE/PFE and CVA/DVA were compared against the full native result. Maximum errors: raw net 6.05e-9, deflated net 5.94e-9, profile 3.49e-9, XVA 3.64e-12. The combined comparison process peaked at 2.385 GiB (not an isolated native RSS measure). Torch and NumPy 100k aggregate values agree economically; Torch is slower for this forward-only compressed CPU workload.

The separate diverse-schedule mode deliberately breaks sharing across additional legal netting sets and contractual dates:

```bash
python scripts/benchmark_super_swaps.py --trades 100 --paths 128 --diverse --compare
```

This remains a native source benchmark; its effective event grid may exceed 243 dates. Its purpose is to measure reduced compression, not to extrapolate the aligned 100k result to every portfolio.

The measured diverse case had 100 trades, five currencies, 20 distinct legal nets and 534 effective dates (128 paths). All 1,792 original contributions were separate pricing shapes: no duplicate contractual shape was required. Compressed compile + evaluation was 4.259s (0.161 GiB peak) versus 13.783s for the full native-trade cube. Across all 1,367,040 net marks, maximum raw and deflated errors were 1.31e-9 and 1.30e-9, maximum profile error 8.15e-10, and XVA error 1.36e-12. This is a separate reduced-sharing stress, not a 100k arbitrary-book extrapolation.

## Independent native ORE multi-leg comparator

A separate optional validation harness, `scripts/validate_super_swap_ore.py`, takes an explicitly supplied synthetic ORE Examples source tree and its native executable. It stages two fresh books with identical original market, calibration, scenario, credit and netting inputs: the selected local IRS trades in one legal set, then a single multi-leg swap containing all original LegData. It rejects different currencies, counterparties, unsupported swap-level fields, duplicate report keys, unmatched reports and nonfinite numeric values. It records both staged input SHA-256 manifests, verifies that only the intentionally rewritten portfolio file differs, and binds the native executable hash. This checks native ORE's own economic linearity independently of INGOT's typed compression implementation; it is not an ORE XML compression integration.

```bash
python scripts/validate_super_swap_ore.py \
  --source /path/to/synthetic/Examples --case Case \
  --netting-set A-EUR-CSA --currency EUR --samples 32 \
  --ore /path/to/native/ore --workspace /tmp/super-swap-ore-check
```

On the prior 84-trade synthetic mixed-rates/FX source stress, the selected local swap IDs were IRS-00-0, IRS-00-1, IRS-05-1, IRS-25-0 and IRS-25-1. One native 10-leg swap produced identical summed NPV and net CVA/DVA at reporting precision. Across the 7,745 common native net-cube keys (32 paths, 243 dates including T0), the maximum absolute mark difference was EUR 0.25. Maximum EPE/ENE/PFE differences across 243 report rows were EUR 0.07/0.03/0.25 respectively. These are consistent with per-trade versus aggregated float32 mark rounding. The two native processes returned zero; the pinned native executable SHA-256 was `4a41fe08895fed4868107e225119b29e47e6af86c71512071d363ca6d84e53c4`. No performance extrapolation is based on this small comparator.

## Incremental contractual compression (separate opt-in preparation)

The current exact compressed plan can be updated directly without introducing
another valuation engine. Keep the immutable `CompressionUpdate` wrapper
(the ordinary compiled plan alone has no runtime receipt for reuse):

```python
from ingot.portfolio_compression import (
    prepare_incremental_compression, update_compressed_portfolio,
    CompressedAnalyticsRequest,
)
from ingot import run

initial = prepare_incremental_compression(
    portfolio=portfolio,
    context=context,
    market_configuration=market_configuration,
    fixings=fixings,
    settings=settings,
)
updated = update_compressed_portfolio(
    previous=initial,
    portfolio=revised_portfolio,
)
print(updated.receipt)

result = run(request=CompressedAnalyticsRequest(
    portfolio=updated.portfolio,
    market=market,
    model=model,
    scenario=scenario,
    credit=credit,
    spots=spots,
))
```

Reuse requires the exact source conventions and runtime, contractual
date/role/query-horizon grid and compatible retained trade ordering. An
eligible amendment compiles only changed trades. Membership rows remain in
canonical original trade order, and touched coefficient groups are summed
from all their current contributions, never by subtracting rounded totals.
The receipt identifies compiled/reused/add/replaced/deleted trades,
rebuilt/reused/removed contractual and pricing buckets, and any full
rebuild reason. A no-op returns the same validated compiled plan. Changed
source/grid or unsupported prior provenance takes the explicit cold
compilation path. The audit byte cap bounds retained membership, not peak RSS.

This accelerates **contractual compression preparation**, not selective
simulation/valuation of the compressed result. Execution still uses the
existing explicit net-only API and its scope. It is deliberately separate
from the ordinary full-trade incremental session.

On a separate synthetic 100,000-trade local IRS/FXF book (128 paths, 22 dates,
600,000 audit contribution rows, 48 contractual and 48 pricing buckets), a
single amendment compiled 1 trade and reused 99,999; it rebuilt 2/48
contractual buckets and 2/48 pricing shapes. Cold amended compile 1.183 s
versus warm 0.559 s (2.12×), with exact cold plan identity and bitwise
compressed raw/deflated marks and XVA. Compressed execution was separately
measured at 0.183 s warm-plan versus 0.200 s cold-plan on this run; both
execute the full existing compressed pricing route. Retained audit was
17,600,008 bytes. These figures are specific to the measured sharing and
source, not an uncompressed 100,000-trade runtime claim.

The reproducible broader fixture is in scripts/benchmark_incremental_compression.py.
The measured five-currency, five-net, 100,000-trade case uses 243 dates and 128
paths: cold amended compilation 2.152 s versus warm 1.140 s (1.89×); no-op
52.9 ms; one trade compiled and 99,999 reused; four of 1,500 coefficient
groups rebuilt. The fresh compressed raw/deflated net cubes and XVA again
matched exactly. Full compressed execution is still an ordinary complete
calculation; no faster path pricing is claimed.
