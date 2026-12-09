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

```python
from ingot.portfolio_compression import (
    prepare_compressed_lgm,
    evaluate_compressed_lgm,
)

# request: typed CrossCurrencyLgmRequest, with dated source curves,
# exact index roles, explicit model, oriented spots, scenarios and credit.
plan = prepare_compressed_lgm(request)
result = evaluate_compressed_lgm(plan, backend="numpy")
# Optional real float64 CPU Torch backend:
# result = evaluate_compressed_lgm(plan, backend="torch-cpu")

print(plan.audit.contribution_count)
print(len(plan.buckets), len(plan.pricing_buckets))
print(result.npv, result.xva.cva, result.xva.dva)
print(result.profiles)
print(result.raw_net_cube.netting_sets)

# Inspect one original source trade separately, on the same path grid:
trade_id = request.portfolio.trades[0].trade_id
print(plan.audit.contributions_for(trade_id))
one_trade = result.drilldown(trade_id)
```

The `run_compressed_lgm(request, backend=...)` convenience wrapper does both compilation and evaluation. A plan retains the immutable source request, all resolved bucket identities, compensated constant/slope sums, a digest, and compact immutable CSR membership containing the original trade, leg and coupon coordinates, signed coefficients, and bucket ID. The audit includes cancelled coefficients and permits individual original-trade drilldown without re-simulating or valuing the whole book.

**Qualification:** these are float64 economic net exposures. Linearity changes summation order; it does not reproduce native ORE's per-trade float32 cube rounding, per-trade report files, trade allocation or per-trade XVA. Economic agreement is verified with explicit numerical tolerances, not byte equality. Compression does not change the model or approximate the payoff. It does not claim a speedup for arbitrary portfolios: unique legal netting agreements, unaligned schedules and diverse curves reduce sharing.

## Scope

The current opt-in route is the existing typed native multicurrency LGM request: explicit dated curves, model parameters, exact term index fixings, deliverable contractual FX maturities, ex-payment marks, and static uncollateralized bilateral credit. The model and ordinary APIs are unchanged. Overnight coupons, at-par or projected today fixings, CCS, option/exercise payoffs, active CSA/MPOR, non-unit gearing, XML moving-tenor scenario markets, and AAD are **not** supported by this compression entrypoint. Neither report compatibility nor new product coverage is implied.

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
| 100 | 1,720 | 798 | 777 | 0.097 | 2.129 | 0.335 |
| 1,000 | 17,200 | 1,347 | 1,196 | 0.144 | 2.389 | 0.326 |
| 10,000 | 172,000 | 1,500 | 1,250 | 0.299 | 2.429 | 0.350 |
| 100,000 | 1,720,000 | 1,500 | 1,250 | 2.059 | 2.498 | 0.528 |
| 100,000 (Torch CPU) | 1,720,000 | 1,500 | 1,250 | 2.014 | 3.608 | 0.675 |

Synthetic request construction is separate (100k: about 2.09 seconds). At the 100k scale, 1,720,000 contractual contributions become 1,250 pricing shapes (1,376:1). The audit retains approximately 49 MB of numeric arrays. The calculation stores 2,488,320 legal-net coordinates (five nets × 2,048 paths × 243 dates) per cube, rather than the hypothetical 49,766,400,000 trade coordinates. The latter cube was **not** generated, so no 100k uncompressed runtime or speed ratio is claimed.

The independent ordinary native run on the same 100-trade request and CRN grid took 6.722s and produced all 49.77 million trade marks; compressed compile+evaluation took 2.226s. All raw and deflated net marks, EPE/ENE/PFE and CVA/DVA were compared against the full native result. Maximum errors: raw net 6.05e-9, deflated net 5.94e-9, profile 3.49e-9, XVA 3.64e-12. The combined comparison process peaked at 2.389 GiB (not an isolated native RSS measure). Torch and NumPy 100k aggregate values agree economically; Torch is slower for this forward-only compressed CPU workload.

The separate diverse-schedule mode deliberately breaks sharing across additional legal netting sets and contractual dates:

```bash
python scripts/benchmark_super_swaps.py --trades 100 --paths 128 --diverse --compare
```

This remains a native source benchmark; its effective event grid may exceed 243 dates. Its purpose is to measure reduced compression, not to extrapolate the aligned 100k result to every portfolio.
