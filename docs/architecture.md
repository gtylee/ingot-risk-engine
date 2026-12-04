# INGOT: architecture and first acceptance slice

INGOT is a clean, independent Python implementation of linear rates/FX and caps/floors pricing and XVA with an ORE-compatible file boundary. Native ORE and PythonORE are external validation oracles only, never runtime imports. Source pin for architectural reference: PythonORE ade4c29a0. Start with deterministic EUR fixed/float swap pricing; no simulation or XVA claims yet.

Dependency direction: CLI -> engine -> adapter/market/pricing/reports; pricing depends on domain only, never XML, QuantLib, output files or CLI. Adapter parses configuration, market module builds calendars/curves using QuantLib and compiles cashflows, pure pricing computes signed discounted amounts. Separate future scenario-market representation, typed valuation dates/measure, netting/collateral and XVA. NumPy/Torch share schedules and explicit curve state; no duplicated economic conventions.

## Initial shared interface
- domain.py frozen dataclasses: ValuationContext(asof: date, base_currency: str), SwapLeg(payer: bool, currency: str, notional: float, leg_type: str, start: date, end: date, tenor: str, calendar: str, convention: str, term_convention: str, day_count: str, fixed_rate: float|None=None, index: str|None=None, spread: float=0, fixing_days: int=2), Swap(trade_id: str, counterparty: str, netting_set: str, legs: tuple[SwapLeg,...]); RunRequest(context: ValuationContext, portfolio: tuple[Swap,...], input_dir: Path, output_dir: Path, market_data_file: Path, fixing_data_file: Path|None, curve_config_file: Path, conventions_file: Path, market_config_file: Path, market_configuration: str, reports: dict[str,str]).
- CompiledCashflow(trade_id: str, leg_no: int, cashflow_no: int, pay_date: date, accrual_start: date, accrual_end: date, accrual: float, notional: float, coupon: float, payer: bool, currency: str, discount_factor: float, fixing_date: date|None=None, fixing_value: float|None=None).
- PricingResult(context: ValuationContext, trades: tuple[Swap,...], cashflows: tuple[PricedCashflow,...], npvs: dict[str,float]); PricedCashflow(flow: CompiledCashflow, amount: float, present_value: float).
- adapters/ore_input.py read_request(ore_xml: Path) -> RunRequest; reject unsupported active analytics/trades/leg configs, resolve paths in supported case layout; market.py compile_cashflows(request: RunRequest) -> tuple[CompiledCashflow,...] with raw input only.
- pricing.py price(request: RunRequest, flows: tuple[CompiledCashflow,...]) -> PricingResult (no IO); reports/ore_csv.py write_reports(result: PricingResult, output_dir: Path, reports: dict[str,str]) -> None; engine.py run(ore_xml: Path) -> PricingResult. CLI positional ore.xml, errors nonzero. No output written for unsupported/invalid request.
- validation comparator accepts separate fresh native results, never called by runtime; exact schema and unique keyed rows including multiplicity, documented numeric tolerance and provenance. Track minimal raw-only input fixture copied from native MinimalSetup with only npv/cashflow active. No native outputs in fixture. Fresh isolated native executable invoked separately. If numerical mismatch remains, record explicitly; never falsely claim parity.
- Stages: EUR swap pricing -> rates/FX linear -> caps/floors -> paired scenario generation -> CSA/netting exposure -> XVA -> Torch/AAD. Preserve old PythonORE and continue parity independently.

## Second slice: multi-trade rates and FX pricing (shared implementation contract)

Preserve initial CLI and tests. Introduce `FXForward(trade_id, counterparty, netting_set, maturity: date, bought_currency: str, bought_amount: float, sold_currency: str, sold_amount: float)` and `Trade = Swap | FXForward` for the second slice; the later cap/floor slice extends Trade with `CapFloorTrade`. RunRequest and PricingResult portfolios use Trade. FX is deliverable, constant two amounts, future value date. For now reject cashflow analytic when any FXForward is present (until native FX flow reporting verified); use NPV-only FX fixture. Swaps retain supported EUR fixed/float cashflows, expand multi-trade payer/receiver, spread, varied tenors.
- `CashflowSpec` contains all contractual fields of CompiledCashflow except coupon, discount_factor and fixing_value; include fixed_rate/index/spread and fixing_date. Separate market schedule compilation from evaluation; keep CompiledCashflow existing constructor and add optional `fx_to_base: float = 1.0` for compatibility; build it from evaluated specs (do not duplicate convention arithmetic).
- `EvaluatedFXForward(trade_id: str, bought_discount_factor: float, sold_discount_factor: float, bought_fx_to_base: float, sold_fx_to_base: float, npv_currency: str, notional_currency: str, notional: float)`; valuation = bought_amount*DF_bought*FX_bought_to_base - sold_amount*DF_sold*FX_sold_to_base. NPV local currency = base NPV / FX_to_base for npv_currency; notional currency/amount from verified native report conventions (market and report workers coordinate). `compile_cashflows(request)` returns tuple of CompiledCashflow | EvaluatedFXForward; price consumes union. Keep result.npvs base values for existing tests; add `TradeValuation(trade_id, npv_local, npv_currency, npv_base, notional, notional_currency, notional_base, maturity: date)` and PricingResult `valuations: tuple[TradeValuation,...]=()`; add PricedCashflow.present_value_base optional/default as compatibility. Reports consume valuations for NPV, old fallback only for legacy unit fixtures; no mixed-currency guessing.
- Typed immutable MarketSnapshot, separate parsing/strict selected configuration, date/duplicate quote validation, explicit FX spot orientation, discount curves. Restore QuantLib global date after compile. Build only supported market/curve types; no reference output dependencies. Market worker owns market.py and market-only submodules; adapter worker owns ore_input.py and tests/fixtures including multi_swap and fx_forward; coordinate fixture config/spec with market worker. Report/validation worker owns ore_csv.py, comparator/tests/integration, report tests, README. Domain worker owns domain.py/pricing.py/domain tests. Coordinator integrates, runs fresh native cases in separate temp directories and checks exact schema, key multiplicity, all fields and tolerances. Unsupported FX cashflow fails before output. No simulator/XVA, no remote push.

## Calibrated market and cap/floor slice

`MarketSnapshot` retains selected raw quote values and configuration mappings.
`build_market(request, snapshot)` creates an immutable `BuiltMarket` containing
discount and forwarding curves, oriented as-of FX spots, fixings, and selected
quote/configuration/source hashes. Runtime pricing receives explicit
`ValuationContext`, typed trades/schedules, and the built snapshot; price
functions do not reopen files. Contract schedules are compiled independently
from quote and curve evaluation. Floating index accrual and paid coupon accrual
remain separate quantities.

The currently validated bootstrap recipes are configured direct zero quotes
and overnight deposit/OIS helpers for EUR EONIA/ESTR, USD SOFR, and GBP SONIA.
Unsupported helper segments fail closed. As-of fixing synthesis is allowed
only when ORE's `implyTodaysFixings` input explicitly requests it, and the
result is marked as implied in market provenance. Normal cap/floor inputs are
stripped into a typed optionlet surface with quote provenance; optionlet
valuation uses an analytic normal payoff and rejects out-of-domain volatility
queries. See `docs/acceptance.md` for the fixture-by-fixture native results.

## Scenario and XVA boundary

The proposed scenario model, generation, measure, and cube interfaces are
documented in [`scenario-market-interface.md`](scenario-market-interface.md).
That note is design only: scenario generation, calibrated LGM models, exposure,
and XVA remain unsupported until separate native acceptance cases pass.
