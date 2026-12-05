# Isolated QuantLib historical IBOR cashflows

`evaluate_historical_ibor` prices one explicit `HistoricalIborCashflow` with
QuantLib 1.44 `IborCoupon`, its named index, `CashFlows.npv`, and a one-leg
`Swap` using `DiscountingSwapEngine`. Supported names are EUR EURIBOR 3M,
GBP LIBOR 3M, and USD LIBOR 3M. The caller supplies accrual and payment
dates, coupon day count, nominal, gearing, spread, historical fixing map,
flat forwarding and discount rates, valuation date, and today's fixing policy.
Reference period dates and the ex-coupon date are passed to QuantLib only
when explicitly supplied.

Fixings before valuation must be present in the supplied map. A fixing dated
on valuation is historical only with `today_fixing="historical"`; otherwise
it is projected from the forwarding curve. The evaluator rejects history
beyond that publication boundary. No fixing is silently taken from ambient
QuantLib history.

Each evaluation runs in a fresh Python subprocess. QuantLib `Settings` and
index histories therefore cannot contaminate the caller or another run,
including after a pricing failure. This is suitable for standard dated
cashflow evaluation, not pathwise simulation using global QuantLib state.

The returned `fixing` is QuantLib's `coupon.indexFixing()`, the rate applied
by the coupon. For a projected short or long stub, this can differ from
`index_fixing`, which is `index.fixing(fixing_date)` for the index's standard
tenor. `coupon_rate` is `gearing × fixing + spread`; coupon amount uses this
rate and the stated coupon accrual fraction. Historical fixings agree in both
fields.

`include_settled_payment` controls `CashFlows.npv` at the valuation-date
payment boundary. The separate one-leg `Swap` is considered expired by
QuantLib on its payment date and may report zero even when `CashFlows.npv`
is explicitly asked to include that day's payment. Both values are returned
so this distinction is visible. Future payment values agree in the bounded
tests, and independent amount and flat-curve discount calculations are
checked for EUR, GBP, and USD.
