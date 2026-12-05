# Raw SpreadCDS calibration

`parse_spread_cds_inputs` selects one named `SpreadCDS` default curve from
unchanged ORE curve configuration XML, CDS conventions XML, and date-prefixed
market rows. It requires exact CDS quote keys such as
`CDS/CREDIT_SPREAD/BANK/SR/USD/1Y` and a matching
`RECOVERY_RATE/RATE/BANK/SR/USD` recovery key. Spreads are decimal rates
(`0.01` is 100 basis points); recovery is a fraction. The selected discount
curve must be supplied under the exact configured ID and share the asof date.
The caller must also supply its 64-character SHA-256 source digest. SHA-256
digests retain the raw quote, convention, and curve configuration identities.

`bootstrap_spread_cds` supports the pinned ORE example's WeekendsOnly,
Quarterly, Following, CDS2015 convention, with explicit settlement days,
coupon day count, settles-accrual and pays-at-default flags. It uses QuantLib
`SpreadCdsHelper` with midpoint pricing and a piecewise flat hazard curve.
Flat hazard between pillars gives log linear survival, the interpolation used
by ORE. It checks every helper's repriced decimal spread within `1e-10` by
default. Separate CDS instruments independently price premium, protection,
and accrual rebate legs and must imply each raw spread within `1e-10`.
Calibrated pillars are frozen before restoring the process evaluation
date; `survival()` then evaluates log linear interpolation with the **credit**
curve's configured day count. Extrapolation is allowed only when configured.

`credit_inputs_on_dates` samples named counterparty and own curves into the
existing `CreditInputs` type for the caller's default-date grid. It requires
distinct obligors, matching curve asof dates and currencies, and carries the
credit and discount source identities in provenance.

This is initial SpreadCDS support, not broad ORE default curve compatibility.
The adapter rejects price/upfront, custom start dates, index terms, custom
bootstrap settings, negative-rate policies, `LastPeriodDayCounter`, duplicate
declarations, unhandled economic fields, and unsupported calendars or
schedules. Native QuantExt helper internals and the pinned PythonORE raw
implementation were not run here; quote repricing and the bounded QuantLib
equivalence are the verification gates.

The separate-process test reproduces the helper recipe inspected in pinned
PythonORE `2d13a0e9a` without importing its runtime, and compares calibrated
pillar dates and survival values to `1e-10`.

Source: native Engine `bf423b2bf`, `OREData/ored/marketdata/defaultcurve.cpp`,
`OREData/ored/configuration/defaultcurveconfig.cpp`, and
`OREData/ored/portfolio/legdata.cpp`.
