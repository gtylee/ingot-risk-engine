# Original MinimalSetup deterministic report bundle

> **Checkpoint evidence.** This note preserves the recorded scope, results and limitations of its stated implementation revision; later work may have superseded individual blockers. See [current status](current-status.md) for today’s supported scopes.

`render_original_minimal_setup_reports(request)` takes the parsed
`MinimalSetupRequest` and uses its exact resolved file references and market
role mappings to build source-bound market and portfolio closures. It does not
rewrite or stage a canonical input view. The two-root raw-source diagnostic
entrypoint remains available for independent source comparison. The original
entrypoint's bytes and filenames are retained as provenance; routing uses its
parsed request and resolved market roles. It
returns computed, in-memory `npv.csv`, `flows.csv`, and `curves.csv` text plus
an analytic manifest. The original request activates NPV, cashflow, curves,
simulation, and XVA. The ordinary ORE CLI remains closed for that request:
the joint EUR/GBP/FX cube, native closeout/XVA path gate, and the curves
analytic's default today-market calibration subreport are not emitted here.

The bundle binds the original raw source hashes and validates all twelve
selected curve roles: EUR/GBP discount, two BANK funding yield labels, five
index curves, and three credit labels. It samples all 240 TARGET-adjusted
monthly dates. The coupon renderer uses the 60 contractual source rows and
the original 25-column cashflow schema. No recorded output is loaded during
report generation.

After generating the reports, an external comparison against Git object
`bf423b2b:Examples/MinimalSetup/ExpectedOutput` found:

| Report | Rows | Recorded comparison |
| --- | ---: | --- |
| NPV | 1 | Exact CSV match; €1,335.214177 |
| Cashflows | 60 | Matching schema, keys and amounts; largest PV difference €1.17e-10 |
| Curves | 240 | Matching schema, dates and labels; largest discount/survival difference 2.0e-15 |

The default `outputTodaysMarketCalibration` flag is active in pinned ORE,
even though its auxiliary output is not in the pinned expected-output subset.
The bundle records that detail explicitly instead of claiming the full
original report set is available. It is a deterministic diagnostic and does
not alter normal CLI routing or the pathwise diagnostics.
