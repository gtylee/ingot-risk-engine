# Mixed-book ordinary reports

On a mixed MarketRisk request, Ingot can publish the deterministic ordinary
pricing rows already admitted to the selected `pricing` market, without
pretending to fulfil the whole requested book. By default these are
`npv_supported.csv` and `flows_supported.csv`. Custom output names receive
the same `_supported` suffix before the extension. The partial files do not
overwrite full-book outputs, other configured outputs, or sensitivity files.

The generation manifest remains incomplete and the CLI continues to return
nonzero. The requested NPV and cashflow artifacts are marked `PARTIAL` when
a partial file was generated. `ordinary_trade:npv/<id>` and
`ordinary_trade:cashflow/<id>` list each source trade's actual report
coverage, including ordinary scope or report-specific blockers. Treat these
files as scoped rows; do not aggregate them as whole-book NPV or cashflows.

Ordinary reports are recalculated on the configured `pricing` market, not
copied from sensitivity base marks. Mixed-book report coverage is independent
of the sensitivity coverage. On the pinned public 24-trade mixed fixture,
the installed wheel publishes all 24 NPVs and 894 cashflows under the original
canonical report names. Configured sensitivities and curves remain independently
scoped; these ordinary results do not imply complete MarketRisk or XVA
compatibility. If a report cannot cover every source trade, its independently
verified rows remain scoped and are not published as complete.

The CCS adapter derives dependencies from the selected trades' contractual
terms and prices them under the configured discounting engine. It retains
the whole original portfolio's source digest. Unrelated or unsupported trades
are not rewritten or used as a source of CCS pricing dependencies.

Caps and floors are selected from original trade terms and valued together on
their configured pricing curves and normal optionlet sources. The existing
selected-market factory requires a source FX and cross-currency pricing-curve
closure; unsupported cap/floor configurations remain deferred rather than
using a simulated curve or synthetic FX input.
