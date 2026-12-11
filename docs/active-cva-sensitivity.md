# Active CVA sensitivity from ordinary XVA XML

The ordinary XVA adapter accepts the ORE `cvaSensi` controls on the active
`xva` analytic:

```xml
<Parameter name="cvaSensi">Y</Parameter>
<Parameter name="cvaSensiGrid">1Y,3Y,5Y,10Y</Parameter>
<Parameter name="cvaSensiShiftSize">0.0001</Parameter>
```

The minimal dispatcher hook is in
`adapters/report_inputs/exposure_linear_cli_artifacts.py`: after the existing
`ExposureLinearLgmXvaRun` has resolved its selected source market, fixed
deflated EPE profiles, netting identities, and CSA digest, call
`build_source_cva_sensitivity_reports`. The adapter reads the configured
counterparty/default-curve role and raw quote sources, builds the selected
credit term structure, uses the configured discount curve for the CDS-spread
conversion, and returns the native
`cva_sensitivity_nettingset_<NettingSet>.csv` schema through the shared report
serializer. It does not change simulation paths or exposure values.

The pinned EUR/USD FX source guard permits only `cvaSensi`, `cvaSensiGrid`,
and `cvaSensiShiftSize` to vary; its canonical XML check still guards all
other source fields. Other source-bound XVA entrypoints can use the same
adapter by passing their equivalent prepared profiles and credit mapping.

This implements fixed-exposure credit bucket sensitivity. Scenario-repriced
XVA sensitivity under bumped market scenarios remains unimplemented; that
requires a scenario-by-path XVA cube with common path identities and a source
contract for the additional market bumps.

## Classic `xvaSensitivity` source analytic

The public ordinary XML dispatcher also supports the classic
`xvaSensitivity` analytic as an independent request, including when standalone
`xva` is inactive. It builds the analytic's internal XVA base from the same
raw source, then evaluates the supported configured credit and market-factor
states. It does not depend on standalone XVA being active and does not imply
that this classic analytic can run through active NoLag closeout.

The source-specific native receipt covers 16 states and 48 output groups.
Rates, survival, spot and swaption-volatility results agree within the
recorded sub-cent bounds; FX-volatility sensitivity retains an explicitly
disclosed residual of about €0.16. That residual remains visible and no
acceptance threshold was widened. The public raw-source CLI run remains a
separate verification item from these native state/output comparisons.

The static-credit sensitivity path now reuses the already built exposure for
credit-only states. On the recorded same-input comparison for that scoped CVA
lane, all 15 output hashes were unchanged while runtime fell from 42.55 s to
27.85 s. This is not an integrated classic-sensitivity parity claim. In the
separate integrated classic sensitivity comparison, 14 of 15 outputs match
exactly; the remaining 202 FX-volatility values differ by at most
4.44e-16. Neither result broadens the supported controls or establishes full
XVA/portfolio parity.
