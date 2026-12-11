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

The scoped raw-source comparison covers 33 CVA sensitivity keys. Keyed
non-FX results match native; the FX-volatility component retains an
explicitly disclosed residual of about €0.16. That residual remains visible
and no acceptance threshold was widened. The fixture has no DVA rows, so it
does not validate DVA sensitivity parity or support a broad DVA claim.

The static-credit sensitivity path reuses the already built exposure for
credit-only states. Its earlier scoped CVA timing comparison preserved all 15
output hashes while runtime fell from 42.55 s to 27.85 s. The classic report
now carries CVA and DVA component values, but native validation remains
limited to the CVA fixture described above. Neither comparison establishes
full XVA or portfolio parity.
