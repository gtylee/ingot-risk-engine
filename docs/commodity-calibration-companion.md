# Scoped commodity calibration details

When the heterogeneous Exposure CLI requests today's-market calibration,
INGOT can report selected commodity curves without pricing any commodity
trades. A commodity requested by the cross-asset model needs a price and a
volatility curve; a name listed for the initial simulation market requests
its corresponding object. A dormant curve configuration or market quote by
itself does not produce a report.

The separate `todaysmarketcalibration_commodity_scoped.csv` uses ORE's
calibration detail schema (including its legacy `currenct` result key). The price
rows are measured from a Direct/Linear outright forward curve with an
explicit T+2 spot quote, dated forward quotes, and the selected day counter.
The volatility rows are metadata for the fully built absolute-strike
Black-variance surface. The manifest records every source node and its
value as verified against the actual built surface. The legacy native
`isArbitrageFree=false` metadata is not the result of an arbitrage test.

On the verified WTI case, 77 price pillars and the 21 volatility nodes
produced 167 native detail rows and no commodity helper cashflows. All 167
rows matched native ORE. Missing required quotes or unsupported report grids
leave the affected object unsupported; successfully verified objects may
still be reported. Non-default commodity role overrides, eager market
selection, calendar overrides, and other curve or volatility constructions
are outside this slice. The aggregate native calibration report remains
partial. This is not commodity trade pricing, simulation, or XVA support.
