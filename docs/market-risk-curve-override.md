# MarketRisk curve configuration override evidence

The public CLI rates-only MarketRisk route accepts a bounded `curveConfigOverride`
for its selected EUR1D curve. The regression starts from the ordinary generation,
removes `IR_SWAP/RATE/EUR/2D/1D/1Y`, then clears the override and restores the
baseline in the same output directory. The baseline and restored generation must
match byte for byte across all nine financial CSVs. For each generation, the
manifest's `report_sha256` must match those files, core analytics must be complete,
and market calibration remains explicitly `DEFERRED` with its two deferred file
names recorded.

Against the pinned ORE source `bf423b2bfe863914618ff8062a28c58038a0d0ab`, the
existing one-swap fixture records 1,491 scenario rows, 67 raw sensitivity rows,
and 11 par sensitivity rows. Baseline native report digests are checked by the
installed-wheel test when `INGOT_RATES_ONLY_ORE_REPORTS` points to the pinned ORE
`Output/Sensi`; quote-removal native digests are recorded in the public CLI
regression. GBP1D-only and unmatched EUR1D override IDs are inert controls.

Local native receipt: the ORE executable at
`/Users/gordonlee/Documents/Engine/build/apple-make-relwithdebinfo-arm64/App/ore`
had SHA-256 `4a41fe08895fed4868107e225119b29e47e6af86c71512071d363ca6d84e53c4`.
Its output was generated in a private scratch copy containing only `SWAP_EUR`.
The candidate wheel `ingot-0.2.1-py3-none-any.whl` had SHA-256
`8f5be3255db1d7796d1d9a103ea3d5c06b4a7f8544c42d2e306a1b7dec9d0731`. The
installed-wheel test compared keyed scenario, raw and par rows exactly; it also
checked 80 scenario par rates, 436 sensitivity configuration rows, and the
Jacobian and inverse within `5e-12` and `2e-9` respectively.

`Discount/Linear` is explicitly refused before publication, with all prior
output files (including the manifest) preserved. This evidence is specific to
the one-swap fixture and does not establish general curve-override or
interpolation support.
