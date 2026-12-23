# Pinned NPVMEM EUR equity-call witness

This is a numerical regression, not production NPVMEM support. No reference mark
or reported CVA enters calibration or valuation. The test uses actual Ingot
expiry intrinsic, discounted-cube, exposure aggregation and CVA/DVA functions.
The stored-coefficient regression and LGM deflation are independent **test**
calculations. It does not exercise a scripted XML/AMC dispatch, Ingot path
generation, other products, collateral, sensitivities, or convergence.

The synthetic pinned native ORE build (bf423b2, QL 1.41) ran one European EUR
call, quantity 1,000, strike 4,350, flat equity volatility 18%, spot 4,337.5,
underlying EQ-RIC:.STOXX50E and September 5 2023 expiry/settlement.
The attached path tables are decoded native path exports: each records an initial
state and 32 ordered pairs (equity log level, Gaussian rate state) for each of
the four future contractual dates. Outer panel: SobolBrownianBridge, seed 42.
Separate training panels: MersenneTwister, seeds 43 and 113, 32 paths, no added
time refinements. The same outer archive was supplied as amcPathDataInput to
both native runs; TrainingSeed alone changed. Their native rawcube.csv and
xva.csv are included unmodified. The native AMC expression was
max(NPVMEM(Option, _AMC_SimDates[i], i, 1 == 1), 0) before settlement.
SHA256SUMS identifies the exact included data, not an oracle for candidate prices.

The test fits six quadratic basis terms on each independent training panel,
then applies the saved fit to outer paths. It compares all path marks at both
pre-expiry dates (EUR 0.02 absolute tolerance for native cube output and
rounded calibration reconstruction); post-settlement values must be exactly
zero. Pinned CVAs are EUR 313.34 and EUR 339.56, checked within half a cent.
No ORE binary, Boost archive or network is necessary to replay this witness:

    PYTHONPATH=src python -m pytest -q tests/integration/test_pinned_npvmem_equity.py

For fixture integrity run `shasum -a 256 -c SHA256SUMS` in this directory.
