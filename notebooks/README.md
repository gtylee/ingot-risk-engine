# INGOT demo notebooks

Ten executable walkthroughs of current INGOT components, inspired by maintained PythonORE notebook topics but using INGOT APIs and raw or synthetic inputs only:

1. **Raw ORE pricing** — isolated raw-input swap, FX-forward, and cap/floor pricing; schedule and fixing checks; report rows; raw EUR swap scenario adapter.
2. **Curves and optionlets** — raw quote lineage, discount and projection curves, stripped normal optionlets, source-knot invariance, and read-only scenario-market XML.
3. **LGM simulation** — exact model functions, a bound model clock and scenario identity, seeded paths, moment diagnostics, conditional bonds, numeraires, and replayable Gaussian stream chunks.
4. **Synthetic exposure/XVA** — invented marks, pathwise netting, one-time numeraire deflation, EPE/ENE/PFE, survival-weighted CVA/DVA, and strict XVA row serialization.
5. **FX model clock and carry** — synthetic ACT/360 and ACT/365F curves on one ACT/365F model clock; exact deterministic EUR/USD carry; a reproducible one-pair stochastic FX run with deterministic rates.
6. **XML, sensitivity, and streams** — unresolved ORE sensitivity and stress definitions, independent canonical toy risk keys, pure bump-and-reprice arithmetic, strict curve report rows, and PCG64 replay.
7. **Calibrated EUR swap XVA** — raw swap input, a labelled synthetic swaption calibration quote, exact ACT/365F model-clock binding, signed payment gap, pathwise EPE/ENE, and synthetic-credit CVA/DVA.
8. **Raw Exposure cap/floor and collar** — original USD cap, floor, and collar trades; historical versus projected fixings; at-par coupon forecasts; normal optionlet values; source discounting and EUR conversion.
9. **Resettable CCS cashflows** — original EUR/USD CCS trade set; signed dated coupons and principal; historical and projected FX resets; at-par index forwards; explicit reset-notional arithmetic.
10. **MinimalSetup dual-clock XVA** — original EUR swap and source quote fits; ACT/360 source curves on the ACT/365F model clock; pathwise exposure, source credit inputs, CVA and labelled DVA/funding diagnostics.

Each notebook includes a saved figure: signed leg PV, calibrated curves, LGM paths, exposure profiles, FX carry and dispersion, typed bump effects, or calibrated EUR closeout/XVA. Charts are built from the same computed values checked in nearby assertions.

These are component demonstrations. They do not claim a complete multi-currency XVA engine, stochastic cross-currency IR/FX dynamics, PDE or AAD, ORE RNG parity, or calibration/reference parity. Notebooks 04–07 use synthetic inputs. Notebooks 08–10 use raw source `Input` files and bounded deterministic or diagnostic APIs; none reads `ExpectedOutput` or invokes native ORE or PythonORE at runtime. The MinimalSetup XVA notebook uses both native ORE and PythonORE source `Input` directories only to obtain the reviewed EUR, GBP, and EURGBP raw market roles. The separate PythonORE directory is not imported as executable code.

The raw Exposure notebooks expect the reviewed source tree at `/private/tmp/pythonore-native-coverage-20261204-final/exposure_capfloor_xva/native/Examples/Exposure/Input`. The MinimalSetup notebook expects native ORE inputs at `/Users/gordonlee/Documents/Engine/Examples/MinimalSetup/Input` and reviewed PythonORE source inputs at `/private/tmp/pythonore-e2dff507c/Examples/MinimalSetup/Input`. Each API checks the source files it supports and fails closed if required inputs are missing or changed.

## Reproduce notebooks

Run from the repository root with INGOT, QuantLib 1.44, NumPy, pandas, matplotlib, `ipykernel`, `nbformat`, `nbclient`, and `jinja2` installed. Every notebook should execute in a fresh kernel. This verification used `/private/tmp/ingot-notebook-venv/bin/python` with QuantLib 1.44 and a temporary Jupyter kernelspec pointing to that interpreter. A general local environment can use its own registered `python3` kernel:

    PYTHONPATH=src python - <<'PY'
    from pathlib import Path
    import nbformat
    from nbclient import NotebookClient
    root = Path.cwd()
    for path in sorted((root / "notebooks").glob("*.ipynb")):
        notebook = nbformat.read(path, as_version=4)
        NotebookClient(notebook, timeout=300, kernel_name="python3",
                       resources={"metadata": {"path": str(root)}}).execute()
        nbformat.write(notebook, path)
        print("executed", path.name)
    PY

All ten notebooks have been executed in clean kernels with that QuantLib 1.44 environment. The outputs for notebooks 08–10 are saved in each file. Native ORE, ORE SWIG, OREApp, PythonORE runtime code, and saved expected reports were not used.
