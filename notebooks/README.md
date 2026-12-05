# INGOT demo notebooks

Seven executable walkthroughs of current INGOT components, inspired by maintained PythonORE notebook topics but using INGOT APIs and raw or synthetic inputs only:

1. **Raw ORE pricing** — isolated raw-input swap, FX-forward, and cap/floor pricing; schedule and fixing checks; report rows; raw EUR swap scenario adapter.
2. **Curves and optionlets** — raw quote lineage, discount and projection curves, stripped normal optionlets, source-knot invariance, and read-only scenario-market XML.
3. **LGM simulation** — exact model functions, a bound model clock and scenario identity, seeded paths, moment diagnostics, conditional bonds, numeraires, and replayable Gaussian stream chunks.
4. **Synthetic exposure/XVA** — invented marks, pathwise netting, one-time numeraire deflation, EPE/ENE/PFE, survival-weighted CVA/DVA, and strict XVA row serialization.
5. **FX model clock and carry** — synthetic ACT/360 and ACT/365F curves on one ACT/365F model clock; exact deterministic EUR/USD carry; a reproducible one-pair stochastic FX run with deterministic rates.
6. **XML, sensitivity, and streams** — unresolved ORE sensitivity and stress definitions, independent canonical toy risk keys, pure bump-and-reprice arithmetic, strict curve report rows, and PCG64 replay.
7. **Calibrated EUR swap XVA** — raw swap input, a labelled synthetic swaption calibration quote, exact ACT/365F model-clock binding, signed payment gap, pathwise EPE/ENE, and synthetic-credit CVA/DVA.

Each notebook includes a saved figure: signed leg PV, calibrated curves, LGM paths, exposure profiles, FX carry and dispersion, typed bump effects, or calibrated EUR closeout/XVA. Charts are built from the same computed values checked in nearby assertions.

These are component demonstrations. They do not claim a complete multi-currency XVA engine, stochastic cross-currency IR/FX dynamics, PDE or AAD, ORE RNG parity, or calibration/reference parity. The final three notebooks use synthetic data and contain no native ORE or PythonORE runtime imports or output dependencies.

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

All seven notebooks were executed in clean kernels with that temporary QuantLib 1.44 environment on 5 December 2026. The notebook outputs are saved in each file. Native ORE, ORE SWIG, OREApp, and PythonORE outputs were not used.
