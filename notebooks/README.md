# INGOT demo notebooks

Four executed walkthroughs of current public APIs, with mathematical steps, engine conventions, intermediate tables, plots, and explicit limits:

1. **Raw ORE pricing** — isolated raw-input swap/FX/cap-floor runs, cashflow schedule/fixing table, leg signs, explicit PV sums, a raw EUR scenario-adapter run, and a historical ten-case comparison matrix.
2. **Curves and optionlets** — raw quote lineage, OIS discount factors/zero yields, EURIBOR projection forwards, term-vol quote IDs, stripped knots, quote-repricing checks, and source-knot invariance across observation grids.
3. **LGM simulation** — exact H(t)/zeta(t), a metadata-bearing ContinuousCurveView, explicitly bound model clock, ScenarioIdentity, seeded paths, a Bonferroni family-level moment gate, conditional bonds, and normalized numeraires.
4. **Synthetic exposure/XVA** — real simulation path IDs and ScenarioIdentity, the numeraire_paths_from_scenario bridge, synthetic marks, gross versus net exposure, one-time deflation, EPE/ENE/PFE, CVA/DVA contributions, and a double-discount check.

## Reproduce notebooks

From repository root, install INGOT and notebook dependencies, then run each notebook in a fresh kernel:

    python -m pip install -e .
    python -m pip install ipykernel nbformat nbclient matplotlib pandas jupyter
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
        print("executed", path)
    PY

Dependencies beyond INGOT's QuantLib and NumPy are pandas, matplotlib, ipykernel, nbformat, and nbclient.

## Optional external three-engine comparison

This separate opt-in harness launches native ORE, PythonORE, and INGOT in separate processes. It is not called by notebook execution. Do not run it unless a new native comparison is explicitly wanted. With native ORE and the pinned PythonORE checkout/interpreter available:

    INGOT_NATIVE_ORACLE=1 INGOT_ORE_EXECUTABLE=/path/to/ore PYTHONPATH=src pytest tests/integration/test_native_oracle.py

Or run scripts/compare_native.py for one fixture with --native-ore /path/to/ore and --provenance-output /tmp/run.json. Each engine gets fresh Input/ only. Notebook 01 labels the 4 Dec 2026 three-engine report as historical evidence; it is distinct from the earlier baseline in docs/validation-infrastructure.md. Temporary detailed reports are not notebook dependencies.

FX cashflow reports are unsupported. The LGM example generates factor paths only. Notebook 04 uses synthetic inputs rather than full scenario pricing/XVA.
