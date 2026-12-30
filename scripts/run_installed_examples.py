"""Serial installed-wheel checks for every example, with explicit optional lanes.

Copy example source and required repository data to an isolated scratch case.
Do not put the checkout's src on PYTHONPATH. The external historical replay
requires an independently staged input pair; without it only CLI help is tested.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time


# These are completion/schema witnesses, not new financial or timing oracles.
# The examples' existing independent assertions remain enabled.
PLANS = (
    ("pricing", "core", "native_python_pricing.py", (), 30, ("sample-swap: USD 9,133.22", "Priced 5 contractual cashflows")),
    ("xva", "core", "native_python_xva.py", (), 90, ("GBP NPV:", "CVA:", "Raw quote sensitivities")),
    ("equity", "core", "native_equity_option.py", (), 30, ("Equity forward:", "Signed position NPV:")),
    ("mixed-pricing", "core", "native_mixed_portfolio.py", (), 45, ("Total GBP NPV:", "Bond clean/dirty quotation:")),
    ("aad-numpy", "core", "native_python_aad.py", ("--numpy-only",), 90, ("USD NPV", "physical rates/FX coordinates")),
    ("sampled-exposure", "core", "native_exposure_sampling.py", (), 90, ("Sampling:", "Total exact paths, including pilot:", "Production ESS:", "CVA £")),
    ("mixed-bond-xva", "core", "native_mixed_bond_xva.py", (), 90, ("Ordinary derivative XVA", "both XVA results unchanged on the same grid.")),
    ("mixed-financing-xva", "core", "native_mixed_financing_xva.py", (), 120, ("Independent contractual netting, profiles and static CVA/DVA: PASS", "Same-grid ordinary derivative marks and XVA: unchanged")),
    ("named-default", "core", "native_named_default_stress.py", (), 30, ("Conditional expected loss:",)),
    ("stress-domain", "core", "native_stress_domain.py", (), 90, ("Worst supplied candidate:", "No continuous or global optimum is claimed.")),
    ("historical-help", "core", "ore_fixed_historical.py", ("--help",), 30, ("--available-at", "--cutoff")),
    ("optional-bonds", "expanded", "native_optional_bonds.py", (), 120, ("Portfolio GBP NPV", "clean")),
    ("convertible-convergence", "expanded", "native_convertible_bond.py", (), 180, ("2048 steps:", "Conversion ratio:")),
    ("nonlinear-stress", "expanded", "native_nonlinear_stress.py", (), 180, ("Native source NPV", "equity-down-credit-wide", "rates-up-equity-up")),
    ("ten-currency", "expanded", "native_ten_currency_calibrated_book.py", (), 240, ("trades, 256 paths", "event dates", "CVA:", "DVA:")),
    ("aad-torch", "aad", "native_python_aad.py", (), 120, ("derivative per 1bp physical zero-rate shift:", "derivative per full oriented physical FX quote unit:")),
)
HELPERS = (
    ("native_ten_currency_reset_book", "make_resettable_ccs_composition"),
    ("notebook_incremental_graph", "draw_incremental_graph"),
    ("notebook_stress_proxy_diagnostics", "reconstruct_initial_proxy"),
    ("ore_fixture_contracts", "_local_swap"),
    ("ten_currency_fixed_linear_source", "prepare_case"),
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--python", default=sys.executable, help="Python with installed wheel and dependencies")
    p.add_argument("--site", type=Path, help="Optional uv/pip --target installed-wheel directory")
    p.add_argument("--expected-version", default="0.3.0")
    p.add_argument("--output", type=Path, help="New output directory, otherwise preserved temporary directory")
    p.add_argument("--expanded", action="store_true", help="Include lattice/convergence and ten-currency examples")
    p.add_argument("--aad", action="store_true", help="Include CPU Torch; must be installed")
    p.add_argument("--helpers", action="store_true", help="Import all helper modules; needs plotting/test extras")
    p.add_argument("--historical", type=Path, help="Prepared historical XML (paired with --ordinary)")
    p.add_argument("--ordinary", type=Path, help="Prepared matching ordinary XML")
    p.add_argument("--only", action="append", default=[],
        choices=[row[0] for row in PLANS] + [f"helper-{module}" for module, _ in HELPERS]
                + ["historical-replay"],
        help="Only run the named check; repeat to select several (overrides lane flags)")
    p.add_argument("--list", action="store_true", help="List the commands, timeouts and completion witnesses")
    args = p.parse_args()
    if (args.historical is None) != (args.ordinary is None):
        p.error("--historical and --ordinary must be supplied together")
    if "historical-replay" in args.only and args.historical is None:
        p.error("historical-replay requires --historical and --ordinary")
    return args


def run():
    args = parse_args()
    if args.list:
        for name, lane, filename, flags, timeout, expected in PLANS:
            mode = ("-m examples.native_ten_currency_calibrated_book" if name == "ten-currency"
                    else "examples/" + filename)
            print(f"{lane:9} {name:25} {mode} {' '.join(flags)} | {timeout}s | {', '.join(expected)}")
        for module, function in HELPERS:
            print(f"helpers   {module}.{function} import/callable | 30s")
        print("external  historical + ordinary XML | 120s | JSON trades and hashes")
        return 0

    repo = Path(__file__).resolve().parents[1]
    output = args.output.resolve() if args.output else Path(tempfile.mkdtemp(prefix="ingot-installed-examples-"))
    if output.is_relative_to(repo):
        raise ValueError("example receipts must be written outside the source checkout")
    if args.output:
        output.mkdir(parents=True, exist_ok=False)
    case = output / "case"
    shutil.copytree(repo / "examples", case / "examples",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    # Resolve the copied examples namespace even if a dependency happens to
    # install a package named examples. This touches the scratch copy only.
    (case / "examples/__init__.py").touch()
    if args.expanded or "ten-currency" in args.only:
        relative = Path("tests/fixtures/ten_currency_curves/Input")
        shutil.copytree(repo / relative, case / relative)

    env = dict(os.environ)
    # No inherited checkout paths, source metadata, or external native oracle.
    for name in ("PYTHONPATH", "INGOT_NATIVE_ORACLE", "INGOT_ORE_EXECUTABLE"):
        env.pop(name, None)
    env["PYTHONPATH"] = os.pathsep.join(str(p) for p in (
        *((args.site.resolve(),) if args.site else ()), case, case / "examples"))
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env[name] = "1"
    env["MPLBACKEND"] = "Agg"
    # Preserve a venv's launcher identity (resolving its symlink can select
    # the base interpreter without that venv's dependencies).
    python = os.path.abspath(args.python) if os.path.sep in args.python else args.python

    probe = subprocess.run([python, "-P", "-c",
        "import ingot, importlib.metadata as m, json, pathlib, sys; "
        "print(json.dumps(dict(origin=str(pathlib.Path(ingot.__file__).resolve()), "
        "version=m.version('ingot'), torch_loaded='torch' in sys.modules)))"],
        cwd=case, env=env, capture_output=True, text=True, timeout=30, check=True)
    installed = json.loads(probe.stdout)
    origin = Path(installed["origin"])
    if (installed["version"] != args.expected_version or installed["torch_loaded"]
            or origin.is_relative_to(repo) or origin.is_relative_to(case)
            or (args.site is not None and not origin.is_relative_to(args.site.resolve()))):
        raise RuntimeError(f"expected installed {args.expected_version} wheel without eager Torch: {installed}")

    enabled = {"core"} | ({"expanded"} if args.expanded else set()) | ({"aad"} if args.aad else set())
    receipt = {"package": installed, "source_commit": subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True,
        text=True, check=True).stdout.strip(), "results": []}

    def write_receipt():
        (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")

    def execute(name, command, timeout, expected, *, historical=False):
        started = time.monotonic()
        try:
            result = subprocess.run([python, "-P", *command], cwd=case, env=env,
                                    capture_output=True, text=True, timeout=timeout)
            stdout, stderr = result.stdout, result.stderr
            missing = [value for value in expected if value not in stdout]
            status = "PASS" if result.returncode == 0 and not missing else "FAIL"
            if status == "PASS" and historical:
                try:
                    data = json.loads(stdout)
                    assert data["trades"] and data["hashes"]
                except (ValueError, KeyError, AssertionError):
                    status = "FAIL"
                    missing.append("parseable historical JSON with trades and source hashes")
            returncode = result.returncode
        except subprocess.TimeoutExpired as exc:
            stdout, stderr = (value.decode(errors="replace") if isinstance(value, bytes) else value or ""
                              for value in (exc.stdout, exc.stderr))
            status, returncode, missing = "TIMEOUT", None, list(expected)
        (output / f"{name}.stdout.txt").write_text(stdout)
        (output / f"{name}.stderr.txt").write_text(stderr)
        receipt["results"].append(dict(name=name, command=[python, "-P", *command],
            timeout_seconds=timeout, elapsed_seconds=round(time.monotonic() - started, 3),
            status=status, returncode=returncode, missing_witnesses=missing))
        write_receipt()
        print(f"{status} {name}", flush=True)

    for name, lane, filename, flags, timeout, expected in PLANS:
        if (name not in args.only if args.only else lane not in enabled):
            receipt["results"].append(dict(name=name, status="NOT_RUN", reason=f"unselected {lane} lane"))
            continue
        command = ["-m", "examples.native_ten_currency_calibrated_book"] if name == "ten-currency" else [f"examples/{filename}"]
        execute(name, [*command, *flags], timeout, expected)

    for module, function in HELPERS:
        name = f"helper-{module}"
        if (name not in args.only if args.only else not args.helpers):
            receipt["results"].append(dict(name=name, status="NOT_RUN", reason="helper-import lane not requested"))
            continue
        execute(name, ["-c", f"from examples.{module} import {function}; "
                       f"assert callable({function}); print('helper import OK')"], 30, ("helper import OK",))

    if args.historical is None or (args.only and "historical-replay" not in args.only):
        receipt["results"].append(dict(name="historical-replay", status="NOT_RUN",
                                       reason="external staged XML pair not supplied"))
    else:
        execute("historical-replay", ["examples/ore_fixed_historical.py", str(args.historical.resolve()),
            str(args.ordinary.resolve()), "--start", "2016-12-30", "--end", "2017-01-17",
            "--available-at", "2017-01-18T12:00:00Z", "--cutoff", "2019-12-30T23:00:00Z"],
            120, (), historical=True)
    write_receipt()
    print(f"Receipts: {output}")
    return int(any(row["status"] in {"FAIL", "TIMEOUT"} for row in receipt["results"]))


if __name__ == "__main__":
    raise SystemExit(run())
