#!/usr/bin/env python3
"""Bounded raw EUR swap XVA diagnostic against a pinned PythonORE subprocess."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import date
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
PIN = "79525e96ba022b4a15893132bcf72ef634cf1c9d"
PYTHONORE_ROOT = Path("/private/tmp/pythonore-79525e96")
RAW = REPO / "tests/fixtures/scenario_eur_swap/Input"
sys.path.insert(0, str(REPO / "src"))

from ingot.adapters.lgm_calibration_input import to_lgm_params  # noqa: E402
from ingot.calibration import SwaptionConvention, SwaptionModelProfile, SwaptionQuoteSpec  # noqa: E402
from ingot.exposure import CreditInputs  # noqa: E402
from ingot.adapters.scenario_inputs.orchestration import price_raw_calibrated_eur_swap_xva  # noqa: E402
from ingot.simulation.lgm import LGM1F  # noqa: E402
from ingot.validation.fast import source_hash  # noqa: E402


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stage_raw(target: Path) -> dict[str, str]:
    if any(path.is_symlink() for path in RAW.rglob("*")):
        raise ValueError("raw inputs contain a symlink")
    if not (RAW / "ore.xml").is_file() or not (RAW / "swaption_quotes_20260105.txt").is_file():
        raise ValueError("raw swap and quote inputs are required")
    target.mkdir(parents=True)
    shutil.copytree(RAW, target / "Input", ignore=shutil.ignore_patterns("Output", "ExpectedOutput", "Cache"))
    return {path.relative_to(target).as_posix(): digest(path)
            for path in sorted((target / "Input").rglob("*")) if path.is_file()}


def se(values: np.ndarray) -> float:
    return float(np.std(values, ddof=1) / np.sqrt(values.size)) if values.size > 1 else 0.0


def command_result(command: list[str], cwd: Path, env: dict[str, str]) -> dict:
    try:
        result = subprocess.run(command, cwd=cwd, env=env, capture_output=True,
                                text=True, timeout=120, check=False)
        return {"command": command, "exit_code": result.returncode,
                "stdout_tail": result.stdout[-1200:], "stderr_head": result.stderr[:1200],
                "stderr_tail": result.stderr[-1800:]}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"command": command, "exit_code": None, "error": str(exc)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=53)
    parser.add_argument("--output", type=Path, default=Path("/private/tmp/pythonore-ingot-xva.json"))
    args = parser.parse_args()
    if not 2 <= args.paths <= 10000:
        parser.error("paths must be between 2 and 10000")
    actual = subprocess.check_output(["git", "-C", str(PYTHONORE_ROOT), "rev-parse", "HEAD"], text=True).strip()
    if actual != PIN or subprocess.check_output(["git", "-C", str(PYTHONORE_ROOT), "status", "--porcelain"], text=True).strip():
        raise RuntimeError("PythonORE reference must be the clean pinned commit")
    asof, default, close = date(2026, 1, 5), date(2027, 1, 6), date(2027, 1, 7)
    credit = CreditInputs((asof, default), (1.0, .98), (1.0, .99), .4, .4,
                          "ACT/365F", "synthetic:validation-explicit")
    with tempfile.TemporaryDirectory(prefix="ingot-pythonore-xva-", dir="/private/tmp") as folder:
        root = Path(folder)
        ingot_root, pythonore_root = root / "ingot", root / "pythonore"
        ingot_hashes = stage_raw(ingot_root)
        pythonore_hashes = stage_raw(pythonore_root)
        if ingot_hashes != pythonore_hashes:
            raise ValueError("engine raw input copies differ")
        run = price_raw_calibrated_eur_swap_xva(
            ingot_root / "Input/ore.xml",
            swaption_quote_file=ingot_root / "Input/swaption_quotes_20260105.txt",
            quote_specs=(SwaptionQuoteSpec("1Y", "5Y"),),
            convention=SwaptionConvention(
                profile=SwaptionModelProfile("EUR", "TARGET", "EUR-CMS-1Y", "EUR-EURIBOR-6M"),
                model_day_count="ACT/365F", smile_policy="flat_normal"),
            kappa=.03, observation_dates=(date(2028, 1, 7),),
            default_dates=(default,), closeout_dates=(close,),
            margin_observation_dates=(date(2026, 10, 5),),
            path_count=args.paths, seed=args.seed, run_id="pythonore-xva-validation",
            credit=credit, counterparty_obligor="CP", own_obligor="OWN",
        )
        scenario = run.scenario
        times = np.asarray(scenario.paths.grid.model_times, dtype=float)
        states = scenario.paths.rate_states["EUR"]
        curve = scenario.curves["EUR"]
        params = to_lgm_params(scenario.calibration_result, simulation_curve=curve,
                               simulation_grid=scenario.paths.grid)
        model = LGM1F(params)
        p0 = np.asarray([curve.discount(float(t)) for t in times])
        marks = scenario.values.values / scenario.paths.numeraires["EUR"]
        closeout_paths = np.asarray(run.deflated_closeout.values[0])
        payload = {
            "model_params": {"alpha_times": params.alpha_times, "alpha_values": params.alpha_values,
                             "kappa_times": params.kappa_times, "kappa_values": params.kappa_values,
                             "shift": params.shift, "scaling": params.scaling},
            "model_times": times.tolist(), "rate_states": states.tolist(),
            "discount_factors": p0.tolist(), "deflated_marks": marks.tolist(),
            "deflated_closeout": closeout_paths.tolist(),
            "default_model_time": curve.time_from_date(default),
            "counterparty_survival": .98, "own_survival": .99,
            "counterparty_recovery": .4, "own_recovery": .4,
        }
        bridge_input, bridge_output = root / "component-input.json", root / "component-output.json"
        bridge_input.write_text(json.dumps(payload), encoding="utf-8")
        pythonore_env = dict(os.environ, PYTHONPATH=str(PYTHONORE_ROOT / "src"))
        pythonore_env.pop("INGOT_NATIVE_ORACLE", None)
        bridge_command = [sys.executable, "-B", str(REPO / "scripts/pythonore_xva_component.py"),
                          str(bridge_input), str(bridge_output)]
        bridge_run = command_result(bridge_command, pythonore_root, pythonore_env)
        if bridge_run["exit_code"] != 0 or not bridge_output.is_file():
            raise RuntimeError(f"PythonORE component subprocess failed: {bridge_run}")
        other = json.loads(bridge_output.read_text())
        bonds = np.asarray([model.conditional_bond(float(t), float(times[-1]), states[i], curve)
                            for i, t in enumerate(times)])
        numeraires = scenario.paths.numeraires["EUR"]
        expected = {"H": np.asarray([model.H(float(t)) for t in times]),
                    "zeta": np.asarray([model.zeta(float(t)) for t in times]),
                    "conditional_bond": bonds, "numeraire": numeraires,
                    "epe": np.asarray(run.exposure_profiles.epe),
                    "ene": np.asarray(run.exposure_profiles.ene),
                    "cva": np.asarray(run.credit_adjustment.cva),
                    "dva": np.asarray(run.credit_adjustment.dva)}
        errors = {key: float(np.max(np.abs(np.asarray(other[key]) - value)))
                  for key, value in expected.items()}
        epe_se = [se(np.maximum(row, 0)) for row in marks]
        ene_se = [se(np.maximum(-row, 0)) for row in marks]
        cp_terms = .6 * .02 * np.maximum(closeout_paths, 0)
        own_terms = .6 * .01 * np.maximum(-closeout_paths, 0)
        cli_command = [sys.executable, "-B", "-m", "pythonore.apps.ore_snapshot_cli",
                       "Input/ore.xml", "--engine", "python", "--xva", "--paths", str(args.paths),
                       "--seed", str(args.seed), "--rng", "numpy", "--lgm-param-source", "python",
                       "--xva-mode", "classic", "--output-root", str(pythonore_root / "Generated")]
        cli_run = command_result(cli_command, pythonore_root, pythonore_env)
        cli_status = ("PASS" if cli_run["exit_code"] == 0 else
                      "UNSUPPORTED" if "Strict raw-input curve fitting failed" in cli_run.get("stderr_tail", "")
                      else "EXECUTION_FAILURE")
        report = {
            "schema_version": 1, "status": "DIAGNOSTIC_ONLY",
            "full_pythonore_xva_status": cli_status,
            "full_xva_parity": "UNSUPPORTED",
            "reason": "PythonORE raw XVA lane cannot resolve this fixture's discount curve mapping; shared-path components do not establish independent full XVA parity",
            "ingot_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
            "ingot_worktree_dirty": bool(subprocess.check_output(
                ["git", "status", "--porcelain", "--untracked-files=all"], cwd=REPO, text=True).strip()),
            "effective_source_sha256": source_hash(
                REPO, ("src/ingot", "scripts/compare_pythonore_xva.py",
                       "scripts/pythonore_xva_component.py")),
            "pythonore_commit": PIN, "python": sys.version.split()[0],
            "numpy_version": np.__version__,
            "raw_input_sha256": ingot_hashes, "quote_source": "synthetic:raw-swaption-quote-fixture",
            "credit_source": credit.provenance, "paths": args.paths, "seed": args.seed,
            "model_clock": "ACT/365F", "rate_projection": "contractual-period-forward",
            "model_parameters": payload["model_params"],
            "calibration": {"success": scenario.calibration_result.success,
                            "source_curve_digest": scenario.calibration_result.source_curve_digest,
                            "price_residuals": scenario.calibration_result.price_residuals},
            "collateral": "no margin calls; CsaTerms(currency='EUR')",
            "mpor": {"default": default.isoformat(), "closeout": close.isoformat(),
                     "gap_payment_policy": "(default, closeout] with numeraire accumulation"},
            "ingot": {"trade_npv_t0": scenario.npv_t0,
                      "dated_epe": dict(zip((d.isoformat() for d in run.exposure_profiles.dates),
                                            run.exposure_profiles.epe)),
                      "dated_ene": dict(zip((d.isoformat() for d in run.exposure_profiles.dates),
                                            run.exposure_profiles.ene)),
                      "dated_epe_se": dict(zip((d.isoformat() for d in run.exposure_profiles.dates), epe_se)),
                      "dated_ene_se": dict(zip((d.isoformat() for d in run.exposure_profiles.dates), ene_se)),
                      "cva": run.credit_adjustment.cva, "dva": run.credit_adjustment.dva,
                      "cva_se": se(cp_terms), "dva_se": se(own_terms)},
            "shared_path_component": {"status": "PASS" if all(v <= 1e-8 for v in errors.values())
                                      else "FAIL", "max_absolute_error": errors,
                                      "bridge_input_sha256": digest(bridge_input),
                                      "bridge_output_sha256": digest(bridge_output),
                                      "pythonore_subprocess": bridge_run},
            "pythonore_raw_xva_subprocess": cli_run,
            "fva_claim": "NONE",
        }
        args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps({"status": report["status"], "full_pythonore_xva_status": cli_status,
                          "component": report["shared_path_component"]["status"],
                          "cva": report["ingot"]["cva"], "dva": report["ingot"]["dva"]}))
        return 0 if report["shared_path_component"]["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
