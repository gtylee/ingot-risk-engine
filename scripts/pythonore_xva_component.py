#!/usr/bin/env python3
"""Independent PythonORE component calculation from explicitly shared path inputs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from pythonore.compute.lgm import LGM1F, LGMParams
from pythonore.compute.irs_xva_utils import (aggregate_exposure_profile_from_npv_paths,
                                             compute_xva_from_npv_paths)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8"))
    model = LGM1F(LGMParams(**data["model_params"]))
    times = np.asarray(data["model_times"], dtype=float)
    states = np.asarray(data["rate_states"], dtype=float)
    p0 = np.asarray(data["discount_factors"], dtype=float)
    maturity = float(times[-1])
    bonds = np.asarray([model.discount_bond(float(t), maturity, states[i],
                                             float(p0[i]), float(p0[-1]))
                        for i, t in enumerate(times)])
    numeraires = np.asarray([model.numeraire_lgm(float(t), states[i], float(p0[i]))
                             for i, t in enumerate(times)])
    marks = np.asarray(data["deflated_marks"], dtype=float)
    profile = aggregate_exposure_profile_from_npv_paths(marks)
    closeout = np.asarray(data["deflated_closeout"], dtype=float)
    xva = compute_xva_from_npv_paths(
        np.asarray([0.0, data["default_model_time"]]),
        np.vstack([np.zeros_like(closeout), closeout]),
        np.ones(2), np.asarray([1.0, data["counterparty_survival"]]),
        np.asarray([1.0, data["own_survival"]]),
        recovery_cpty=data["counterparty_recovery"],
        recovery_own=data["own_recovery"], funding_spread=0.0,
        exposure_discounting="numeraire_deflated",
    )
    out = {"H": [float(model.H(float(t))) for t in times],
           "zeta": [float(model.zeta(float(t))) for t in times],
           "conditional_bond": bonds.tolist(), "numeraire": numeraires.tolist(),
           "epe": profile["epe"].tolist(), "ene": profile["ene"].tolist(),
           "cva": float(xva["cva"]), "dva": float(xva["dva"])}
    args.output.write_text(json.dumps(out, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
