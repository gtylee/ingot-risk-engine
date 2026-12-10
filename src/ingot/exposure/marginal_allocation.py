"""Native ORE signed marginal exposure allocation on stored cube values."""
from __future__ import annotations

import numpy as np


def marginal_exposures(stored_trades: np.ndarray, signed_net: np.ndarray,
                       balances: np.ndarray, *, limit: float) -> tuple[np.ndarray, np.ndarray]:
    """Return native marginal allocated EPE/ENE [trade,date], including t0 zero.

    Allocation follows ORE's stored default NPV contribution, signed net
    exposure, settled collateral and absolute net NPV limit rules.
    """
    values = np.asarray(stored_trades, dtype=float)
    net = np.asarray(signed_net, dtype=float)
    coll = np.asarray(balances, dtype=float)
    if (values.ndim != 3 or values.shape[1:] != net.shape or net.shape != coll.shape
            or values.shape[0] < 1 or not np.isfinite(values).all()
            or not np.isfinite(net).all() or not np.isfinite(coll).all()
            or not np.isfinite(limit) or limit <= 0):
        raise ValueError("invalid native marginal allocation input")
    default = values.sum(axis=0)
    if not np.allclose(net[:, 1:], (default-coll)[:, 1:], rtol=0, atol=1e-9):
        raise ValueError("marginal net exposure must equal stored marks minus settled collateral")
    active = coll != 0.0
    equal = active & (np.abs(default) <= limit)
    pro_rata = active & ~equal
    ratio = np.divide(net, default, out=np.zeros_like(net), where=pro_rata)
    allocation = np.where(equal[None, :, :], net[None, :, :] / len(values),
                          np.where(pro_rata[None, :, :], values * ratio[None, :, :], values))
    positive = np.where(net[None, :, :] > 0.0, allocation, 0.0).mean(axis=1)
    negative = np.where(net[None, :, :] <= 0.0, -allocation, 0.0).mean(axis=1)
    positive[:, 0] = negative[:, 0] = 0.0
    return positive.astype(np.float32), negative.astype(np.float32)
