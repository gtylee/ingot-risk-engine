"""Optional tensor backend contracts without importing torch on NumPy use."""
from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from ingot.numerical.backend import BackendContractError, NumericalBackend


def test_numpy_backend_is_float64_and_rejects_gradient_requests():
    backend = NumericalBackend.numpy()
    values = backend.array([1, 2.5])
    assert values.dtype == np.float64
    backend.validate(values)
    with pytest.raises(BackendContractError, match="cannot require gradients"):
        backend.array([1.0], requires_grad=True)


def test_mps_is_rejected_without_importing_or_installing_torch():
    with pytest.raises(BackendContractError, match="MPS.*float64"):
        NumericalBackend.torch("mps")


def test_importing_numerical_backend_does_not_import_optional_torch():
    completed = subprocess.run(
        [sys.executable, "-c",
         "import sys; sys.path.insert(0, 'src'); "
          "import ingot; import ingot.aad; import ingot.numerical.backend; "
         "assert 'torch' not in sys.modules"],
        check=False, capture_output=True, text=True,
    )
    assert completed.returncode == 0, completed.stderr


def _synthetic_price(a, b):
    # A two-cashflow present value depending on distinct curve pillars.
    return 100.0 * a + 40.0 * b * b


def _synthetic_central_difference():
    h = 1.0e-5
    return (
        (_synthetic_price(0.91 + h, 0.83) - _synthetic_price(0.91 - h, 0.83)) / (2.0 * h),
        (_synthetic_price(0.91, 0.83 + h) - _synthetic_price(0.91, 0.83 - h)) / (2.0 * h),
    )


def test_synthetic_present_value_gradient_matches_analytic_and_central_difference():
    analytic = (100.0, 80.0 * 0.83)
    assert analytic == pytest.approx(_synthetic_central_difference(), rel=1e-8, abs=1e-8)


def test_torch_synthetic_rate_gradient_matches_analytic_and_central_difference():
    pytest.importorskip("torch")

    from ingot.domain.risk_objective import RiskAxis, RiskObjective
    from ingot.numerical.differentiate import differentiate_scalar
    from ingot.risk_factors.types import QuoteKey, RiskFactorDefinition, RiskFactorKey

    backend = NumericalBackend.torch("cpu")
    definitions = tuple(
        RiskFactorDefinition(
            RiskFactorKey("DISCOUNT_CURVE", "USD-OIS", {"pillar": tenor}),
            "log_discount", "log_discount", "USD", "discount_curve",
            QuoteKey(f"USD-OIS/{tenor}"),
        )
        for tenor in ("1Y", "2Y")
    )
    axis = RiskAxis(definitions)
    objective = RiskObjective("synthetic_npv", "currency_amount", "LGM",
                              "frozen_market", "pathwise", "USD")
    x0 = backend.array(0.91, requires_grad=True)
    x1 = backend.array(0.83, requires_grad=True)
    value = _synthetic_price(x0, x1)
    result = differentiate_scalar(value, (x0, x1), objective=objective,
                                  axis=axis, backend=backend)
    analytic = (100.0, 80.0 * 0.83)
    assert result.factor_keys == axis.keys
    assert result.axis_identity == axis.identity
    assert result.units == ("currency_amount/log_discount",
                            "currency_amount/log_discount")
    assert result.values == pytest.approx(analytic, rel=1e-12, abs=1e-12)
    assert result.values == pytest.approx(_synthetic_central_difference(), rel=1e-8, abs=1e-8)


def test_torch_disconnected_requested_factor_is_rejected():
    pytest.importorskip("torch")

    from ingot.domain.risk_objective import RiskAxis, RiskObjective
    from ingot.numerical.differentiate import (DisconnectedGradientError,
                                                differentiate_scalar)
    from ingot.risk_factors.types import QuoteKey, RiskFactorDefinition, RiskFactorKey

    backend = NumericalBackend.torch("cpu")
    definitions = tuple(
        RiskFactorDefinition(RiskFactorKey("DISCOUNT_CURVE", "X", {"pillar": pillar}),
                             "log_discount", "log_discount", None, "discount_curve",
                             QuoteKey(pillar))
        for pillar in ("1Y", "2Y")
    )
    axis = RiskAxis(definitions)
    objective = RiskObjective("npv", "currency_amount", "LGM",
                              "frozen_market", "pathwise")
    used = backend.array(0.9, requires_grad=True)
    unused = backend.array(0.8, requires_grad=True)
    with pytest.raises(DisconnectedGradientError, match="disconnected"):
        differentiate_scalar(used * 10.0, (used, unused), objective=objective,
                             axis=axis, backend=backend)


def test_torch_array_adapter_preserves_existing_autograd_graph():
    pytest.importorskip("torch")

    from ingot.domain.risk_objective import RiskAxis, RiskObjective
    from ingot.numerical.differentiate import differentiate_scalar
    from ingot.risk_factors.types import QuoteKey, RiskFactorDefinition, RiskFactorKey

    backend = NumericalBackend.torch("cpu")
    definition = RiskFactorDefinition(
        RiskFactorKey("DISCOUNT_CURVE", "GBP-SONIA", {"pillar": "1Y"}),
        "log_discount", "log_discount", "GBP", "discount_curve", QuoteKey("SONIA/1Y"),
    )
    axis = RiskAxis((definition,))
    objective = RiskObjective("synthetic_npv", "currency_amount", "LGM",
                              "frozen_market", "pathwise", "GBP")
    leaf = backend.array(0.95, requires_grad=True)
    existing_graph = leaf * 25.0
    value = backend.array(existing_graph)
    assert value is existing_graph
    result = differentiate_scalar(value, (leaf,), objective=objective,
                                  axis=axis, backend=backend)
    assert result.values == pytest.approx((25.0,))


def test_strict_numpy_dtype_finiteness_and_indices():
    backend = NumericalBackend.numpy()
    original = np.array([1., 2.], dtype=np.float64)
    assert backend.array(original) is original
    with pytest.raises(BackendContractError, match="float64"):
        backend.array(np.array([1.], dtype=np.float32))
    with pytest.raises(BackendContractError, match="finite"):
        backend.array([float("nan")])
    with pytest.raises(BackendContractError, match="bounds"):
        backend.gather(original, [-1])


def test_torch_finite_dtype_device_and_graph_preservation():
    torch = pytest.importorskip("torch")
    from ingot.numerical.backend import BackendUnavailableError
    backend = NumericalBackend.torch()
    x = backend.array(0.9, requires_grad=True)
    y = x * 2.0
    assert backend.array(y) is y
    v = backend.stack((x, y))
    assert v.grad_fn is not None
    with pytest.raises(BackendContractError, match="nested torch graphs"):
        backend.array([y])
    with pytest.raises(BackendContractError, match="torch graph"):
        NumericalBackend.numpy().array(y)
    with pytest.raises(BackendContractError, match="float64"):
        backend.array(torch.tensor([1.], dtype=torch.float32))
    with pytest.raises(BackendContractError, match="finite"):
        backend.array([float("inf")])
    if not torch.cuda.is_available():
        with pytest.raises(BackendUnavailableError, match="CUDA"):
            NumericalBackend.torch("cuda")


def test_zero_node_log_interpolation_respects_asof_exact_and_extrapolation():
    from ingot.numerical.log_discount import (
        ASOF_POINT, LogDiscountPoint, interpolate_discounts, log_discount_nodes,
    )
    backend = NumericalBackend.numpy()
    rates = backend.array((0.02, -0.01))
    logs = log_discount_nodes(rates, (1.0, 2.0), backend)
    points = (ASOF_POINT, LogDiscountPoint(1, 1, 0.0),
              LogDiscountPoint(1, 2, 0.5), LogDiscountPoint(1, 2, 2.0))
    values = interpolate_discounts(logs, points, backend)
    assert values == pytest.approx(np.exp([0.0, -0.02, 0.0, 0.06]), abs=1e-15)


def test_distinct_scalar_leaf_objects_must_not_alias_storage():
    pytest.importorskip("torch")
    from ingot.domain.risk_objective import RiskAxis, RiskObjective
    from ingot.numerical.differentiate import differentiate_scalar
    from ingot.risk_factors.types import BuiltNodeKey, RiskFactorDefinition, RiskFactorKey
    backend = NumericalBackend.torch("cpu")
    axis = RiskAxis(tuple(
        RiskFactorDefinition(RiskFactorKey("ZERO_RATE", "curve", {"pillar": pillar}),
                             "continuous_zero_rate", "decimal_rate", "USD", "built_curve_node",
                             BuiltNodeKey(f"curve/{pillar}"))
        for pillar in ("1Y", "2Y")))
    objective = RiskObjective("npv", "currency_amount", "deterministic_present_value",
                              "frozen_market", "pathwise", "USD")
    x = backend.array(0.03, requires_grad=True)
    alias = x.detach().requires_grad_()
    assert alias is not x and alias.is_leaf and alias.data_ptr() == x.data_ptr()
    with pytest.raises(BackendContractError, match="alias storage"):
        differentiate_scalar(x * 2 + alias * 3, (x, alias), objective=objective,
                             axis=axis, backend=backend)
