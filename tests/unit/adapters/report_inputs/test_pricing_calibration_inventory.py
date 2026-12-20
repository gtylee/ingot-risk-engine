from types import SimpleNamespace

import pytest

from ingot.adapters.report_inputs.pricing_calibration_inventory import completed_pricing_curve_roots


def _assembly(*, configuration="pricing-ccy", malicious_identity=False):
    primary, index_only, dormant = object(), object(), object()
    mappings = {
        "DiscountingCurves": SimpleNamespace(values={"JPY": "Yield/JPY/reused", "USD": "Yield/USD/dormant"}),
        "IndexForwardingCurves": SimpleNamespace(values={
            "JPY-TONAR": "Yield/JPY/reused", "JPY-LIBOR-6M": "Yield/JPY/term"}),
    }
    role = SimpleNamespace(
        selector=SimpleNamespace(objects=mappings, selected_configuration=configuration,
                                 requested_configuration="pricing-ccy"),
        discount_curves={"JPY": dormant if malicious_identity else primary},
        index_curves={"JPY-TONAR": primary, "JPY-LIBOR-6M": index_only},
    )
    return SimpleNamespace(
        roles={"pricing": role},
        available_curves={"Yield/JPY/reused": primary, "Yield/JPY/term": index_only,
                          "Yield/USD/dormant": dormant},
        source_sha256={"marketConfigFile": "a" * 64},
    )


def _artifacts(status="COMPLETE"):
    return ({"name": "npv", "analytic": "npv", "status": status},)


def test_completed_pricing_inventory_ignores_eager_curves_and_keeps_role_aliases():
    ev = completed_pricing_curve_roots(_assembly(), artifacts=_artifacts())
    assert ev.references == ("Yield/JPY/reused", "Yield/JPY/term")
    assert ev.metadata()["bindings"] == (
        ("DiscountingCurves", "JPY", "Yield/JPY/reused"),
        ("IndexForwardingCurves", "JPY-LIBOR-6M", "Yield/JPY/term"),
        ("IndexForwardingCurves", "JPY-TONAR", "Yield/JPY/reused"),
    )
    assert ev.market_config_sha256 == "a" * 64


@pytest.mark.parametrize(("status", "kw"), [
    ("UNSUPPORTED", {}), ("COMPLETE", {"configuration": "fallback"}),
    ("COMPLETE", {"malicious_identity": True}),
])
def test_pricing_inventory_requires_completed_source_bound_roots(status, kw):
    assert completed_pricing_curve_roots(_assembly(**kw), artifacts=_artifacts(status)) is None
