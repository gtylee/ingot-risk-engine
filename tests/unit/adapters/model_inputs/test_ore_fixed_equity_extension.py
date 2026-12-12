from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from ingot.adapters.model_inputs.ore_fixed_equity_extension import resolve_fixed_equity_extension
from ingot.adapters.model_inputs.rates_fx_marginal import resolve_rates_fx_marginal


FIXTURE = Path(__file__).resolve().parents[4] / "tests/fixtures/ore_equity_mixed_xva"
PLUS = (FIXTURE / "Input/simulation.xml").read_bytes()
MINUS = (FIXTURE / "minus/simulation.xml").read_bytes()


def _model(raw=PLUS):
    root = ET.fromstring(raw)
    return root, root.find("CrossAssetModel")


def test_source_bound_frozen_arms_preserve_full_native_order_and_projection_identity():
    plus, minus = map(resolve_fixed_equity_extension, (PLUS, MINUS))
    assert plus.factor_order == minus.factor_order == ("IR:EUR", "IR:USD", "FX:USDEUR", "EQ:ACME")
    assert plus.projection.projected_xml_sha256 == minus.projection.projected_xml_sha256
    for result, raw, rho in ((plus, PLUS, .55), (minus, MINUS, -.55)):
        assert (result.name, result.currency, result.sigma) == ("ACME", "USD", .23)
        assert result.projection.model.source_sha256 == sha256(raw).hexdigest()
        assert result.projection.model.cross_asset.source_sha256 == sha256(raw).hexdigest()
        correlation = np.array(result.correlation)
        np.testing.assert_array_equal(correlation, (
            (1., .20, 0., .10), (.20, 1., -.12, .15),
            (0., -.12, 1., rho), (.10, .15, rho, 1.),
        ))
        np.testing.assert_array_equal(
            np.array(result.projection.model.cross_asset.correlation), correlation[:3, :3])
        assert result.projection.omitted_factors == ("EQ:ACME",)
        assert result.projection.ignored_inactive_correlations == ()
        with pytest.raises(ValueError, match="nonzero trailing-factor"):
            resolve_rates_fx_marginal(raw)


def test_zero_cross_correlations_preserve_existing_marginal_and_default_to_zero():
    root, model = _model()
    original = model.find("InstantaneousCorrelations")
    for node in tuple(original):
        if "EQ:ACME" in node.attrib.values():
            original.remove(node)
    raw = ET.tostring(root)
    result = resolve_fixed_equity_extension(raw)
    assert result.projection == resolve_rates_fx_marginal(raw)
    assert result.correlation[-1] == (0., 0., 0., 1.)


def test_order_comes_from_source_not_lexical_currency_or_correlation_order():
    root, model = _model()
    currencies = model.find("Currencies")
    cad = ET.Element("Currency")
    cad.text = "CAD"
    currencies.insert(1, cad)
    rates = model.find("InterestRateModels")
    rate = deepcopy(rates[0])
    rate.set("ccy", "CAD")
    rates.append(rate)
    fxs = model.find("ForeignExchangeModels")
    fx = deepcopy(fxs[0])
    fx.set("foreignCcy", "CAD")
    fxs.append(fx)
    model.find("Equities/Equity").text = "NEW.EQ"
    equity = model.find("EquityModels/CrossAssetLGM")
    equity.set("name", "NEW.EQ")
    equity.find("Currency").text = "EUR"
    correlations = model.find("InstantaneousCorrelations")
    for node in correlations:
        for key, value in node.attrib.items():
            if value == "EQ:ACME":
                node.set(key, "EQ:NEW.EQ")
    correlations[:] = reversed(list(correlations))
    ET.SubElement(correlations, "Correlation", factor1="EQ:NEW.EQ",
                  factor2="FX:CADEUR").text = "-0.25"
    result = resolve_fixed_equity_extension(ET.tostring(root))
    assert result.factor_order == ("IR:EUR", "IR:CAD", "IR:USD", "FX:CADEUR",
                                   "FX:USDEUR", "EQ:NEW.EQ")
    assert (result.name, result.currency) == ("NEW.EQ", "EUR")
    assert result.correlation[-1] == (.1, 0., .15, -.25, .55, 1.)


@pytest.mark.parametrize(("path", "value", "message"), [
    ("EquityModels/CrossAssetLGM/Currency", "JPY", "explicitly modelled"),
    ("EquityModels/CrossAssetLGM/CalibrationType", "Bootstrap", "no equity calibration"),
    ("EquityModels/CrossAssetLGM/Sigma/Calibrate", "Y", "no equity calibration"),
    ("EquityModels/CrossAssetLGM/CalibrationOptions/Expiries", "1Y", "no equity calibration"),
    ("EquityModels/CrossAssetLGM/Sigma/ParamType", "Piecewise", "constant sigma"),
    ("EquityModels/CrossAssetLGM/Sigma/TimeGrid", "2", "empty time grid"),
    ("EquityModels/CrossAssetLGM/Sigma/InitialValue", "", "single finite positive"),
    ("EquityModels/CrossAssetLGM/Sigma/InitialValue", "-0.2", "single finite positive"),
    ("EquityModels/CrossAssetLGM/Sigma/InitialValue", "0", "single finite positive"),
    ("EquityModels/CrossAssetLGM/Sigma/InitialValue", "nan", "single finite positive"),
    ("EquityModels/CrossAssetLGM/Sigma/InitialValue", "inf", "single finite positive"),
    ("EquityModels/CrossAssetLGM/Sigma/InitialValue", "0.2,0.3", "single finite positive"),
    ("EquityModels/CrossAssetLGM/Sigma/InitialValue", "0.2_3", "single finite positive"),
    ("InterestRateModels/LGM/Volatility/Calibrate", "Y", "inactive IR and FX"),
    ("InterestRateModels/LGM/Reversion/Calibrate", "Y", "inactive IR and FX"),
    ("ForeignExchangeModels/CrossCcyLGM/Sigma/Calibrate", "Y", "inactive IR and FX"),
])
def test_unsupported_equity_and_active_calibration_fail_closed(path, value, message):
    root, model = _model()
    model.find(path).text = value
    with pytest.raises(ValueError, match=message):
        resolve_fixed_equity_extension(ET.tostring(root))


@pytest.mark.parametrize(("group", "child"), [
    ("Commodities", "Commodity"),
    ("CreditNames", "CreditName"),
    ("CreditModels", "LGM"),
    ("InflationIndices", "InflationIndex"),
    ("InflationIndexModels", "DodgyModel"),
])
def test_other_active_or_dormant_factor_groups_are_not_projected_away(group, child):
    root, model = _model()
    ET.SubElement(ET.SubElement(model, group), child).text = "OTHER"
    with pytest.raises(ValueError, match="other factors or templates"):
        resolve_fixed_equity_extension(ET.tostring(root))


def test_duplicate_equity_groups_and_default_component_are_rejected():
    root, model = _model()
    model.append(deepcopy(model.find("EquityModels")))
    with pytest.raises(ValueError, match="repeats"):
        resolve_fixed_equity_extension(ET.tostring(root))

    root, model = _model()
    model.find("EquityModels/CrossAssetLGM").set("name", "default")
    with pytest.raises(ValueError, match="explicit matching equity model"):
        resolve_fixed_equity_extension(ET.tostring(root))

    root, model = _model()
    ET.SubElement(model.find("Equities"), "Equity").text = "OTHER"
    with pytest.raises(ValueError, match="exactly one named equity"):
        resolve_fixed_equity_extension(ET.tostring(root))


@pytest.mark.parametrize(("first", "second", "value", "message"), [
    ("EQ:ACME", "FX:USDEUR", "0.5", "invalid mixed-model correlation"),
    ("EQ:ACME", "EQ:ACME", "1", "invalid mixed-model correlation"),
    ("EQ:ACME", "EQ:UNKNOWN", "0", "unknown or unoriented"),
    ("EQ:ACME", "FX:EURUSD", "0", "unknown or unoriented"),
    ("EQ:ACME", "CR:DECLARED", "0", "unknown or unoriented"),
    ("IR:EUR", "FX:USDEUR", "1.1", "invalid mixed-model correlation"),
    ("IR:EUR", "FX:USDEUR", "nan", "invalid mixed-model correlation"),
    ("IR:EUR", "FX:USDEUR", "0.2_3", "invalid mixed-model correlation"),
])
def test_repeated_or_noncanonical_correlation_pairs_fail_closed(first, second, value, message):
    root, model = _model()
    ET.SubElement(model.find("InstantaneousCorrelations"), "Correlation",
                  factor1=first, factor2=second).text = value
    with pytest.raises(ValueError, match=message):
        resolve_fixed_equity_extension(ET.tostring(root))


def test_indefinite_full_correlation_does_not_get_hidden_by_valid_rates_fx_prefix():
    root, model = _model()
    node = model.find("InstantaneousCorrelations/Correlation[@factor1='FX:USDEUR']")
    node.text = "1"
    with pytest.raises(ValueError, match="full fixed equity correlation matrix is not positive semidefinite"):
        resolve_fixed_equity_extension(ET.tostring(root))

    # The leading matrix is still valid and exactly the original prefix.
    model.find("InstantaneousCorrelations").remove(node)
    result = resolve_fixed_equity_extension(ET.tostring(root))
    assert result.projection.model.cross_asset.correlation == (
        (1., .20, 0.), (.20, 1., -.12), (0., -.12, 1.),
    )


def test_euler_source_is_not_silently_projected_as_exact():
    root, _ = _model()
    root.find("Parameters/Discretization").text = "Euler"
    with pytest.raises(ValueError, match="Exact Simple scenarios"):
        resolve_fixed_equity_extension(ET.tostring(root))
