"""Resolve an explicit leading IR/FX marginal of a supported mixed ORE model."""
from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
from math import isfinite
from xml.etree import ElementTree as ET

import QuantLib as ql

from .cross_asset import OreSimulationModelInput, parse_ore_simulation_model


@dataclass(frozen=True, slots=True)
class RatesFxMarginal:
    """Original-source IR/FX configuration and full native Sobol factor order.

    Only the leading IR/FX states are simulated. The unchanged native Sobol
    dimension includes declared independent or correlated EQ/COM components;
    lower Cholesky's leading block does not depend on the trailing states.
    """
    model: OreSimulationModelInput
    full_factor_order: tuple[str, ...]
    ignored_inactive_correlations: tuple[tuple[str, str], ...]
    projected_xml_sha256: str

    @property
    def omitted_factors(self) -> tuple[str, ...]:
        return self.full_factor_order[len(self.model.cross_asset.factor_order):]


def resolve_rates_fx_marginal(raw: bytes) -> RatesFxMarginal:
    """Select IR/FX prefix without changing the raw input or RNG dimension.

    Pinned ORE CrossAssetModelBuilder orders IR, FX, INF, CR, EQ, COM, CrState;
    CrossAssetModel allocates exactly one Brownian and no auxiliary Brownian
    to EqBs and CommoditySchwartz. No active credit/inflation/credit-state
    model is supported here. CorrelationMatrixBuilder looks up pairs of
    active process factors only, so dormant credit template references do not
    add dimensions. Unknown references still fail closed.
    """
    marginal, _ = _project_rates_fx(ET.fromstring(raw), sha256(raw).hexdigest())
    return marginal


def _project_rates_fx(
    root: ET.Element, source_sha256: str, *, fixed_equity_name: str | None = None,
) -> tuple[RatesFxMarginal, tuple[tuple[float, ...], ...] | None]:
    """Project the IR/FX prefix, optionally validating one complete fixed EQ axis.

    The dedicated equity parser supplies the independently resolved component.
    This is not an option on the rates/FX-only public resolver: it must never
    silently marginalize an active correlated equity.
    """
    model = root.find("./CrossAssetModel")
    if model is None:
        raise ValueError("cross-asset model is required for marginal resolution")
    if ((model.findtext("Measure") or "LGM").strip() != "LGM"
            or (model.findtext("SalvagingAlgorithm") or "None").strip() != "None"):
        raise ValueError("rates/FX marginal requires unsalvaged exact LGM dynamics")
    if any(len(model.findall(f"./{name}")) > 1 for name in (
            "Equities", "Commodities", "CreditNames", "InflationIndices",
            "EquityModels", "CommodityModels", "CreditModels", "InflationIndexModels",
            "CreditStates", "InstantaneousCorrelations")):
        raise ValueError("mixed source repeats a model declaration group")
    for name in ("CreditNames", "InflationIndices", "InflationIndexModels", "CreditStates"):
        node = model.find(name)
        if node is not None and (len(node) or (node.text or "").strip()):
            raise ValueError(f"active {name} is outside the rates/FX marginal scope")
    credit_models = model.find("CreditModels")
    if credit_models is not None:
        # ORE resolves credit components only from declared active names.
        # Allow dormant LGM templates but not arbitrary unrecognised models.
        if any(node.tag != "LGM" for node in credit_models):
            raise ValueError("unsupported dormant credit template")

    extras: list[str] = []
    for group_name, element, config_group, config_type, prefix in (
        ("Equities", "Equity", "EquityModels", "CrossAssetLGM", "EQ"),
        ("Commodities", "Commodity", "CommodityModels", "CommoditySchwartz", "COM"),
    ):
        group = model.find(group_name)
        configs = model.find(config_group)
        names = [] if group is None else [(node.text or "").strip() for node in group]
        if (group is not None and any(node.tag != element for node in group)
                or any(not name for name in names) or len(names) != len(set(names))):
            raise ValueError(f"invalid ordered {group_name} declarations")
        cfgs = {} if configs is None else {
            node.get("name"): node for node in configs
        }
        if configs is not None and (len(cfgs) != len(configs)
                or any(node.tag != config_type or not node.get("name") for node in configs)):
            raise ValueError(f"unsupported {config_group} parametrization")
        if any(name not in cfgs and "default" not in cfgs for name in names):
            raise ValueError(f"active {group_name} declaration has no resolved model")
        extras.extend(f"{prefix}:{name}" for name in names)

    if fixed_equity_name is not None and extras != [f"EQ:{fixed_equity_name}"]:
        raise ValueError("fixed equity extension requires exactly one trailing equity factor")

    ccys = tuple((node.text or "").strip().upper()
                 for node in model.findall("./Currencies/Currency"))
    domestic = (model.findtext("./DomesticCcy") or "").strip().upper()
    prefix = tuple(f"IR:{ccy}" for ccy in ccys) + tuple(
        f"FX:{ccy}{domestic}" for ccy in ccys if ccy != domestic)
    full = prefix + tuple(extras)
    active = set(full)
    pairs = set()
    ignored = []
    corr = model.find("InstantaneousCorrelations")
    removed = []
    matrix = None
    if fixed_equity_name is not None:
        offsets = {factor: i for i, factor in enumerate(full)}
        matrix = ql.Matrix(len(full), len(full), 0.0)
        for i in range(len(full)):
            matrix[i][i] = 1.0
    if corr is not None:
        for node in tuple(corr):
            first, second = node.get("factor1", ""), node.get("factor2", "")
            pair = frozenset((first, second))
            source_value = (node.text or "").strip()
            value = float(source_value)
            if (node.tag != "Correlation" or not first or not second
                    or first == second or pair in pairs or not isfinite(value)
                    or abs(value) > 1 or (matrix is not None and (
                        len(node) or node.attrib.keys() != {"factor1", "factor2"}
                        or "_" in source_value or not source_value.isascii()))):
                raise ValueError("invalid mixed-model correlation")
            pairs.add(pair)
            if first not in active or second not in active:
                if matrix is not None:
                    raise ValueError("fixed equity correlation references an unknown or unoriented factor")
                missing = {first, second} - active
                if credit_models is None or any(
                        not token.startswith("CR:") or len(token) <= 3 for token in missing):
                    raise ValueError("unknown non-credit correlation factor")
                ignored.append((first, second))
                removed.append(node)
            elif first in extras or second in extras:
                if matrix is None and value != 0:
                    raise ValueError("nonzero trailing-factor correlations are not supported")
                removed.append(node)
            if matrix is not None:
                i, j = offsets[first], offsets[second]
                matrix[i][j] = matrix[j][i] = value

    full_correlation = None
    if matrix is not None:
        # Use native CrossAssetModel::checkCorrelationMatrix's Schur check,
        # without salvaging, on the original factor order before projection.
        decomposition = ql.SymmetricSchurDecomposition(matrix)
        if min(decomposition.eigenvalues()) < 0:
            raise ValueError("full fixed equity correlation matrix is not positive semidefinite")
        full_correlation = tuple(tuple(float(matrix[i][j]) for j in range(len(full)))
                                 for i in range(len(full)))
    if corr is not None:
        for node in removed:
            corr.remove(node)
    for name in ("Equities", "EquityModels", "Commodities", "CommodityModels",
                 "CreditNames", "CreditModels", "InflationIndices", "InflationIndexModels",
                 "CreditStates"):
        node = model.find(name)
        if node is not None:
            model.remove(node)
    allowed = {"DomesticCcy", "Currencies", "BootstrapTolerance", "Measure",
               "InterestRateModels", "ForeignExchangeModels",
               "InstantaneousCorrelations", "SalvagingAlgorithm", "Discretization"}
    if any(node.tag not in allowed for node in model):
        raise ValueError("unknown cross-asset model group in marginal source")
    for name, tag in (("InterestRateModels", "LGM"),
                      ("ForeignExchangeModels", "CrossCcyLGM")):
        group = model.find(name)
        if group is not None and any(node.tag != tag for node in group):
            raise ValueError("marginal requires one-factor LGM and FX parametrizations")
    projected = parse_ore_simulation_model(ET.tostring(root))
    if projected.cross_asset.factor_order != prefix:
        raise ValueError("marginal factors differ from source IR/FX order")
    # The model parameters are selected from this original source, not a
    # modified file: retain both the original and projected serialization hash.
    result_model = replace(projected, source_sha256=source_sha256,
        cross_asset=replace(projected.cross_asset, source_sha256=source_sha256))
    marginal = RatesFxMarginal(result_model, full, tuple(ignored), projected.source_sha256)
    return marginal, full_correlation
