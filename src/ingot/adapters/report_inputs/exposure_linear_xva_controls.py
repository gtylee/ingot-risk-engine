"""Source preflight for the bounded static rates/FX XVA report contract."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from pathlib import Path
from types import MappingProxyType
from typing import Mapping
from xml.etree import ElementTree as ET

from ingot.errors import UnsupportedInputError


FUNDING_FIELDS = ("FBA","FCA","FBAexOwnSP","FCAexOwnSP","FBAexAllSP","FCAexAllSP")
_ADJUSTMENT_FIELDS = {"CVA":("CVA",),"DVA":("DVA",),"FVA":FUNDING_FIELDS}


def allocation_controls(params: Mapping[str, str]) -> tuple[str, float]:
    """Resolve the represented ORE native allocation method and limit."""
    method = params.get("allocationMethod", "None") or "None"
    if method not in {"None", "Marginal"}:
        raise UnsupportedInputError("source XVA allocation method is unsupported")
    try:
        limit = float(params.get("marginalAllocationLimit", "1.0"))
    except (TypeError, ValueError) as exc:
        raise UnsupportedInputError("invalid source marginalAllocationLimit") from exc
    if method == "Marginal" and (not isfinite(limit) or limit <= 0):
        raise UnsupportedInputError("Marginal allocation requires a positive finite limit")
    if method == "Marginal" and params.get("calculationType", "Symmetric") != "Symmetric":
        raise UnsupportedInputError("Marginal allocation is supported for Symmetric XVA only")
    return method, limit


def read_allocation_controls(ore_xml: str | Path) -> tuple[str, float]:
    root = ET.parse(Path(ore_xml)).getroot()
    analytics = root.findall("./Analytics/Analytic[@type='xva']")
    if root.tag != "ORE" or len(analytics) != 1:
        raise UnsupportedInputError("source XVA allocation requires a single ordinary ORE analytic")
    nodes = analytics[0].findall("./Parameter")
    params = {node.get("name"): (node.text or "").strip() for node in nodes}
    if len(params) != len(nodes) or None in params:
        raise UnsupportedInputError("source XVA allocation parameters are ambiguous")
    return allocation_controls(params)


def _flag(params: Mapping[str,str], name: str, *, default=False) -> bool:
    if name not in params or not params[name].strip():
        return default
    token=params[name].strip().casefold()
    if token in {"y","yes","true","1"}:
        return True
    if token in {"n","no","false","0"}:
        return False
    raise UnsupportedInputError(f"invalid source XVA boolean {name}={params[name]!r}")


def use_double_precision_cubes(params: Mapping[str, str]) -> bool:
    """Read the native ordinary XVA storage control; default stays binary32."""
    return _flag(params, "useDoublePrecisionCubes")


def requests_double_precision_xva(ore_xml: str | Path) -> bool:
    """Detect an active request even when no ordinary linear route exists."""
    try:
        root = ET.parse(ore_xml).getroot()
    except (OSError, ET.ParseError):
        return False  # The normal source dispatch handles unreadable input.
    for xva in root.findall("./Analytics/Analytic[@type='xva']"):
        if (xva.findtext("./Parameter[@name='active']") or "").strip().upper() != "Y":
            continue
        values = xva.findall("./Parameter[@name='useDoublePrecisionCubes']")
        if len(values) > 1:
            raise UnsupportedInputError("ambiguous source useDoublePrecisionCubes control")
        if values and use_double_precision_cubes({"useDoublePrecisionCubes": values[0].text or ""}):
            return True
    return False


def _require_double_precision_simulation_scope(
    root: ET.Element, xva: Mapping[str, str],
) -> None:
    simulations = root.findall("./Analytics/Analytic[@type='simulation']")
    nodes = simulations[0].findall("./Parameter") if simulations else ()
    simulation = {node.get("name"): (node.text or "").strip() for node in nodes}
    if len(simulations) > 1 or len(nodes) != len(simulation) or None in simulation:
        raise UnsupportedInputError("useDoublePrecisionCubes requires unambiguous simulation parameters")

    # Native oreapp selects the exposure base from simulation, then Setup,
    # then NPV. Its XVA base is a separate setting. This route prices and
    # nets in a single base, which the source binding also checks against LGM.
    def configured_base(selector: str) -> str:
        values = root.findall(f"{selector}/Parameter[@name='baseCurrency']")
        if len(values) > 1:
            raise UnsupportedInputError("useDoublePrecisionCubes requires unambiguous source baseCurrency")
        return (values[0].text or "").strip() if values else ""

    npv_base = configured_base("./Analytics/Analytic[@type='npv']")
    pricing_base = configured_base("./Setup") or npv_base
    exposure_base = simulation.get("baseCurrency") or pricing_base
    expected_base = xva["baseCurrency"]
    if ((exposure_base or _flag(simulation, "active")) and exposure_base != expected_base):
        raise UnsupportedInputError(
            "useDoublePrecisionCubes requires simulation baseCurrency "
            f"{exposure_base or '<unset>'!r} to match XVA baseCurrency {expected_base!r}")
    # The native Pricing analytic uses the Setup/NPV base. The INGOT source
    # market is selected by the NPV analytic's base; both must be coherent.
    for role, base in (("native pricing", pricing_base), ("source NPV", npv_base)):
        if base and base != expected_base:
            raise UnsupportedInputError(
                f"useDoublePrecisionCubes requires {role} baseCurrency "
                f"{base!r} to match XVA baseCurrency {expected_base!r}")

    unsupported = [name for name in (
        "storeFlows", "storeExerciseValues", "storeSensis", "storeSurvivalProbabilities",
        "cubeNpvOverlay", "allowPartialScenarios", "amc",
    ) if _flag(simulation, name)]
    if simulation.get("storeCreditStateNPVs", "0") not in {"", "0"}:
        unsupported.append("storeCreditStateNPVs")
    if simulation.get("amcCg", "") not in {"", "Disabled"}:
        unsupported.append("amcCg")
    if simulation.get("scenarioFile"):
        unsupported.append("simulation scenarioFile")
    unsupported.extend(name for name in ("cptyCubeFile", "nettingSetCubeFile") if xva.get(name))
    if unsupported:
        raise UnsupportedInputError(
            "useDoublePrecisionCubes does not support requested controls: " + ", ".join(unsupported))


def requested_linear_adjustments(params: Mapping[str,str]) -> tuple[str,...]:
    """Resolve actual requests; names may additionally activate native fields."""
    return tuple(name.upper() for name in ("cva","dva","fva") if _flag(params,name))


def require_requested_adjustments_computed(requested, computed) -> None:
    """Only a complete set of native funding fields satisfies an FVA request."""
    requested,computed=tuple(requested),tuple(computed)
    if "CVA" not in requested or len(set(requested))!=len(requested):
        raise UnsupportedInputError("static XVA requires a unique requested CVA calculation")
    available=set(computed)
    missing=[name for name in requested if name not in _ADJUSTMENT_FIELDS
             or not set(_ADJUSTMENT_FIELDS[name])<=available]
    if missing:
        raise UnsupportedInputError("requested source XVA adjustments not computed: "+", ".join(missing))
    supported={"CVA","DVA",*FUNDING_FIELDS}
    if (len(available)!=len(computed) or available-supported
            or (available & set(FUNDING_FIELDS) and not set(FUNDING_FIELDS)<=available)):
        raise UnsupportedInputError("computed XVA adjustment fields differ from supported native contract")


@dataclass(frozen=True, slots=True)
class LinearXvaSourceControls:
    params: Mapping[str,str]
    csa_path: Path
    csa_digest: str
    csa_active_flags: Mapping[str,str]
    double_precision_cubes: bool


def read_linear_xva_source_controls(
    ore_xml: str | Path, *, allow_sensitivity_base: bool = False,
    allow_one_sided_funding: bool = False,
) -> LinearXvaSourceControls:
    """Reject unrepresented economics before model/credit computation.

    Pinned native ORE PostProcess can compute DVA/funding from names even
    when the reporting flags are off. Conversely MVA, KVA and DIM are
    separate economic calculations: a zero column is not coverage.
    """
    entrypoint=Path(ore_xml).resolve()
    root=ET.fromstring(entrypoint.read_bytes())
    if root.tag!="ORE":
        raise UnsupportedInputError("source linear XVA requires an ORE request")
    analytic=root.findall("./Analytics/Analytic[@type='xva']")
    if len(analytic)!=1:
        raise UnsupportedInputError("linear XVA requires a single selected analytic")
    nodes=analytic[0].findall("./Parameter")
    params={node.get("name"):(node.text or "").strip() for node in nodes}
    sensitivity_base = False
    if allow_sensitivity_base and params.get("active") == "N":
        sensitivity_analytics = root.findall("./Analytics/Analytic[@type='xvaSensitivity']")
        sensitivity_active = [item for item in sensitivity_analytics
                              if any(node.get("name") == "active" and
                                     (node.text or "").strip() == "Y"
                                     for node in item.findall("./Parameter"))]
        sensitivity_base = len(sensitivity_analytics) == 1 and len(sensitivity_active) == 1
    if (len(params)!=len(nodes) or None in params
            or (params.get("active") != "Y" and not sensitivity_base)
            or not params.get("baseCurrency") or params.get("cva")!="Y"
            or params.get("calculationType","Symmetric") not in {
                "Symmetric", "AsymmetricCVA", "AsymmetricDVA", "NoLag"}):
        raise UnsupportedInputError("unsupported source static credit analytic")
    allocation, _ = allocation_controls(params)
    double_precision_cubes = use_double_precision_cubes(params)
    if double_precision_cubes and (
            allow_sensitivity_base or params.get("calculationType", "Symmetric") != "Symmetric"
            or allocation != "None" or _flag(params, "cvaSensi")
            or any(_flag({"active": item.findtext("./Parameter[@name='active']", "")}, "active")
                   for item in root.findall("./Analytics/Analytic[@type='xvaSensitivity']"))):
        raise UnsupportedInputError(
            "useDoublePrecisionCubes supports ordinary Symmetric XVA only, without allocation or sensitivity")
    if double_precision_cubes:
        _require_double_precision_simulation_scope(root, params)
    # Native oreapp.cpp parses these independently. Reject active mechanisms
    # whose economic/report semantics are not represented by static credit.
    unsupported=tuple(name for name in (
        "mva","kva","dim","colva","collateralFloor","dynamicCredit",
        "creditMigration","flipViewXVA","exerciseNextBreak",
        "fullInitialCollateralisation","exposureProfilesUseCloseOutValues",
        "firstMporCollateralAdjustment","generateCorrelations","useXvaRunner",
    ) if _flag(params,name))
    if unsupported:
        raise UnsupportedInputError("unsupported active source XVA controls: "+", ".join(unsupported))
    calculation_type=params.get("calculationType","Symmetric")
    cash_flow_mode=params.get("mporCashFlowMode","None")
    if params.get("mporDays","0") not in {"","0"}:
        raise UnsupportedInputError("unsupported nonzero or nondefault source XVA MPOR control")
    if calculation_type == "NoLag":
        # In StickyDate, pinned ORE does not add MPOR cashflows to exposure;
        # an inactive XVA analytic can therefore omit the mode while
        # xvaSensitivity uses its internal XVA base. Keep explicit active
        # standalone requests constrained to the tested NonePay contract.
        implicit_sticky_base = (sensitivity_base and cash_flow_mode in {"", "None"})
        if cash_flow_mode != "NonePay" and not implicit_sticky_base:
            raise UnsupportedInputError("StickyDate NoLag XVA supports only mporCashFlowMode=NonePay")
    elif cash_flow_mode not in {"","None","BothPay"}:
        raise UnsupportedInputError("unsupported nonzero or nondefault source XVA MPOR control")
    if any(params.get(name) for name in (
        "deterministicInitialMarginFile","creditMigrationConfig",
        "correlationInputFile","timeAveragedNettedExposureOutputFile",
    )):
        raise UnsupportedInputError("unsupported source XVA margin/credit/output input")
    if params.get("collateralBalancesFile"):
        raise UnsupportedInputError("active source XVA opening collateral balances are unsupported")
    for name in ("exposureProfiles","exposureProfilesByTrade","writeIndividualExposureReports"):
        if not _flag(params,name,default=True):
            raise UnsupportedInputError(f"unsupported disabled static exposure report control {name}")
    # Named curves drive the native calculations independently of flags.
    if _flag(params,"dva") and not params.get("dvaName"):
        raise UnsupportedInputError("requested DVA requires a selected own-credit dvaName")
    borrow,lend=params.get("fvaBorrowingCurve"),params.get("fvaLendingCurve")
    if ((bool(borrow) != bool(lend) and not allow_one_sided_funding)
            or (_flag(params,"fva") and not (borrow or lend))):
        message = ("requested FVA requires at least one configured funding curve "
                   "(both lending and borrowing names are required outside inactive "
                   "Symmetric ordinary IRS/FXF)"
                   if allow_one_sided_funding and not (borrow or lend)
                   else "requested FVA requires both configured lending and borrowing curves")
        raise UnsupportedInputError(message)
    for item in root.findall("./Analytics/Analytic[@type='initialMargin']"):
        fields=item.findall("./Parameter[@name='active']")
        if len(fields)!=1 or _flag({"initialMargin":fields[0].text or ""},"initialMargin"):
            raise UnsupportedInputError("active or ambiguous initialMargin analytic is unsupported")

    csa_name=params.get("csaFile","")
    if not csa_name or Path(csa_name).name!=csa_name:
        raise UnsupportedInputError("linear XVA requires selected local CSA file")
    path=entrypoint.parent/csa_name
    if path.is_symlink() or not path.is_file():
        raise UnsupportedInputError("selected CSA file must be a regular file")
    raw=path.read_bytes()
    csa={}
    netting_root=ET.fromstring(raw)
    if netting_root.tag!="NettingSetDefinitions":
        raise UnsupportedInputError("source netting definitions root is unsupported")
    for node in netting_root.findall("./NettingSet"):
        net=(node.findtext("./NettingSetId") or "").strip()
        if not net or net in csa:
            raise UnsupportedInputError("invalid source netting definitions")
        csa[net]=(node.findtext("./ActiveCSAFlag") or "").strip().lower()
        # Explicit margin application requires a represented IM ledger,
        # even if this bounded route otherwise handles only inactive CSA.
        margin=node.findall("./CSADetails/ApplyInitialMargin")
        if (len(margin)>1 or any(item.attrib or len(item) for item in margin)
                or (margin and _flag({"ApplyInitialMargin":margin[0].text or ""},"ApplyInitialMargin"))):
            raise UnsupportedInputError(f"unsupported source ApplyInitialMargin for netting set {net}")
    if params.get("mporCashFlowMode") == "BothPay" and "true" not in csa.values():
        raise UnsupportedInputError("nondefault source XVA MPOR control requires active CSA")
    return LinearXvaSourceControls(
        MappingProxyType(params), path, sha256(raw).hexdigest(), MappingProxyType(csa), double_precision_cubes)
