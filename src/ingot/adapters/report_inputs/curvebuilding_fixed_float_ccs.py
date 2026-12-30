"""Source-built deterministic reports for fixed/float CCS curve-building runs."""
from __future__ import annotations

from datetime import date
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree as ET

from ingot.adapters.ore_run_paths import OreRunPaths
import QuantLib as ql

from ingot.adapters.market_inputs.curvebuilding_raw_secondary_config import read_quotes
from ingot.adapters.ore_swap_portfolio import parse_global_fixings
from ingot.adapters.product_inputs.ore_ccs import compile_exposure_ccs
from ingot.adapters.report_inputs.curvebuilding_candidates import _verified_candidates
from ingot.adapters.report_inputs.curvebuilding_source_contracts import (
    _curve_nodes, _selected_columns,
)
from ingot.adapters.report_inputs.exposure_ccs_ledger import bind_ccs_report_ledger
from ingot.adapters.report_inputs.exposure_ccs_partition_ordinary import ccs_npv_rows
from ingot.adapters.scenario_inputs.exposure_ccs_diagnostic import (
    CCSValuedFlow, ExposureCCSDiagnostic, _rate,
)
from ingot.adapters.report_inputs.ore_request import read_ore_report_request
from ingot.market.fx import fx_spot_conversion_path_factor
from ingot.ore_definitions.curves import CurvesRequest, _grid, UnsupportedCurvesReport
from ingot.reports.curves import CurveReportColumn, CurveReportValues, render_curves_csv
from ingot.reports.ore_cashflow import OreCashflowNumberFormat, render_ore_cashflow_report
from ingot.reports.ore_npv import OreNpvNumberFormat, render_ore_npv_report


def _parameters(node: ET.Element, label: str) -> dict[str, str]:
    values = {}
    for child in node.findall("./Parameter"):
        name = (child.get("name") or "").strip()
        if not name or name in values or child.attrib != {"name": name} or list(child):
            raise UnsupportedCurvesReport(f"{label} has invalid or duplicate parameters")
        values[name] = (child.text or "").strip()
    if any(child.tag != "Parameter" for child in node):
        raise UnsupportedCurvesReport(f"{label} contains unsupported fields")
    return values


def supports_fixed_float_ccs_report(source: Path, root: ET.Element,
                                    analytics: set[str], products: set[str], *,
                                    paths: OreRunPaths | None = None) -> bool:
    """Select only raw cross-currency Swap cases with active deterministic reports."""
    if analytics != {"npv", "cashflow", "curves"} or products != {"swap"}:
        return False
    try:
        setup = root.find("./Setup")
        if setup is None:
            return False
        values = _parameters(setup, "ORE Setup")
        portfolio_path = Path(values["portfolioFile"])
        input_dir = (paths or OreRunPaths.bind(source, root)).input_dir
        if not portfolio_path.is_absolute():
            portfolio_path = input_dir / portfolio_path
        portfolio = ET.parse(portfolio_path).getroot()
        if not any(len({(leg.findtext("Currency") or "").strip().upper()
                        for leg in trade.findall("./SwapData/LegData")}) > 1
                   for trade in portfolio.findall("./Trade")):
            return False
        market_path = Path(values["marketConfigFile"])
        curve_path = Path(values["curveConfigFile"])
        if not market_path.is_absolute():
            market_path = input_dir / market_path
        if not curve_path.is_absolute():
            curve_path = input_dir / curve_path
        market_root = ET.parse(market_path).getroot()
        curves_root = ET.parse(curve_path).getroot()
        config_id = next(((item.text or "").strip() for item in root.findall(
            "./Markets/Parameter") if item.get("name") == "pricing"), "default")
        config = next((item for item in market_root.findall("./Configuration")
                       if item.get("id", "default") == config_id), None)
        selected_refs = set()
        if config is None and config_id != "default":
            return False
        if config is not None:
            for section in ("DiscountingCurvesId", "IndexForwardingCurvesId"):
                section_id = (config.findtext(section) or "").strip() or "default"
                mappings = market_root.find(f"./{'DiscountingCurves' if section.startswith('Discount') else 'IndexForwardingCurves'}[@id='{section_id}']")
                if mappings is not None:
                    selected_refs.update((child.text or "").strip() for child in mappings)
        else:
            for section in ("DiscountingCurves", "IndexForwardingCurves"):
                mappings = market_root.find(f"./{section}[@id='default']")
                if mappings is not None:
                    selected_refs.update((child.text or "").strip() for child in mappings)
        selected_ids = {item.rsplit("/", 1)[-1] for item in selected_refs
                        if item.startswith("Yield/")}
        return any((node.findtext("./CurveId") or "").strip() in selected_ids
                   and any((segment.findtext("./Type") or "").strip()
                           == "Cross Currency Fix Float Swap"
                           for segment in node.findall("./Segments/CrossCurrency"))
                   for node in curves_root.findall("./YieldCurves/YieldCurve"))
    except (OSError, ET.ParseError, KeyError, ValueError):
        return False


def _raw_path(input_dir: Path, params: dict[str, str], key: str) -> Path:
    value = params.get(key)
    if not value:
        raise UnsupportedCurvesReport(f"ORE Setup {key} is missing")
    path = input_dir / value
    if path.is_symlink() or not path.is_file():
        raise UnsupportedCurvesReport(f"raw {key} must be a regular source file")
    return path.resolve()


def _curves_request(raw: bytes) -> CurvesRequest:
    root = ET.fromstring(raw)
    nodes = root.findall("./Analytics/Analytic[@type='curves']")
    if len(nodes) != 1:
        raise UnsupportedCurvesReport("exactly one active curves analytic is required")
    params = _parameters(nodes[0], "curves analytic")
    flags = {"true": "Y", "yes": "Y", "1": "Y", "y": "Y",
             "false": "N", "no": "N", "0": "N", "n": "N"}
    token = params.get("outputTodaysMarketCalibration", "Y").strip().casefold()
    if token not in flags:
        raise UnsupportedCurvesReport("invalid outputTodaysMarketCalibration flag")
    params["outputTodaysMarketCalibration"] = flags[token]
    return CurvesRequest.from_parameters(params)


def _source_prices(book, *, asof: date, base: str, role, curves, fixings,
                   market_data: bytes, source_hashes: dict[str, str]):
    discount_refs = role.objects["DiscountingCurves"].values
    projection_refs = role.objects["IndexForwardingCurves"].values
    required_ccys = {currency for trade in book.contracts for currency in trade.currencies}
    discounts = {}
    for currency in required_ccys:
        reference = discount_refs.get(currency)
        if not reference or reference not in curves:
            raise UnsupportedCurvesReport(f"selected {currency} discount curve was not built")
        discounts[currency] = curves[reference]
    indices = {coupon.index for trade in book.contracts for coupon in trade.coupons
               if coupon.index}
    forwards = {}
    for index in indices:
        reference = projection_refs.get(index)
        if not reference or reference not in curves:
            raise UnsupportedCurvesReport(f"selected {index} projection curve was not built")
        forwards[index] = curves[reference]

    spot_ids = {}
    for pair, reference in role.objects["FxSpots"].values.items():
        parts = reference.split("/")
        if len(parts) != 3 or parts[0] != "FX" or pair != parts[1] + parts[2]:
            raise UnsupportedCurvesReport("selected FX spot role is malformed")
        spot_ids[pair] = f"FX/RATE/{parts[1]}/{parts[2]}"
    spot_values = read_quotes(market_data, set(spot_ids.values()), asof)
    spots = {(pair[:3], pair[3:]): spot_values[key] for pair, key in spot_ids.items()}
    fx = {currency: (1.0 if currency == base else
                     fx_spot_conversion_path_factor(spots, currency, base))
          for currency in required_ccys}

    flows = []
    totals = {}
    previous_date = ql.Settings.instance().evaluationDate
    previous_coupon_mode = ql.IborCoupon.usingAtParCoupons()
    ql.Settings.instance().evaluationDate = ql.Date.from_date(asof)
    ql.IborCoupon.createAtParCoupons()
    residuals = []
    try:
        for trade in book.contracts:
            for coupon in trade.coupons:
                if coupon.payment_date <= asof:
                    continue
                if coupon.reset_notional is not None or coupon.fixed_notional is None:
                    raise UnsupportedCurvesReport("FX-reset CCS notionals are outside this route")
                report_fixing = None
                if coupon.index is None:
                    rate = coupon.fixed_rate
                else:
                    rate, residual, report_fixing = _rate(
                        coupon.index, coupon.fixing_date, coupon.accrual_start,
                        coupon.accrual_end, asof, forwards[coupon.index], fixings)
                    residuals.append(residual)
                    rate += coupon.spread
                signed = (-1.0 if coupon.payer else 1.0) * coupon.fixed_notional * coupon.accrual * rate
                df = float(discounts[coupon.currency].discount(
                    ql.Date.from_date(coupon.payment_date), True))
                local_fx = fx[coupon.currency]
                flows.append(CCSValuedFlow(
                    trade.trade_id, f"{trade.trade_id}:{coupon.leg_no}:{coupon.number}:coupon",
                    "coupon", coupon.payment_date, coupon.currency, signed, df, local_fx,
                    signed * df * local_fx, coupon.fixing_date, rate, None, report_fixing))
            for event in trade.principal_events:
                if event.payment_date <= asof:
                    continue
                if event.reset_notional is not None:
                    raise UnsupportedCurvesReport("FX-reset principal exchanges are outside this route")
                signed = event.signed_amount()
                df = float(discounts[event.currency].discount(
                    ql.Date.from_date(event.payment_date), True))
                local_fx = fx[event.currency]
                flows.append(CCSValuedFlow(
                    trade.trade_id, event.event_id, "principal", event.payment_date,
                    event.currency, signed, df, local_fx, signed * df * local_fx))
            totals[trade.trade_id] = sum(flow.present_value_base for flow in flows
                                         if flow.trade_id == trade.trade_id)
    finally:
        ql.Settings.instance().evaluationDate = previous_date
        (ql.IborCoupon.createAtParCoupons if previous_coupon_mode
         else ql.IborCoupon.createIndexedCoupons)()
    if not flows:
        raise UnsupportedCurvesReport("selected CCS portfolio has no future cashflows")
    diagnostic = ExposureCCSDiagnostic(tuple(flows), totals, {
        "oreXml": source_hashes["oreXml"],
        "portfolioFile": book.source_sha256,
        "conventionsFile": book.fx_convention_sha256,
    }, max(residuals, default=0.0), base, (), "source-bound fixed-float CCS deterministic reports")
    return diagnostic


def build_fixed_float_ccs_reports(source: Path, bundle):
    """Build raw source NPV, cashflow, curve, and calibration reports."""
    entrypoint = Path(source).resolve()
    raw = entrypoint.read_bytes()
    root = ET.fromstring(raw)
    setup = root.find("./Setup")
    markets = root.find("./Markets")
    if setup is None or markets is None:
        raise UnsupportedCurvesReport("ORE Setup and Markets are required")
    params = _parameters(setup, "ORE Setup")
    market_selectors = _parameters(markets, "ORE Markets")
    if params.get("implyTodaysFixings", "N").upper() not in {"N", "NO", "FALSE", "0"}:
        raise UnsupportedCurvesReport("implyTodaysFixings=Y is unsupported")
    case_root = (entrypoint.parent.parent if entrypoint.parent.name.casefold() == "input"
                 else entrypoint.parent)
    input_dir = Path(params.get("inputPath") or "Input")
    if not input_dir.is_absolute():
        input_dir = case_root / input_dir
    if input_dir.is_symlink() or not input_dir.is_dir():
        raise UnsupportedCurvesReport("ORE inputPath must resolve to a regular directory")
    input_dir = input_dir.resolve()
    config_path = _raw_path(input_dir, params, "curveConfigFile")
    conventions_path = _raw_path(input_dir, params, "conventionsFile")
    market_path = _raw_path(input_dir, params, "marketDataFile")
    market_config_path = _raw_path(input_dir, params, "marketConfigFile")
    portfolio_path = _raw_path(input_dir, params, "portfolioFile")
    fixings_path = _raw_path(input_dir, params, "fixingDataFile")
    curves_request = _curves_request(raw)
    request = read_ore_report_request(root)
    active = request.active_by_name
    if not {"npv", "cashflow", "curves"} <= set(active):
        raise UnsupportedCurvesReport("NPV, cashflow, and curves analytics must all be active")
    if (active["npv"].parameter("additionalResults", "N") or "N").upper() == "Y":
        raise UnsupportedCurvesReport("NPV additionalResults are outside this deterministic route")

    asof = date.fromisoformat(params["asofDate"])
    pricing_config = market_selectors.get("pricing", "default")
    if pricing_config != curves_request.configuration:
        raise UnsupportedCurvesReport(
            "pricing and curves analytics must select the same market configuration")
    role, selected = _selected_columns(
        market_config_path, market_config_path.read_bytes(), pricing_config)
    if any(kind not in {"discount", "yield", "index"} for kind, _, _ in selected):
        raise UnsupportedCurvesReport("selected market includes unsupported non-rate curve objects")
    baseline_config = market_path.parent / "curveconfig.xml"
    if baseline_config.is_symlink() or not baseline_config.is_file():
        raise UnsupportedCurvesReport("verified shared curveconfig.xml is unavailable")
    actual_config = _curve_nodes(config_path.read_bytes())
    baseline = _curve_nodes(baseline_config.read_bytes())
    candidates, blockers, extra_hashes, residuals = _verified_candidates(
        selected, actual_config, baseline, baseline_config, conventions_path,
        market_path, market_config_path, role, asof, config_path, fixings_path)
    missing = {reference: blockers.get(reference, "source curve was not built")
               for _, _, reference in selected if reference not in candidates}
    if missing:
        raise UnsupportedCurvesReport("selected curve dependencies failed: " + "; ".join(
            f"{reference}: {reason}" for reference, reason in sorted(missing.items())))

    market_hash = sha256(market_path.read_bytes()).hexdigest()
    hashes = {
        "oreXml": sha256(raw).hexdigest(),
        "curveConfigFile": sha256(config_path.read_bytes()).hexdigest(),
        "conventionsFile": sha256(conventions_path.read_bytes()).hexdigest(),
        "marketDataFile": market_hash,
        "marketConfigFile": sha256(market_config_path.read_bytes()).hexdigest(),
        "portfolioFile": sha256(portfolio_path.read_bytes()).hexdigest(),
        "fixingDataFile": sha256(fixings_path.read_bytes()).hexdigest(),
        "verifiedBuilderCurveConfigFile": sha256(baseline_config.read_bytes()).hexdigest(),
    }
    book = compile_exposure_ccs(portfolio_path.read_bytes(), conventions_path.read_bytes())
    if any(coupon.reset_notional for trade in book.contracts for coupon in trade.coupons):
        raise UnsupportedCurvesReport("FX-reset CCS trades are outside this route")
    diagnostic = _source_prices(
        book, asof=asof, base=request.base_currency, role=role,
        curves=candidates, fixings=parse_global_fixings(fixings_path.read_text(encoding="utf-8")),
        market_data=market_path.read_bytes(), source_hashes=hashes)
    flow_by_trade, cashflows = bind_ccs_report_ledger(
        diagnostic, book, portfolio_path.read_bytes(), asof, request.base_currency)
    npv_rows = ccs_npv_rows(SimpleNamespace(asof=asof, report_request=request),
                            book, diagnostic)
    reports = {
        active["npv"].output_file("npv.csv"): render_ore_npv_report(
            npv_rows, number_format=OreNpvNumberFormat.SOURCE_FIXED),
        active["cashflow"].output_file("flows.csv"): render_ore_cashflow_report(
            cashflows, number_format=OreCashflowNumberFormat.SOURCE_FIXED),
    }

    grid = _grid(asof, curves_request)
    columns = []
    for kind, name, reference in selected:
        curve = candidates[reference]
        values = tuple(float(curve.discount(ql.Date.from_date(day), True))
                       for _, day in grid)
        columns.append(CurveReportColumn(name, values))
    reports[curves_request.output_file_name] = render_curves_csv(
        CurveReportValues(grid, tuple(columns)))

    artifacts = [
        {"name": "npv", "analytic": "npv", "requested": True, "status": "COMPLETE",
         "output_files": (active["npv"].output_file("npv.csv"),),
         "row_count": len(npv_rows), "blockers": (), "source_sha256": hashes},
        {"name": "cashflow", "analytic": "cashflow", "requested": True, "status": "COMPLETE",
         "output_files": (active["cashflow"].output_file("flows.csv"),),
         "row_count": len(cashflows), "blockers": (), "source_sha256": hashes},
        {"name": "curves", "analytic": "curves", "requested": True, "status": "COMPLETE",
         "output_files": (curves_request.output_file_name,), "row_count": len(grid),
         "blockers": (), "source_sha256": hashes, "helper_quote_residuals": residuals},
    ]
    if curves_request.output_todays_market_calibration:
        try:
            from ingot.adapters.report_inputs.source_calibration_reports import (
                build_requested_source_calibration_reports,
            )
            if curves_request.configuration != "default":
                raise UnsupportedCurvesReport(
                    "market calibration companion supports only default configuration")
            calibration = build_requested_source_calibration_reports(entrypoint)
            if calibration is None:
                raise UnsupportedCurvesReport("requested market calibration reports were not constructed")
        except (OSError, ValueError, RuntimeError, ArithmeticError, KeyError) as exc:
            artifacts.append({
                "name": "market_calibration", "analytic": "curves", "requested": True,
                "status": "UNSUPPORTED", "output_files": (), "row_count": None,
                "blockers": (str(exc),),
            })
        else:
            reports.update(calibration.files)
            complete = calibration.complete
            artifacts.append({
                "name": "market_calibration", "analytic": "curves", "requested": True,
                "status": "COMPLETE" if complete else "PARTIAL",
                "output_files": tuple(calibration.files),
                "row_count": sum(len(value.splitlines()) - 1 for value in calibration.files.values()),
                "blockers": () if complete else ("selected calibration families have partial coverage",),
                "coverage": calibration.coverage, "excluded_families": calibration.excluded_families,
            })
    return bundle("curvebuilding_fixed_float_ccs", entrypoint,
                  tuple(active), reports, all(row["status"] == "COMPLETE" for row in artifacts),
                  "source-built fixed/float CCS swap and selected yield curves", artifacts)


__all__ = ["build_fixed_float_ccs_reports", "supports_fixed_float_ccs_report"]
