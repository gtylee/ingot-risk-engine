"""Validated immutable INGOT domain values."""
from __future__ import annotations
from hashlib import sha256
from dataclasses import dataclass
from datetime import date, datetime
from math import isfinite
from pathlib import Path
from types import MappingProxyType
from typing import Mapping
from .context import ValuationContext
from .fixings import FixingSelection
from .trades import CapFloorTrade, FXForward, FXSwap, Swap, Trade
from .source_manifest import (FixingDataFileManifest, MarketDataFileManifest,
                              PortfolioFileManifest)
from .validation import _text


@dataclass(frozen=True, slots=True)
class RunRequest:
    """Resolved raw-input paths and typed portfolio for one engine invocation.

    Paths are data for the adapter/market/report boundaries; pure pricing code
    consumes the typed context and evaluated instruments instead.
    """
    context: ValuationContext
    portfolio: tuple[Trade, ...]
    input_dir: Path
    output_dir: Path
    market_data_file: Path
    fixing_data_file: Path | None
    curve_config_file: Path
    conventions_file: Path
    market_config_file: Path
    market_configuration: str
    reports: dict[str, str]
    imply_todays_fixings: bool = False
    fx_settlement_dates: dict[str, date] | None = None
    fx_spot_conventions: dict[str, object] | None = None
    use_at_par_coupons_trades: bool = True
    use_at_par_coupons_curves: bool = True
    ore_file: Path | None = None
    source_files: Mapping[str, Path] | None = None
    curve_config_override_file: Path | None = None
    curve_config_override_sha256: str | None = None
    fixing_cutoff: date | None = None
    fixing_selection: FixingSelection | None = None
    portfolio_sources: PortfolioFileManifest | None = None
    market_data_sources: MarketDataFileManifest | None = None
    fixing_data_sources: FixingDataFileManifest | None = None
    include_past_cashflows: bool = False

    def validate_sources_current(self) -> None:
        """Reject source changes between binding, valuation and publication."""
        if self.portfolio_sources is not None:
            self.portfolio_sources.validate_current()
        if self.market_data_sources is not None:
            self.market_data_sources.validate_current()
        if self.fixing_data_sources is not None:
            self.fixing_data_sources.validate_current()
        if (self.fixing_selection is not None
                and not self.fixing_selection.source_is_unchanged()):
            from ingot.errors import UnsupportedInputError
            raise UnsupportedInputError("fixing source changed after request binding")
        if self.curve_config_override_file is not None:
            from ingot.errors import UnsupportedInputError
            path = self.curve_config_override_file
            if (path.is_symlink() or not path.is_file()
                    or sha256(path.read_bytes()).hexdigest()
                    != self.curve_config_override_sha256):
                raise UnsupportedInputError("curveConfigOverride source changed after request binding")

    def __post_init__(self) -> None:
        if not isinstance(self.context, ValuationContext):
            raise ValueError("context must be a ValuationContext")
        portfolio = tuple(self.portfolio)
        if any(not isinstance(trade, (Swap, FXForward, FXSwap, CapFloorTrade)) for trade in portfolio):
            raise ValueError("portfolio must contain supported Trade values")
        ids = [trade.trade_id for trade in portfolio]
        if len(ids) != len(set(ids)):
            raise ValueError("trade_id values must be unique in a portfolio")
        object.__setattr__(self, "portfolio", portfolio)
        for name in ("input_dir", "output_dir", "market_data_file", "curve_config_file", "conventions_file", "market_config_file"):
            value = getattr(self, name)
            if not isinstance(value, Path):
                object.__setattr__(self, name, Path(value))
        if self.fixing_data_file is not None and not isinstance(self.fixing_data_file, Path):
            object.__setattr__(self, "fixing_data_file", Path(self.fixing_data_file))
        if self.ore_file is not None and not isinstance(self.ore_file, Path):
            object.__setattr__(self, "ore_file", Path(self.ore_file))
        if self.curve_config_override_file is not None and not isinstance(
                self.curve_config_override_file, Path):
            object.__setattr__(self, "curve_config_override_file",
                               Path(self.curve_config_override_file))
        source_files = {str(name): Path(path) for name, path in (self.source_files or {}).items()}
        if any(not name.strip() for name in source_files):
            raise ValueError("source file roles must be non-empty")
        object.__setattr__(self, "source_files", MappingProxyType(source_files))
        if self.curve_config_override_file is None:
            if self.curve_config_override_sha256 is not None or "curveConfigOverride" in source_files:
                raise ValueError("curveConfigOverride source metadata is inconsistent")
        else:
            if (source_files.get("curveConfigOverride") != self.curve_config_override_file
                    or not isinstance(self.curve_config_override_sha256, str)
                    or len(self.curve_config_override_sha256) != 64
                    or any(char not in "0123456789abcdef"
                           for char in self.curve_config_override_sha256)):
                raise ValueError("curveConfigOverride source metadata is incomplete")
        if self.portfolio_sources is not None and not isinstance(self.portfolio_sources, PortfolioFileManifest):
            raise ValueError("portfolio_sources must be a PortfolioFileManifest")
        if self.portfolio_sources is not None:
            typed_ids = tuple(trade.trade_id for trade in portfolio)
            selected = set(typed_ids)
            source_order = tuple(item for item in self.portfolio_sources.trade_ids
                                 if item in selected)
            if typed_ids != source_order:
                raise ValueError("typed portfolio order differs from its source-file manifest")
            if source_files.get("portfolioFile") != self.portfolio_sources.paths[0]:
                raise ValueError("portfolioFile path differs from the ordered source manifest")
            self.portfolio_sources.validate_current()
        if self.market_data_sources is not None:
            if source_files.get("marketDataFile") != self.market_data_sources.paths[0]:
                raise ValueError("marketDataFile path differs from the ordered source manifest")
            self.market_data_sources.validate_current()
        if self.fixing_data_sources is not None:
            if source_files.get("fixingDataFile") != self.fixing_data_sources.paths[0]:
                raise ValueError("fixingDataFile path differs from the ordered source manifest")
            self.fixing_data_sources.validate_current()
        object.__setattr__(self, "market_configuration", _text(self.market_configuration, "market_configuration"))
        if not isinstance(self.reports, dict) or any(not isinstance(k, str) or not isinstance(v, str) for k, v in self.reports.items()):
            raise ValueError("reports must map string report names to string output paths")
        object.__setattr__(self, "reports", dict(self.reports))
        if not isinstance(self.imply_todays_fixings, bool):
            raise ValueError("imply_todays_fixings must be bool")
        if not isinstance(self.include_past_cashflows, bool):
            raise ValueError("include_past_cashflows must be bool")
        if not isinstance(self.use_at_par_coupons_trades, bool):
            raise ValueError("use_at_par_coupons_trades must be bool")
        if not isinstance(self.use_at_par_coupons_curves, bool):
            raise ValueError("use_at_par_coupons_curves must be bool")
        if self.fixing_cutoff is not None and (
                isinstance(self.fixing_cutoff, datetime) or not isinstance(self.fixing_cutoff, date)):
            raise ValueError("fixing_cutoff must be a calendar date or None")
        if self.fixing_selection is not None:
            selection = self.fixing_selection
            if (not isinstance(selection, FixingSelection)
                    or selection.asof != self.context.asof
                    or selection.imply_todays_fixings != self.imply_todays_fixings
                    or selection.cutoff != self.fixing_cutoff
                    or selection.source_path != (None if self.fixing_data_file is None
                                                 else self.fixing_data_file.resolve())
                    or (self.fixing_data_sources is not None and
                        (selection.source_paths != self.fixing_data_sources.paths
                         or selection.source_hashes != self.fixing_data_sources.sha256))):
                raise ValueError("fixing selection differs from RunRequest source or policy")
        settlements = dict(self.fx_settlement_dates or {})
        if (any(not isinstance(key, str) or not key.strip() for key in settlements)
                or any(isinstance(day, datetime) or not isinstance(day, date)
                       for day in settlements.values())):
            raise ValueError("fx_settlement_dates must map trade IDs to calendar dates")
        fx_ids = {component.trade_id for trade in portfolio
                  for component in (trade.components() if isinstance(trade, FXSwap) else
                                    (trade,) if isinstance(trade, FXForward) else ())}
        fx_component_ids = [component.trade_id for trade in portfolio
                            for component in (trade.components() if isinstance(trade, FXSwap) else
                                              (trade,) if isinstance(trade, FXForward) else ())]
        if len(fx_component_ids) != len(set(fx_component_ids)):
            raise ValueError("FX swap component IDs must not collide with other FX trade IDs")
        if settlements and set(settlements) != fx_ids:
            raise ValueError("fx_settlement_dates must cover exactly the FX trades")
        object.__setattr__(self, "fx_settlement_dates", MappingProxyType(settlements))
        fx_conventions = dict(self.fx_spot_conventions or {})
        if (any(not isinstance(key, str) or not key.strip() for key in fx_conventions)
                or any(not all(hasattr(value, name) for name in
                               ("identifier", "pair", "spot_days", "advance_calendar"))
                       for value in fx_conventions.values())):
            raise ValueError("fx_spot_conventions must map trade IDs to FX convention specs")
        if fx_conventions and set(fx_conventions) != fx_ids:
            raise ValueError("fx_spot_conventions must cover exactly the FX trades")
        object.__setattr__(self, "fx_spot_conventions", MappingProxyType(fx_conventions))
        if any(isinstance(trade, FXForward) for trade in portfolio) and any(
            "cashflow" in name.lower() or "cashflow" in path.lower()
            for name, path in self.reports.items()
        ):
            if not (len(fx_ids) == 1 and len(portfolio) > 1 and settlements and fx_conventions
                    and "cashflow" in self.reports and "npv" in self.reports
                    and all(isinstance(trade, Swap) or (isinstance(trade, FXForward)
                            and trade.settlement == "Physical") for trade in portfolio)):
                raise ValueError("cashflow reporting for FX forwards is not yet supported")
