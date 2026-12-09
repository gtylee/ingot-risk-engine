"""Resolve one source-authenticated ORE swap slab for optional CPU Torch pricing."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256

from ingot.adapters.ore_exposure_market_types import ExposureMarketAssembly
from ingot.adapters.scenario_inputs.exposure_ccs_calibrated_paths import ExposureCCSLgmRun
from ingot.adapters.scenario_inputs.exposure_linear_mark_types import ExposureLinearPortfolioMarks
from ingot.adapters.scenario_inputs.exposure_swap_path_marks import source_bound_ccs_path_bindings
from ingot.adapters.scenario_inputs.exposure_swap_portfolio import ExposureSwapPortfolio
from ingot.errors import UnsupportedInputError
from ingot.scenario_pricing.ccs_lgm_types import LgmCCSPathBindings
from ingot.scenario_pricing.lgm_swap_paths import (
    LgmSwapPathBindings, build_lgm_swap_path_bindings, iter_swap_path_contributions,
)
from ingot.scenario_pricing.ore_torch_market import OreTorchScenarioMarket


@dataclass(frozen=True, slots=True)
class OreTorchSwapPathPlan:
    """Original contract/fixing bindings on one exact contiguous source path slab."""

    assembly: ExposureMarketAssembly
    market_run: ExposureCCSLgmRun
    book: ExposureSwapPortfolio
    ccs: LgmCCSPathBindings
    ordinary: LgmSwapPathBindings | None
    source_sha256: tuple[tuple[str, str], ...]
    identity: str

    def __post_init__(self):
        if (not isinstance(self.assembly, ExposureMarketAssembly)
                or not isinstance(self.market_run, ExposureCCSLgmRun)
                or not isinstance(self.book, ExposureSwapPortfolio)
                or not isinstance(self.ccs, LgmCCSPathBindings)
                or self.ccs.book is not self.book.cross_currency
                or self.ccs.market is not self.market_run.pricing_market
                or (self.ordinary is None) != (self.book.ordinary is None)
                or (self.ordinary is not None and (not isinstance(self.ordinary, LgmSwapPathBindings)
                    or self.ordinary.market is not self.market_run.pricing_market
                    or self.ordinary.cashflows != self.book.ordinary.cashflows))):
            raise UnsupportedInputError("Torch path plan requires the exact compiled source bindings")
        hashes = tuple(sorted({**dict(self.assembly.source_sha256),
                    **dict(self.market_run.generated_paths.source_sha256)}.items()))
        if self.source_sha256 != hashes or self.identity != self._digest(
                hashes, self.market_run.pricing_market.paths.identity, self.book):
            raise UnsupportedInputError("Torch path plan source digest differs from its bindings")

    @staticmethod
    def _digest(hashes, identity, book):
        return sha256(repr((hashes, identity, book.trade_ids,
            tuple(book.maturities.items()), tuple(book.bindings.items()))).encode()).hexdigest()

    @classmethod
    def from_source(cls, assembly, market_run, book):
        if not isinstance(book, ExposureSwapPortfolio):
            raise TypeError("Torch ORE path plan requires a compiled source swap portfolio")
        assembly.assert_sources_unchanged()
        market = market_run.pricing_market
        ccs = source_bound_ccs_path_bindings(assembly, market_run, book.cross_currency)
        ordinary = None
        if book.ordinary is not None:
            source = book.ordinary
            if (source.conventions_sha256 != assembly.source_sha256["conventionsFile"]
                    or any(assembly.source_sha256.get(key) != digest for key, digest in source.source_sha256)):
                raise UnsupportedInputError("ordinary Torch swap marks differ from calibrated source")
            active = tuple(f for f in source.cashflows if f.index is not None and f.pay_date > assembly.asof)
            ordinary = build_lgm_swap_path_bindings(source.cashflows, market,
                ibor_indices={f.index: source.ibor_indices[f.index] for f in active},
                fixing_days_by_leg={(f.trade_id, f.leg_no): source.fixing_days_by_leg[f.trade_id, f.leg_no]
                                    for f in active}, observed_fixings=source.observed_fixings)
        hashes = tuple(sorted({**dict(assembly.source_sha256),
                              **dict(market_run.generated_paths.source_sha256)}.items()))
        digest = cls._digest(hashes, market.paths.identity, book)
        return cls(assembly, market_run, book, ccs, ordinary, hashes, digest)

    def evaluate(self) -> ExposureLinearPortfolioMarks:
        """Compute actual Torch float64 marks; materialize once at report boundary."""
        from ingot.scenario_pricing.ccs_lgm_torch import price_torch_ccs_lgm_marks
        self.assembly.assert_sources_unchanged()
        market = self.market_run.pricing_market
        if self.ccs.market is not market or (self.ordinary is not None and self.ordinary.market is not market):
            raise UnsupportedInputError("Torch pricing plan must retain the exact source market")
        bound = OreTorchScenarioMarket(market)
        torch = bound.torch
        with torch.no_grad():
            ccs = price_torch_ccs_lgm_marks(self.ccs, bound)
            values = dict(ccs.marks)
            if self.ordinary is not None:
                local = self.ordinary
                dates, paths = market.paths.grid.calendar_dates, market.paths.path_ids
                local_values = {key: torch.zeros((len(dates), len(paths)), dtype=torch.float64)
                    for key in dict.fromkeys(flow.trade_id for flow in local.cashflows)}
                with bound.reuse_bonds_by_row():
                    for key, row, contribution in iter_swap_path_contributions(local.cashflows, dates,
                            bound, local.observed_fixings, local.index_periods, local.index_backfills,
                            local.asof_fixing_treatment):
                        local_values[key][row] += contribution
                if set(values) & set(local_values):
                    raise UnsupportedInputError("overlapping local and cross-currency source trade identities")
                values.update({key: value.numpy() for key, value in local_values.items()})
        if (set(values) != set(self.book.trade_ids) or ccs.identity != market.paths.identity
                or ccs.model_spec_fingerprint != market.paths.model_spec_fingerprint):
            raise UnsupportedInputError("Torch marks do not cover the exact calibrated source portfolio")
        self.assembly.assert_sources_unchanged()
        return ExposureLinearPortfolioMarks(values, self.book.maturities, market.paths.grid.calendar_dates,
                                            market.paths.identity, market.paths.model_spec_fingerprint)


def price_torch_ore_swap_marks(assembly, market_run, book):
    """Backend callback for bounded source path pricing and native report composition."""
    return OreTorchSwapPathPlan.from_source(assembly, market_run, book).evaluate()
