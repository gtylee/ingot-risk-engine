"""Generic executable compression request, with explicitly scoped model binding."""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256

from ingot.domain.analytics_request import ModelConfiguration
from ingot.domain.native_analytics import NativeCreditConfiguration, NativeScenarioConfiguration
from ingot.errors import UnsupportedAnalyticsError
from ingot.market.fx_spot import FxSpotQuote
from ingot.market.native_inputs import MarketInputs
from ingot.native_cross_currency import CrossCurrencyLgmRequest
from ingot.portfolio_compression.contracts import CompressedPortfolio


@dataclass(frozen=True, slots=True)
class CompressedAnalyticsRequest:
    """Executable net-only analytics on an already compressed source portfolio.

    A different model/curve-node/scenario/credit/backend selection gets its own
    request identity, not another schedule compression. Only the native
    multicurrency LGM implementation is currently supported.
    """

    portfolio: CompressedPortfolio = field(repr=False)
    market: MarketInputs
    model: ModelConfiguration
    scenario: NativeScenarioConfiguration
    credit: NativeCreditConfiguration
    spots: tuple[FxSpotQuote,...]
    backend: str = "numpy"
    model_kind: str = "lgm"
    workspace_bytes: int = 64*1024**2
    identity: str = field(init=False)
    _native_request: CrossCurrencyLgmRequest = field(init=False,repr=False,compare=False)

    def __post_init__(self):
        if not isinstance(self.portfolio,CompressedPortfolio):
            raise TypeError("execute requires a compiled CompressedPortfolio")
        if self.model_kind != "lgm":
            raise UnsupportedAnalyticsError(f"no compressed analytics implementation for {self.model_kind!r}")
        if self.backend not in {"numpy","torch-cpu"}:
            raise ValueError("compressed analytics backend must be numpy or torch-cpu")
        if type(self.workspace_bytes) is not int or self.workspace_bytes < 1024**2:
            raise ValueError("compressed analytics workspace must be at least 1 MiB")
        if not isinstance(self.market,MarketInputs):
            raise TypeError("compressed analytics requires typed native market inputs")
        if self.market.index_conventions:
            raise UnsupportedAnalyticsError("compression does not yet bind the configured index registry")
        source = self.portfolio.source
        if self.market.fixings != source.fixings or self.market.asof != source.context.asof:
            raise ValueError("historical fixings or valuation date changed; recompile the portfolio")
        # Existing native validation is the source of truth for model scope,
        # curve node/role bindings, spot orientation, date and product coverage.
        native = CrossCurrencyLgmRequest(source.context,source.portfolio,self.market,
            source.market_configuration,self.model,self.scenario,self.credit,tuple(self.spots),source.settings)
        object.__setattr__(self,"spots",native.spots)
        object.__setattr__(self,"_native_request",native)
        receipt = sha256(repr((self.portfolio.identity,self.market,self.model,self.scenario,
            self.credit,self.spots,self.backend,self.model_kind,self.workspace_bytes)).encode()).hexdigest()
        object.__setattr__(self,"identity",receipt)
