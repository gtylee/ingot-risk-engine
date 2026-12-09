"""Model-independent linear portfolio compression and explicit analytics dispatch."""
from ingot.portfolio_compression.contracts import (
    CashflowBucketKey, CashflowBucket, PricingShapeKey, PricingBucket,
    TradeBucketAudit, TradeContribution, CompressedPortfolio,
)
from ingot.portfolio_compression.request import CompressedAnalyticsRequest
from ingot.portfolio_compression.compiler import prepare_compressed_portfolio
from ingot.portfolio_compression.incremental import (
    CompressionUpdate, CompressionUpdateReceipt, prepare_incremental_compression, update_compressed_portfolio,
)
from ingot.portfolio_compression.engine import (
    NetMarkCube, CompressedTradeDrilldown, CompressedAnalyticsResult, execute_compressed,
)

__all__ = ["CashflowBucketKey", "CashflowBucket", "PricingShapeKey", "PricingBucket",
           "TradeBucketAudit", "TradeContribution", "CompressedPortfolio",
           "prepare_compressed_portfolio", "CompressedAnalyticsRequest", "execute_compressed",
           "prepare_incremental_compression", "update_compressed_portfolio",
           "CompressionUpdate", "CompressionUpdateReceipt",
           "NetMarkCube", "CompressedTradeDrilldown", "CompressedAnalyticsResult"]
