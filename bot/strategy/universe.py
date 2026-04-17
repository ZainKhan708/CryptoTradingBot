from __future__ import annotations

from decimal import Decimal

from bot.config import Config
from bot.market.orderbook import OrderBookBuilder
from bot.models import Regime


class UniverseSelector:
    def __init__(self, config: Config, book_builder: OrderBookBuilder):
        self.config = config
        self.book_builder = book_builder

    def select(self, symbols: list[dict], regime: Regime) -> list[str]:
        usdt = [s for s in symbols if s.get("quoteCurrency") == self.config.quote_currency and str(s.get("symbol", "")).endswith("-USDT")]
        ranked = sorted(usdt, key=lambda x: float(x.get("volValue", 0.0)), reverse=True)
        vol_filtered = [s for s in ranked if Decimal(str(s.get("volValue", "0"))) >= self.config.min_quote_volume]
        if vol_filtered:
            seed = vol_filtered[: self.config.max_symbols]
        else:
            seed = ranked[: self.config.max_symbols]

        out: list[str] = []
        spread_cap = self.config.max_spread_bps_trend if regime == Regime.TREND else self.config.max_spread_bps
        min_depth = self.config.min_depth_50bps
        if self.config.debug_permissive_mode:
            spread_cap = spread_cap * Decimal("3")
            min_depth = min_depth * Decimal("0.10")

        for s in seed:
            symbol = s["symbol"]

            spread = self.book_builder.spread_bps(symbol)
            bid50, ask50 = self.book_builder.depth_within_bps(symbol, Decimal("50"))
            if spread > spread_cap:
                continue
            if min(bid50, ask50) < min_depth:
                continue
            book = self.book_builder.books.get(symbol)
            if not book or not book.is_healthy:
                continue
            out.append(symbol)
            if len(out) >= self.config.max_symbols:
                break
        return out
