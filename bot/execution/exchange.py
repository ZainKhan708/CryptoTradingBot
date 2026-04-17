from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass
from decimal import Decimal
from typing import Optional, Protocol

from bot.config import Config
from bot.market.orderbook import OrderBookBuilder
from bot.services.kucoin_client import KuCoinClient

logger = logging.getLogger(__name__)


@dataclass
class ExchangeOrderResult:
    accepted: bool
    order_id: Optional[str]
    client_oid: str
    status: str
    fill_price: Optional[Decimal] = None
    fee_estimate: Decimal = Decimal("0")
    slippage_bps: Decimal = Decimal("0")


class ExchangeAdapter(Protocol):
    async def place_order(self, payload: dict) -> ExchangeOrderResult: ...
    async def cancel_all(self, symbol: Optional[str] = None) -> None: ...


class PaperExchangeAdapter:
    """Realistic paper trading: simulates fills with slippage, fees, and depth checks."""

    def __init__(self, config: Config, books: OrderBookBuilder):
        self.config = config
        self.books = books

    def _simulate_fill(self, payload: dict) -> tuple[bool, Optional[Decimal], Decimal, Decimal]:
        """Returns (can_fill, fill_price, fee_estimate, slippage_bps)."""
        symbol = payload.get("symbol", "")
        side = payload.get("side", "buy")
        order_price = Decimal(str(payload.get("price", "0")))
        size = Decimal(str(payload.get("size", "0")))
        post_only = payload.get("postOnly", False)

        tob = self.books.top_of_book(symbol)
        if tob is None:
            return True, order_price, Decimal("0"), Decimal("0")

        bid1, ask1 = tob
        mid = (bid1 + ask1) / Decimal("2")
        if mid <= 0:
            return True, order_price, Decimal("0"), Decimal("0")

        book = self.books.books.get(symbol)

        if side == "buy":
            if self.config.paper_require_trade_through and post_only:
                if order_price >= ask1:
                    return False, None, Decimal("0"), Decimal("0")
                fill_price = order_price
                fee_bps = self.config.paper_maker_fee_bps
            else:
                fill_price = self._walk_book(book, "buy", size, ask1)
                slippage_adj = fill_price * (self.config.paper_fill_slippage_bps / Decimal("10000"))
                fill_price = fill_price + slippage_adj
                fee_bps = self.config.paper_taker_fee_bps
        else:
            if self.config.paper_require_trade_through and post_only:
                if order_price <= bid1:
                    return False, None, Decimal("0"), Decimal("0")
                fill_price = order_price
                fee_bps = self.config.paper_maker_fee_bps
            else:
                fill_price = self._walk_book(book, "sell", size, bid1)
                slippage_adj = fill_price * (self.config.paper_fill_slippage_bps / Decimal("10000"))
                fill_price = fill_price - slippage_adj
                fee_bps = self.config.paper_taker_fee_bps

        notional = fill_price * size
        fee = notional * fee_bps / Decimal("10000")
        slippage_bps = abs(fill_price - mid) / mid * Decimal("10000") if mid > 0 else Decimal("0")
        return True, fill_price, fee, slippage_bps

    @staticmethod
    def _walk_book(book, side: str, size: Decimal, fallback: Decimal) -> Decimal:
        if book is None:
            return fallback
        if side == "buy":
            levels = sorted(book.asks.items())
        else:
            levels = sorted(book.bids.items(), reverse=True)
        if not levels:
            return fallback
        remaining = size
        cost = Decimal("0")
        for px, qty in levels:
            take = min(remaining, qty)
            cost += px * take
            remaining -= take
            if remaining <= 0:
                break
        if remaining > 0:
            cost += remaining * levels[-1][0]
        return cost / size if size > 0 else fallback

    async def place_order(self, payload: dict) -> ExchangeOrderResult:
        client_oid = payload.get("clientOid", uuid.uuid4().hex)
        can_fill, fill_price, fee, slippage_bps = self._simulate_fill(payload)

        if not can_fill:
            return ExchangeOrderResult(
                False, None, client_oid, "rejected",
                fill_price=None, fee_estimate=Decimal("0"), slippage_bps=Decimal("0"),
            )

        return ExchangeOrderResult(
            True, f"paper-{int(time.time() * 1000)}", client_oid, "filled",
            fill_price=fill_price, fee_estimate=fee, slippage_bps=slippage_bps,
        )

    async def cancel_all(self, symbol: Optional[str] = None) -> None:
        _ = symbol


class LiveExchangeAdapter:
    def __init__(self, client: KuCoinClient):
        self.client = client

    async def place_order(self, payload: dict) -> ExchangeOrderResult:
        resp = await self.client.place_hf_order(payload)
        data = resp.get("data", {})
        return ExchangeOrderResult(True, data.get("orderId"), payload["clientOid"], "accepted")

    async def cancel_all(self, symbol: Optional[str] = None) -> None:
        await self.client.cancel_all_hf_orders(symbol)


def build_hf_order_payload(
    symbol: str,
    side: str,
    price: Decimal,
    size: Decimal,
    *,
    post_only: bool,
    ttl: int,
) -> dict:
    return {
        "clientOid": uuid.uuid4().hex,
        "symbol": symbol,
        "side": side,
        "type": "limit",
        "price": str(price),
        "size": str(size),
        "postOnly": post_only,
        "timeInForce": "GTT" if post_only else "GTC",
        "cancelAfter": ttl,
    }
