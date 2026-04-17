from __future__ import annotations

from decimal import Decimal
from typing import Optional

from bot.config import Config
from bot.execution.exchange import ExchangeAdapter, build_hf_order_payload
from bot.market.orderbook import OrderBookBuilder
from bot.models import Candidate, OrderState, SymbolMeta
from bot.utils.decimal_utils import round_to_increment


class ExecutionEngine:
    def __init__(self, config: Config, exchange: ExchangeAdapter, books: OrderBookBuilder):
        self.config = config
        self.exchange = exchange
        self.books = books
        self.orders: dict[str, OrderState] = {}

    def _entry_price(self, symbol: str, side: str, meta: SymbolMeta, requote_step: int = 0) -> Optional[Decimal]:
        tob = self.books.top_of_book(symbol)
        if tob is None:
            return None
        bid1, ask1 = tob
        tick = meta.price_increment
        if side == "buy":
            candidate = bid1 + tick * requote_step
            if candidate >= ask1:
                return None
            return round_to_increment(candidate, tick)
        candidate = ask1 - tick * requote_step
        if candidate <= bid1:
            return None
        return round_to_increment(candidate, tick)

    async def enter(self, candidate: Candidate, side: str, size: Decimal, meta: SymbolMeta) -> Optional[OrderState]:
        symbol = candidate.symbol
        for rq in range(self.config.max_entry_requotes + 1):
            price = self._entry_price(symbol, side, meta, rq)
            if price is None:
                break
            payload = build_hf_order_payload(
                symbol, side, price, size,
                post_only=True, ttl=self.config.post_only_ttl_seconds,
            )
            result = await self.exchange.place_order(payload)
            st = OrderState(
                client_oid=payload["clientOid"],
                symbol=symbol, side=side, order_type="limit",
                post_only=True, tif="GTT", price=price, size=size,
                status=result.status, order_id=result.order_id,
                fill_price=result.fill_price,
                fee_estimate=result.fee_estimate,
                slippage_bps=result.slippage_bps,
            )
            self.orders[st.client_oid] = st
            if result.accepted:
                return st

        tob = self.books.top_of_book(symbol)
        if tob is None:
            return None
        bid1, ask1 = tob
        mid = (bid1 + ask1) / Decimal("2")
        if side == "buy":
            cap = min(ask1 + (ask1 * self.config.max_slippage), mid * (Decimal("1") + self.config.max_slippage))
        else:
            cap = max(bid1 - (bid1 * self.config.max_slippage), mid * (Decimal("1") - self.config.max_slippage))
        cap = round_to_increment(cap, meta.price_increment)

        payload = build_hf_order_payload(symbol, side, cap, size, post_only=False, ttl=0)
        result = await self.exchange.place_order(payload)
        st = OrderState(
            client_oid=payload["clientOid"],
            symbol=symbol, side=side, order_type="limit",
            post_only=False, tif="GTC", price=cap, size=size,
            status=result.status, accepted=result.accepted,
            order_id=result.order_id,
            fill_price=result.fill_price,
            fee_estimate=result.fee_estimate,
            slippage_bps=result.slippage_bps,
        )
        self.orders[st.client_oid] = st
        return st

    async def exit_position(self, symbol: str, size: Decimal, meta: SymbolMeta, reason: str = "") -> Optional[OrderState]:
        tob = self.books.top_of_book(symbol)
        if tob is None:
            return None
        bid1, ask1 = tob
        mid = (bid1 + ask1) / Decimal("2")
        tick = meta.price_increment

        for rq in range(self.config.max_entry_requotes + 1):
            price = ask1 - tick * rq
            if price <= bid1:
                break
            price = round_to_increment(price, tick)
            payload = build_hf_order_payload(symbol, "sell", price, size,
                                             post_only=True, ttl=self.config.post_only_ttl_seconds)
            result = await self.exchange.place_order(payload)
            st = OrderState(
                client_oid=payload["clientOid"],
                symbol=symbol, side="sell", order_type="limit",
                post_only=True, tif="GTT", price=price, size=size,
                status=result.status, order_id=result.order_id,
                fill_price=result.fill_price,
                fee_estimate=result.fee_estimate,
                slippage_bps=result.slippage_bps,
            )
            self.orders[st.client_oid] = st
            if result.accepted:
                return st

        cap = max(bid1 - (bid1 * self.config.max_slippage), mid * (Decimal("1") - self.config.max_slippage))
        cap = round_to_increment(cap, tick)
        payload = build_hf_order_payload(symbol, "sell", cap, size, post_only=False, ttl=0)
        result = await self.exchange.place_order(payload)
        st = OrderState(
            client_oid=payload["clientOid"],
            symbol=symbol, side="sell", order_type="limit",
            post_only=False, tif="GTC", price=cap, size=size,
            status=result.status, order_id=result.order_id,
            fill_price=result.fill_price,
            fee_estimate=result.fee_estimate,
            slippage_bps=result.slippage_bps,
        )
        self.orders[st.client_oid] = st
        return st

    async def cancel_all(self, symbol: Optional[str] = None) -> None:
        await self.exchange.cancel_all(symbol)

    def on_order_update(self, msg: dict) -> None:
        d = msg.get("data", {})
        client_oid = d.get("clientOid")
        if not client_oid or client_oid not in self.orders:
            return
        st = self.orders[client_oid]
        st.status = d.get("status", st.status)
        st.liquidity = d.get("liquidity", st.liquidity)
