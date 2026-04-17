from __future__ import annotations

import logging
import time
from decimal import Decimal
from typing import Optional, Tuple

from bot.models import OrderBookL2

logger = logging.getLogger(__name__)


class OrderBookBuilder:
    def __init__(self):
        self.books: dict[str, OrderBookL2] = {}
        self._delta_cache: dict[str, list[dict]] = {}

    def cache_delta(self, symbol: str, delta: dict) -> None:
        self._delta_cache.setdefault(symbol, []).append(delta)
        self._delta_cache[symbol] = self._delta_cache[symbol][-2000:]

    def seed_snapshot(self, symbol: str, snapshot_data: dict) -> None:
        data = snapshot_data["data"]
        book = OrderBookL2(symbol=symbol)
        book.bids = {Decimal(p): Decimal(s) for p, s in data["bids"]}
        book.asks = {Decimal(p): Decimal(s) for p, s in data["asks"]}
        book.sequence = int(data["sequence"])
        book.last_update_ts = int(time.time() * 1000)
        book.is_healthy = True
        book.gap_count = 0
        book.needs_refresh = False
        self.books[symbol] = book

        cached = self._delta_cache.pop(symbol, [])
        for d in cached:
            self.on_delta(d)

    def on_delta(self, msg: dict) -> None:
        data = msg.get("data", {})
        symbol = data.get("symbol")
        if not symbol:
            return

        if symbol not in self.books:
            self.cache_delta(symbol, msg)
            return

        book = self.books[symbol]
        sequence_start_raw = data.get("sequenceStart")
        sequence_end_raw = data.get("sequenceEnd")
        if sequence_start_raw is None or sequence_end_raw is None:
            return

        sequence_start = int(sequence_start_raw)
        sequence_end = int(sequence_end_raw)

        if sequence_end <= book.sequence:
            return

        if sequence_start > book.sequence + 1:
            book.gap_count += 1
            book.is_healthy = False
            book.needs_refresh = True
            logger.warning("Sequence gap on %s: expected %d, got %d (gap #%d)",
                           symbol, book.sequence + 1, sequence_start, book.gap_count)
            return

        for side_name in ("bids", "asks"):
            levels = data.get("changes", {}).get(side_name, [])
            side = book.bids if side_name == "bids" else book.asks
            for p, s, *_ in levels:
                px = Decimal(p)
                sz = Decimal(s)
                if sz <= 0:
                    side.pop(px, None)
                else:
                    side[px] = sz

        book.sequence = sequence_end
        book.last_update_ts = int(time.time() * 1000)
        book.is_healthy = True

    def is_stale(self, symbol: str, max_age_ms: int = 120_000) -> bool:
        book = self.books.get(symbol)
        if not book:
            return True
        age = int(time.time() * 1000) - book.last_update_ts
        return age > max_age_ms

    def symbols_needing_refresh(self, max_age_ms: int = 120_000) -> list[str]:
        out: list[str] = []
        now = int(time.time() * 1000)
        for symbol, book in self.books.items():
            if book.needs_refresh or (now - book.last_update_ts) > max_age_ms:
                out.append(symbol)
        return out

    def top_of_book(self, symbol: str) -> Optional[Tuple[Decimal, Decimal]]:
        book = self.books.get(symbol)
        if not book or not book.bids or not book.asks or not book.is_healthy:
            return None
        return max(book.bids.keys()), min(book.asks.keys())

    def mid_price(self, symbol: str) -> Optional[Decimal]:
        tob = self.top_of_book(symbol)
        if tob is None:
            return None
        return (tob[0] + tob[1]) / Decimal("2")

    def depth_within_bps(self, symbol: str, bps: Decimal) -> tuple[Decimal, Decimal]:
        book = self.books.get(symbol)
        if not book or not book.is_healthy:
            return Decimal("0"), Decimal("0")

        tob = self.top_of_book(symbol)
        if tob is None:
            return Decimal("0"), Decimal("0")

        bid1, ask1 = tob
        mid = (bid1 + ask1) / Decimal("2")
        lo = mid * (Decimal("1") - bps / Decimal("10000"))
        hi = mid * (Decimal("1") + bps / Decimal("10000"))

        bid_notional = sum((p * s for p, s in book.bids.items() if p >= lo), Decimal("0"))
        ask_notional = sum((p * s for p, s in book.asks.items() if p <= hi), Decimal("0"))
        return bid_notional, ask_notional

    def spread_bps(self, symbol: str) -> Decimal:
        tob = self.top_of_book(symbol)
        if tob is None:
            return Decimal("999999")
        bid1, ask1 = tob
        mid = (bid1 + ask1) / Decimal("2")
        return (ask1 - bid1) / mid * Decimal("10000")

    def slippage_estimate_bps(self, symbol: str, side: str, size: Decimal) -> Decimal:
        book = self.books.get(symbol)
        tob = self.top_of_book(symbol)
        if not book or tob is None:
            return Decimal("999999")

        bid1, ask1 = tob
        mid = (bid1 + ask1) / Decimal("2")
        remaining = size
        cost = Decimal("0")

        levels = sorted(book.asks.items()) if side == "buy" else sorted(book.bids.items(), reverse=True)
        for px, qty in levels:
            take = min(remaining, qty)
            cost += px * take
            remaining -= take
            if remaining <= 0:
                break
        if remaining > 0 or size <= 0:
            return Decimal("999999")

        avg = cost / size
        if side == "buy":
            return (avg - mid) / mid * Decimal("10000")
        return (mid - avg) / mid * Decimal("10000")
