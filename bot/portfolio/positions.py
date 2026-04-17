from __future__ import annotations

import logging
import time
from decimal import Decimal
from typing import Optional, Union

from bot.config import Config
from bot.models import PositionState

logger = logging.getLogger(__name__)


class PositionManager:
    def __init__(self, config: Config):
        self.config = config
        self.positions: dict[str, PositionState] = {}

    def restore(self, symbol: str, entry_price: Decimal, entry_ts: int, size: Decimal,
                stop_price: Decimal, regime: str = "chop") -> PositionState:
        r = entry_price - stop_price
        if r <= 0:
            r = entry_price * Decimal("0.02")
        ps = PositionState(
            symbol=symbol,
            entry_price=entry_price,
            entry_ts=entry_ts,
            size=size,
            initial_size=size,
            stop_price=stop_price,
            r_value=r,
            high_since_entry=entry_price,
            trailing_stop=stop_price,
            regime_at_entry=regime,
        )
        self.positions[symbol] = ps
        return ps

    def has_position(self, symbol: str) -> bool:
        return symbol in self.positions

    def open(self, symbol: str, entry_price: Decimal, size: Decimal,
             stop_price: Decimal, regime: str = "chop") -> PositionState:
        if symbol in self.positions:
            logger.warning("Replacing existing position for %s", symbol)
        r = entry_price - stop_price
        ps = PositionState(
            symbol=symbol,
            entry_price=entry_price,
            entry_ts=int(time.time() * 1000),
            size=size,
            initial_size=size,
            stop_price=stop_price,
            r_value=r,
            high_since_entry=entry_price,
            trailing_stop=stop_price,
            regime_at_entry=regime,
        )
        self.positions[symbol] = ps
        return ps

    def on_price(
        self,
        symbol: str,
        mid_price: Decimal,
        atr_4h: Decimal,
        spread_bps: Decimal,
        spread_cap_bps: Decimal,
        current_regime: str = "chop",
        ofi_5m: float = 0.0,
        ema20_1h: float = 0.0,
    ) -> dict[str, Union[Decimal, bool]]:
        ps = self.positions.get(symbol)
        if not ps:
            return {}

        if mid_price > ps.high_since_entry:
            ps.high_since_entry = mid_price

        if not ps.trailing_active and mid_price >= ps.entry_price + self.config.trailing_activation_r * ps.r_value:
            ps.trailing_active = True
            ps.stop_price = max(ps.stop_price, ps.entry_price)

        if ps.trailing_active:
            trail_mult = (self.config.trend_trailing_atr_mult
                          if current_regime == "trend"
                          else self.config.chop_trailing_atr_mult)
            trail = ps.high_since_entry - trail_mult * atr_4h
            ps.trailing_stop = max(ps.trailing_stop or ps.stop_price, trail)

        now_ms = int(time.time() * 1000)
        spread_widening = spread_bps > spread_cap_bps * Decimal("2")
        if spread_widening:
            if ps.liq_widen_since_ts is None:
                ps.liq_widen_since_ts = now_ms
        else:
            ps.liq_widen_since_ts = None

        time_stop_hours = (self.config.trend_time_stop_hours
                           if current_regime == "trend"
                           else self.config.chop_time_stop_hours)
        hours_held = (now_ms - ps.entry_ts) / 3600_000.0
        r_progress = (mid_price - ps.entry_price) / ps.r_value if ps.r_value > 0 else Decimal("0")

        age_seconds = (now_ms - ps.entry_ts) / 1000.0
        below_ema20 = ema20_1h > 0 and float(mid_price) < ema20_1h
        ofi_negative = ofi_5m <= self.config.failure_exit_ofi_threshold

        failure_exit = (
            age_seconds <= self.config.failure_exit_max_age_seconds
            and mid_price < ps.entry_price
            and not ps.tp2_done
            and (
                (ofi_negative and below_ema20)
                or (ofi_negative and spread_widening)
                or (below_ema20 and spread_widening)
            )
        )

        return {
            "tp2": (not ps.tp2_done) and mid_price >= ps.entry_price + self.config.tp1_r * ps.r_value,
            "tp3": (not ps.tp3_done) and mid_price >= ps.entry_price + self.config.tp2_r * ps.r_value,
            "time_stop": hours_held >= time_stop_hours and r_progress < Decimal("0.5"),
            "stop_hit": mid_price <= (ps.trailing_stop or ps.stop_price),
            "liq_stop": ps.liq_widen_since_ts is not None and (now_ms - ps.liq_widen_since_ts) >= 10 * 60 * 1000,
            "failure_exit": failure_exit,
        }

    def close(self, symbol: str) -> Optional[PositionState]:
        return self.positions.pop(symbol, None)
