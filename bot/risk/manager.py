from __future__ import annotations

import asyncio
import logging
import time
from decimal import Decimal
from typing import Optional

from bot.config import Config
from bot.models import Candidate, PositionState, SymbolMeta, SymbolStats
from bot.utils.decimal_utils import floor_to_increment, round_to_increment

logger = logging.getLogger(__name__)


class RiskManager:
    def __init__(self, config: Config):
        self.config = config
        self.global_safe_mode = False
        self.kill_switched = False
        self.feed_health_score = 1.0
        self._feed_below_07_since_ms: Optional[int] = None
        self._feed_below_04_since_ms: Optional[int] = None
        self._daily_pnl = Decimal("0")
        self._daily_pnl_date: Optional[str] = None
        self._equity_peak_7d = Decimal("0")
        self._equity_history: list[tuple[int, Decimal]] = []

        self._entry_lock = asyncio.Lock()
        self._consecutive_losses = 0
        self._cooldown_until_ts: Optional[int] = None
        self._symbol_exposure: dict[str, Decimal] = {}
        self._symbol_stats: dict[str, SymbolStats] = {}

    @property
    def entry_lock(self) -> asyncio.Lock:
        return self._entry_lock

    def update_feed_health(self, score: float, now_ms: Optional[int] = None) -> None:
        self.feed_health_score = score
        now = now_ms if now_ms is not None else int(time.time() * 1000)
        if score < 0.7:
            if self._feed_below_07_since_ms is None:
                self._feed_below_07_since_ms = now
        else:
            self._feed_below_07_since_ms = None

        if score < 0.4:
            if self._feed_below_04_since_ms is None:
                self._feed_below_04_since_ms = now
        else:
            self._feed_below_04_since_ms = None

        low_07 = self._feed_below_07_since_ms is not None and (now - self._feed_below_07_since_ms) >= 30_000
        low_04 = self._feed_below_04_since_ms is not None and (now - self._feed_below_04_since_ms) >= 10_000

        if low_04 or low_07:
            self.global_safe_mode = True
        elif not self.kill_switched:
            self.global_safe_mode = False

    def check_loss_limits(self, equity: Decimal, drawdown_7d: Decimal) -> None:
        if equity <= 0:
            self.global_safe_mode = True
        if self._daily_pnl <= self.config.daily_loss_limit * equity:
            self.global_safe_mode = True
        if drawdown_7d <= self.config.drawdown_7d_limit * equity:
            self.global_safe_mode = True

    def in_cooldown(self) -> bool:
        if self._cooldown_until_ts is None:
            return False
        now = int(time.time() * 1000)
        if now >= self._cooldown_until_ts:
            self._cooldown_until_ts = None
            self._consecutive_losses = 0
            return False
        return True

    def load_symbol_stats(self, all_stats: dict[str, dict]) -> None:
        for sym, d in all_stats.items():
            self._symbol_stats[sym] = SymbolStats(
                symbol=sym,
                total_trades=d.get("total_trades", 0),
                wins=d.get("wins", 0),
                losses=d.get("losses", 0),
                avg_r=d.get("avg_r", 0.0),
                recent_results=d.get("recent_results", []),
                last_loss_ts=d.get("last_loss_ts", 0),
                cooldown_until_ts=d.get("cooldown_until_ts", 0),
            )

    def record_symbol_result(self, symbol: str, pnl: float, r_multiple: float) -> int:
        """Update in-memory symbol stats. Returns new cooldown_until_ts (0 if none)."""
        st = self._symbol_stats.get(symbol)
        if not st:
            st = SymbolStats(symbol=symbol)
            self._symbol_stats[symbol] = st
        st.total_trades += 1
        if pnl > 0:
            st.wins += 1
        else:
            st.losses += 1
            st.last_loss_ts = int(time.time() * 1000)
        st.recent_results.append(r_multiple)
        st.recent_results = st.recent_results[-self.config.symbol_recent_window:]
        st.avg_r = sum(st.recent_results) / max(1, len(st.recent_results))

        recent_losses = sum(1 for r in st.recent_results if r < 0)
        cooldown_ts = 0
        if recent_losses >= self.config.symbol_max_losses_recent:
            cooldown_ts = int(time.time() * 1000) + self.config.symbol_cooldown_seconds * 1000
            st.cooldown_until_ts = cooldown_ts
            logger.warning("Symbol %s entered cooldown: %d losses in last %d trades",
                           symbol, recent_losses, len(st.recent_results))
        return cooldown_ts

    def symbol_in_cooldown(self, symbol: str) -> bool:
        st = self._symbol_stats.get(symbol)
        if not st or st.cooldown_until_ts == 0:
            return False
        now = int(time.time() * 1000)
        if now >= st.cooldown_until_ts:
            st.cooldown_until_ts = 0
            return False
        return True

    def symbol_penalty(self, symbol: str) -> float:
        """0.0 = no penalty, 1.0 = maximum penalty. For use in scoring."""
        st = self._symbol_stats.get(symbol)
        if not st or st.total_trades == 0:
            return 0.0
        win_rate = st.wins / max(1, st.total_trades)
        recent_losses = sum(1 for r in st.recent_results if r < 0)
        recent_ratio = recent_losses / max(1, len(st.recent_results))
        penalty = 0.0
        if win_rate < 0.3 and st.total_trades >= 3:
            penalty += 0.4
        if recent_ratio >= 0.67:
            penalty += 0.4
        if st.avg_r < -0.5:
            penalty += 0.2
        return min(1.0, penalty)

    def eligible_symbols(
        self,
        all_symbols: list[str],
        open_positions: dict[str, PositionState],
        equity: Decimal,
    ) -> list[str]:
        """Pre-filter: remove symbols that risk will always reject."""
        if self.kill_switched or self.global_safe_mode:
            return []
        if len(open_positions) >= self.config.max_concurrent_positions:
            return []
        if self.in_cooldown():
            return []

        open_syms = set(open_positions.keys())
        total_notional = sum(ps.size * ps.entry_price for ps in open_positions.values())
        notional_full = equity > 0 and total_notional >= equity * self.config.max_notional_pct
        daily_loss_exceeded = (
            equity > 0
            and abs(self._daily_pnl / equity) >= self.config.max_daily_loss_pct
        )
        if notional_full or daily_loss_exceeded:
            return []

        eligible: list[str] = []
        for s in all_symbols:
            if s in open_syms:
                continue
            if self.symbol_in_cooldown(s):
                continue
            sym_exp = self._symbol_exposure.get(s, Decimal("0"))
            if equity > 0 and sym_exp > 0 and sym_exp >= equity * self.config.max_per_symbol_exposure_pct:
                continue
            eligible.append(s)
        return eligible

    def can_open(
        self,
        candidate: Candidate,
        open_positions: dict[str, PositionState],
        open_risk: Decimal,
        corr_to_portfolio: float,
        portfolio_risk_cap: Optional[Decimal] = None,
        equity: Optional[Decimal] = None,
    ) -> tuple[bool, str]:
        if self.kill_switched:
            return False, "kill_switched"
        if self.global_safe_mode:
            return False, "safe_mode"
        if candidate.symbol in open_positions:
            return False, "duplicate_symbol"
        if len(open_positions) >= self.config.max_concurrent_positions:
            return False, "max_positions_reached"
        if corr_to_portfolio > 0.80:
            return False, "correlation_too_high"
        cap = portfolio_risk_cap if portfolio_risk_cap is not None else self.config.portfolio_risk_cap
        if open_risk >= cap:
            return False, "portfolio_risk_cap"
        if self.in_cooldown():
            return False, "loss_cooldown"
        if equity and equity > 0:
            total_notional = sum(
                ps.size * ps.entry_price for ps in open_positions.values()
            )
            if total_notional >= equity * self.config.max_notional_pct:
                return False, "max_notional"
            sym_notional = self._symbol_exposure.get(candidate.symbol, Decimal("0"))
            if sym_notional > 0 and sym_notional >= equity * self.config.max_per_symbol_exposure_pct:
                return False, "per_symbol_exposure"
            daily_loss_pct = abs(self._daily_pnl / equity) if equity > 0 else Decimal("0")
            if daily_loss_pct >= self.config.max_daily_loss_pct:
                return False, "max_daily_loss"
        return True, "ok"

    def record_entry(self, symbol: str, notional: Decimal) -> None:
        self._symbol_exposure[symbol] = self._symbol_exposure.get(symbol, Decimal("0")) + notional

    def record_exit(self, symbol: str, notional: Decimal) -> None:
        current = self._symbol_exposure.get(symbol, Decimal("0"))
        self._symbol_exposure[symbol] = max(Decimal("0"), current - notional)

    def corr_penalty(self, corr: float) -> float:
        if corr <= 0.60:
            return 0.0
        if corr <= 0.80:
            return 0.5
        return 1.0

    def compute_stop(self, entry_price: Decimal, atr_4h: Decimal, meta: SymbolMeta) -> Decimal:
        stop = entry_price - self.config.stop_atr_multiplier * atr_4h
        return round_to_increment(stop, meta.price_increment)

    def size_position(
        self,
        equity: Decimal,
        entry_price: Decimal,
        stop_price: Decimal,
        meta: SymbolMeta,
        risk_fraction: Optional[Decimal] = None,
        existing_notional: Optional[Decimal] = None,
    ) -> Decimal:
        risk_per_unit = entry_price - stop_price
        if risk_per_unit <= 0:
            return Decimal("0")
        rf = risk_fraction if risk_fraction is not None else self.config.risk_per_trade
        raw = (equity * rf) / risk_per_unit
        size = floor_to_increment(raw, meta.base_increment)

        if existing_notional is not None and equity > 0:
            headroom = equity * self.config.max_notional_pct - existing_notional
            if headroom <= 0:
                return Decimal("0")
            max_size_notional = headroom / entry_price
            if size > max_size_notional:
                size = floor_to_increment(max_size_notional, meta.base_increment)

        if size < meta.base_min_size:
            size = floor_to_increment(meta.base_min_size, meta.base_increment)
        if size > meta.base_max_size:
            size = floor_to_increment(meta.base_max_size, meta.base_increment)

        if entry_price * size < meta.min_funds:
            min_size = floor_to_increment((meta.min_funds / entry_price), meta.base_increment)
            size = max(size, min_size)

        return size

    def validate_order(self, price: Optional[Decimal], size: Decimal, meta: SymbolMeta) -> tuple[bool, str]:
        if size < meta.base_min_size or size > meta.base_max_size:
            return False, "size_out_of_range"
        if (size / meta.base_increment) % 1 != 0:
            return False, "size_increment"
        if price is not None and (price / meta.price_increment) % 1 != 0:
            return False, "price_increment"
        notional = (price or Decimal("0")) * size
        if price and notional < meta.min_funds:
            return False, "min_funds"
        return True, "ok"

    def trigger_kill_switch(self) -> None:
        self.kill_switched = True
        self.global_safe_mode = True

    def mark_realized_pnl(self, pnl: Decimal) -> None:
        from datetime import datetime, timezone

        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        if self._daily_pnl_date != today:
            self._daily_pnl = Decimal("0")
            self._daily_pnl_date = today
        self._daily_pnl += pnl

        if pnl < 0:
            self._consecutive_losses += 1
            if self._consecutive_losses >= self.config.consecutive_loss_cooldown:
                self._cooldown_until_ts = int(time.time() * 1000) + self.config.cooldown_seconds * 1000
                logger.warning(
                    "Cooldown activated: %d consecutive losses, pausing for %ds",
                    self._consecutive_losses, self.config.cooldown_seconds,
                )
        else:
            self._consecutive_losses = 0

    def update_equity(self, equity: Decimal, ts_ms: Optional[int] = None) -> Decimal:
        now = ts_ms if ts_ms is not None else int(time.time() * 1000)
        self._equity_history.append((now, equity))
        cutoff = now - 7 * 24 * 3600 * 1000
        self._equity_history = [(ts, eq) for ts, eq in self._equity_history if ts >= cutoff]
        if not self._equity_history:
            return Decimal("0")
        peak = max(eq for _, eq in self._equity_history)
        self._equity_peak_7d = peak
        return equity - peak

    def now_ms(self) -> int:
        return int(time.time() * 1000)
