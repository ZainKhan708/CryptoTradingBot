from __future__ import annotations

import logging
import time
from typing import Optional

from bot.config import Config
from bot.models import Candidate, FeatureVector, Regime, SetupState

logger = logging.getLogger(__name__)


class SignalEngine:
    def __init__(self, config: Optional[Config] = None):
        self.config = config or Config()
        self.armed: dict[str, SetupState] = {}

    def scan(self, feature_map: dict[str, FeatureVector], regime: Regime) -> list[Candidate]:
        out: list[Candidate] = []
        if regime == Regime.CRASH:
            return out
        for symbol, f in feature_map.items():
            c, _ = self.evaluate_symbol(f, regime)
            if c:
                out.append(c)
        return out

    def evaluate_symbol(self, f: FeatureVector, regime: Regime) -> tuple[Optional[Candidate], str]:
        if regime == Regime.CRASH:
            return None, "regime_crash"

        a = self._archetype_a(f, regime)
        if a:
            return a, "accepted_archetype_a"
        b = self._archetype_b(f, regime)
        if b:
            return b, "accepted_archetype_b"
        c = self._archetype_c(f, regime)
        if c:
            return c, "accepted_archetype_c"

        ok_a, reason_a = self._check_archetype_a(f, regime)
        ok_b, reason_b = self._check_archetype_b(f, regime)
        ok_c, reason_c = self._check_archetype_c(f, regime)
        return None, f"a:{reason_a}|b:{reason_b}|c:{reason_c}"

    # ---- Setup→Trigger split ----

    def check_setups(self, feature_map: dict[str, FeatureVector], regime: Regime) -> dict[str, SetupState]:
        """Stage 1: check slow-changing setup conditions, return newly armed symbols."""
        now = int(time.time() * 1000)
        max_age_ms = self.config.max_armed_age_seconds * 1000

        expired = [s for s, st in self.armed.items() if (now - st.armed_ts) > max_age_ms]
        for s in expired:
            del self.armed[s]

        for symbol, f in feature_map.items():
            if symbol in self.armed:
                continue

            setup_a = self._setup_a(f, regime)
            if setup_a[0]:
                self.armed[symbol] = SetupState(
                    symbol=symbol, archetype="A", armed_ts=now,
                    setup_conditions=setup_a[1],
                    trigger_level=f.donchian_high_20_4h,
                )
                continue

            setup_b = self._setup_b(f, regime)
            if setup_b[0]:
                self.armed[symbol] = SetupState(
                    symbol=symbol, archetype="B", armed_ts=now,
                    setup_conditions=setup_b[1],
                    trigger_level=f.ema20_1h,
                )
                continue

            setup_c = self._setup_c(f, regime)
            if setup_c[0]:
                self.armed[symbol] = SetupState(
                    symbol=symbol, archetype="C", armed_ts=now,
                    setup_conditions=setup_c[1],
                    trigger_level=f.ema20_1h,
                )

        return dict(self.armed)

    def _confirmation_score(self, f: FeatureVector) -> float:
        """0.0 to 1.0 — how many confirmation factors are present."""
        score = 0.0
        checks = 0
        checks += 1
        if f.vol_surge_ratio >= self.config.vol_surge_threshold:
            score += 1.0
        checks += 1
        if f.ofi_5m > 0.05:
            score += 1.0
        checks += 1
        if f.higher_low_5m:
            score += 1.0
        checks += 1
        if f.close_5m > 0 and f.close_5m > f.ema20_1h:
            score += 1.0
        return score / max(1, checks)

    def check_triggers(self, feature_map: dict[str, FeatureVector], regime: Regime) -> list[Candidate]:
        """Stage 2: check momentary triggers on armed symbols only."""
        now = int(time.time() * 1000)
        fired: list[Candidate] = []
        disarm: list[str] = []

        for symbol, setup in list(self.armed.items()):
            f = feature_map.get(symbol)
            if not f:
                continue
            setup.trigger_checks += 1
            setup.last_trigger_ts = now

            candidate: Optional[Candidate] = None
            if setup.archetype == "A":
                if self._trigger_a(f, regime):
                    candidate = Candidate(symbol=f.symbol, archetype="A", features=f,
                                          breakout_level=f.donchian_high_20_4h, entry_mid=f.close_1h,
                                          confirmation_score=self._confirmation_score(f))
            elif setup.archetype == "B":
                if self._trigger_b(f, regime):
                    candidate = Candidate(symbol=f.symbol, archetype="B", features=f,
                                          breakout_level=f.ema20_1h, entry_mid=f.close_1h,
                                          confirmation_score=self._confirmation_score(f))
            elif setup.archetype == "C":
                if self._trigger_c(f, regime):
                    candidate = Candidate(symbol=f.symbol, archetype="C", features=f,
                                          breakout_level=f.ema20_1h, entry_mid=f.close_1h,
                                          confirmation_score=self._confirmation_score(f))

            if candidate:
                fired.append(candidate)
                disarm.append(symbol)

        for s in disarm:
            self.armed.pop(s, None)

        return fired

    # ---- Setup conditions (slow-changing, can be true for hours) ----

    def _setup_a(self, f: FeatureVector, regime: Regime) -> tuple[bool, dict[str, bool]]:
        conditions = {
            "trend_aligned": self._trend_ok(f),
            "volatility_ok": 0.005 <= f.atr_4h_ratio <= 0.12,
            "liquidity_ok": f.spread_bps <= self._spread_cap(regime) and f.depth_50bps >= self._depth_min(),
        }
        return all(conditions.values()), conditions

    def _setup_b(self, f: FeatureVector, regime: Regime) -> tuple[bool, dict[str, bool]]:
        conditions = {
            "trend_aligned": self._trend_ok(f),
            "liquidity_ok": f.spread_bps <= self._spread_cap(regime) and f.depth_50bps >= self._depth_min(),
            "pullback_zone": f.low_1h >= (f.ema50_4h - 0.25 * f.atr_4h),
        }
        return all(conditions.values()), conditions

    def _setup_c(self, f: FeatureVector, regime: Regime) -> tuple[bool, dict[str, bool]]:
        bullish_tfs = sum([f.r_1h > 0, f.r_4h > 0, f.r_24h > 0, f.r_3d > 0, f.r_7d > 0])
        conditions = {
            "trend_aligned_soft": self._trend_ok_soft(f),
            "multi_tf_momentum": bullish_tfs >= 3,
            "liquidity_ok": f.spread_bps <= self._spread_cap(regime) and f.depth_50bps >= self._depth_min(),
            "volatility_ok": 0.008 <= f.atr_4h_ratio <= 0.10,
        }
        return all(conditions.values()), conditions

    # ---- Trigger conditions (momentary, with confirmation) ----

    def _volume_confirmed(self, f: FeatureVector) -> bool:
        if not self.config.breakout_close_confirm:
            return True
        return f.vol_surge_ratio >= self.config.vol_surge_threshold

    def _trigger_a(self, f: FeatureVector, regime: Regime) -> bool:
        breakout_level = f.donchian_high_20_4h
        near_breakout_tol = 0.25 * f.atr_4h
        max_chase = 0.75 * f.atr_4h
        if f.close_1h < breakout_level - near_breakout_tol:
            return False
        if f.ofi_5m < -0.15:
            return False
        if f.close_1h > breakout_level and (f.close_1h - breakout_level) > max_chase:
            return False
        if self.config.breakout_close_confirm:
            if f.close_5m > 0 and f.close_5m < breakout_level:
                return False
        if not self._volume_confirmed(f):
            return False
        return True

    def _trigger_b(self, f: FeatureVector, regime: Regime) -> bool:
        pullback_depth = (f.ema20_4h - f.low_1h) / max(f.atr_4h, 1e-9)
        if pullback_depth > 1.5:
            return False
        if f.close_1h < f.ema20_1h:
            return False
        if f.ofi_5m < -0.15:
            return False
        if self.config.pullback_higher_low_confirm and not f.higher_low_5m:
            return False
        if not self._volume_confirmed(f):
            return False
        return True

    def _trigger_c(self, f: FeatureVector, regime: Regime) -> bool:
        if f.close_1h <= f.ema20_1h:
            return False
        if f.ofi_5m < -0.20:
            return False
        if not self._volume_confirmed(f):
            return False
        return True

    # ---- Original combined checks (kept for backward compat + full eval fallback) ----

    def _trend_ok(self, f: FeatureVector) -> bool:
        return f.close_4h > f.ema50_4h and f.ema20_4h > f.ema50_4h and f.ema50_4h > 0

    def _trend_ok_soft(self, f: FeatureVector) -> bool:
        return f.close_4h > f.ema50_4h and f.ema50_4h > 0

    def _depth_min(self) -> float:
        return float(self.config.min_depth_50bps)

    def _spread_cap(self, regime: Regime) -> float:
        return float(self.config.max_spread_bps_trend if regime == Regime.TREND else self.config.max_spread_bps)

    def _check_archetype_a(self, f: FeatureVector, regime: Regime) -> tuple[bool, str]:
        if not self._trend_ok(f):
            return False, "trend_not_aligned"
        breakout_level = f.donchian_high_20_4h
        near_breakout_tol = 0.25 * f.atr_4h
        max_chase = 0.75 * f.atr_4h
        spread_cap = self._spread_cap(regime)
        depth_min = self._depth_min()

        if f.close_1h < breakout_level - near_breakout_tol:
            return False, "breakout_not_triggered"
        if not (0.005 <= f.atr_4h_ratio <= 0.12):
            return False, "atr_ratio_out_of_range"
        if f.spread_bps > spread_cap:
            return False, "spread_too_wide"
        if f.depth_50bps < depth_min:
            return False, "depth_too_shallow"
        if f.ofi_5m < -0.15:
            return False, "ofi_too_negative"
        if f.close_1h > breakout_level and (f.close_1h - breakout_level) > max_chase:
            return False, "chase_guard"
        return True, "ok"

    def _archetype_a(self, f: FeatureVector, regime: Regime) -> Optional[Candidate]:
        ok, _ = self._check_archetype_a(f, regime)
        if not ok:
            return None
        return Candidate(symbol=f.symbol, archetype="A", features=f, breakout_level=f.donchian_high_20_4h, entry_mid=f.close_1h)

    def _check_archetype_b(self, f: FeatureVector, regime: Regime) -> tuple[bool, str]:
        if not self._trend_ok(f):
            return False, "trend_not_aligned"
        pullback_depth = (f.ema20_4h - f.low_1h) / max(f.atr_4h, 1e-9)
        deep_break_limit = f.ema50_4h - 0.25 * f.atr_4h
        spread_cap = self._spread_cap(regime)
        depth_min = self._depth_min()

        if f.low_1h < deep_break_limit:
            return False, "deep_break_below_limit"
        if pullback_depth > 1.5:
            return False, "pullback_too_deep"
        if f.close_1h < f.ema20_1h:
            return False, "reclaim_missing"
        if f.spread_bps > spread_cap:
            return False, "spread_too_wide"
        if f.depth_50bps < depth_min:
            return False, "depth_too_shallow"
        if f.ofi_5m < -0.15:
            return False, "ofi_too_negative"
        return True, "ok"

    def _archetype_b(self, f: FeatureVector, regime: Regime) -> Optional[Candidate]:
        ok, _ = self._check_archetype_b(f, regime)
        if not ok:
            return None
        return Candidate(symbol=f.symbol, archetype="B", features=f, breakout_level=f.ema20_1h, entry_mid=f.close_1h)

    def _check_archetype_c(self, f: FeatureVector, regime: Regime) -> tuple[bool, str]:
        if not self._trend_ok_soft(f):
            return False, "trend_not_aligned"
        spread_cap = self._spread_cap(regime)
        depth_min = self._depth_min()

        bullish_tfs = sum([f.r_1h > 0, f.r_4h > 0, f.r_24h > 0, f.r_3d > 0, f.r_7d > 0])
        if bullish_tfs < 3:
            return False, "momentum_too_weak"
        if f.close_1h <= f.ema20_1h:
            return False, "below_ema20"
        if not (0.008 <= f.atr_4h_ratio <= 0.10):
            return False, "atr_ratio_out_of_range"
        if f.spread_bps > spread_cap:
            return False, "spread_too_wide"
        if f.depth_50bps < depth_min:
            return False, "depth_too_shallow"
        if f.ofi_5m < -0.20:
            return False, "ofi_too_negative"
        return True, "ok"

    def _archetype_c(self, f: FeatureVector, regime: Regime) -> Optional[Candidate]:
        ok, _ = self._check_archetype_c(f, regime)
        if not ok:
            return None
        return Candidate(symbol=f.symbol, archetype="C", features=f, breakout_level=f.ema20_1h, entry_mid=f.close_1h)
