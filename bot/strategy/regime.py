from __future__ import annotations

from dataclasses import dataclass

from bot.models import Regime


@dataclass
class RegimeMetrics:
    mkt_ret_4h: float
    mkt_ret_24h: float
    mkt_vol_z: float
    breadth_24h: float
    ema20: float
    ema50: float
    adx_4h: float


class RegimeEngine:
    def __init__(self):
        self._current = Regime.CHOP

    def classify(self, m: RegimeMetrics) -> Regime:
        crash = m.mkt_ret_24h <= -0.08 or m.mkt_ret_4h <= -0.04 or m.mkt_vol_z >= 2.5
        if crash:
            self._current = Regime.CRASH
            return self._current
        trend = m.ema20 > m.ema50 and (m.ema50 > 0) and m.adx_4h >= 22 and m.breadth_24h >= 0.55
        if trend:
            self._current = Regime.TREND
            return self._current
        chop = m.adx_4h < 18 and abs(m.ema20 - m.ema50) / max(m.ema50, 1e-9) < 0.01 and 0.45 <= m.breadth_24h <= 0.55
        self._current = Regime.CHOP if chop else Regime.TREND
        return self._current

    def get_current(self) -> Regime:
        return self._current
