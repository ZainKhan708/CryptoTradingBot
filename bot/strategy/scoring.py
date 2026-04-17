from __future__ import annotations

import math
from statistics import mean, pstdev

from bot.models import Candidate, RankedCandidate


class ScoringEngine:
    @staticmethod
    def _sigmoid(z: float) -> float:
        return 1 / (1 + math.exp(-max(-3.0, min(3.0, z))))

    @staticmethod
    def _z(vals: list[float], x: float) -> float:
        if len(vals) < 2:
            return 0.0
        m = mean(vals)
        s = pstdev(vals)
        if s <= 1e-9:
            return 0.0
        return (x - m) / s

    def rank(
        self,
        candidates: list[Candidate],
        corr_penalties: dict[str, float],
        ops_penalties: dict[str, float],
        symbol_penalties: dict[str, float] | None = None,
    ) -> list[RankedCandidate]:
        if not candidates:
            return []

        sym_pen = symbol_penalties or {}

        moms = [c.features.r_1h + c.features.r_4h + c.features.r_24h + c.features.r_3d + c.features.r_7d for c in candidates]
        breaks = [(c.features.close_1h - c.breakout_level) / max(c.features.atr_4h, 1e-9) for c in candidates]
        liqs = [(-c.features.spread_bps / 100.0) + (c.features.depth_50bps / 100000.0) + (c.features.depth_100bps / 200000.0) for c in candidates]
        flows = [c.features.ofi_5m + c.features.trade_intensity_5m for c in candidates]
        confirms = [c.confirmation_score for c in candidates]

        ranked: list[RankedCandidate] = []
        for i, c in enumerate(candidates):
            z_mom = self._z(moms, moms[i])
            z_break = self._z(breaks, breaks[i])
            z_liq = self._z(liqs, liqs[i])
            z_flow = self._z(flows, flows[i])

            tqs = (
                0.25 * self._sigmoid(z_mom)
                + 0.20 * self._sigmoid(z_break)
                + 0.15 * self._sigmoid(z_liq)
                + 0.15 * self._sigmoid(z_flow)
                + 0.10 * confirms[i]
                - 0.05 * corr_penalties.get(c.symbol, 0.0)
                - 0.05 * ops_penalties.get(c.symbol, 0.0)
                - 0.05 * sym_pen.get(c.symbol, 0.0)
            )
            ranked.append(RankedCandidate(candidate=c, tqs=tqs))
        return sorted(ranked, key=lambda x: x.tqs, reverse=True)

    @staticmethod
    def confidence_size_multiplier(
        tqs: float,
        floor_tqs: float = 0.40,
        elite_tqs: float = 0.70,
        size_min: float = 0.5,
        size_max: float = 1.2,
    ) -> float:
        if tqs <= floor_tqs:
            return size_min
        if tqs >= elite_tqs:
            return size_max
        t = (tqs - floor_tqs) / (elite_tqs - floor_tqs)
        return size_min + t * (size_max - size_min)
