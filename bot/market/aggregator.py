from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass
from decimal import Decimal
from statistics import mean
from typing import Optional

from bot.models import FeatureVector, Regime
from bot.market.orderbook import OrderBookBuilder


@dataclass
class Candle:
    ts: int
    open: float
    high: float
    low: float
    close: float


class MarketDataAggregator:
    def __init__(self, book_builder: OrderBookBuilder):
        self.book_builder = book_builder
        self.candles_1h: dict[str, deque[Candle]] = {}
        self.candles_4h: dict[str, deque[Candle]] = {}
        self.candles_1d: dict[str, deque[Candle]] = {}
        self.candles_5m: dict[str, deque[Candle]] = {}
        self.trades_1m: dict[str, deque[tuple[int, float, float, int, int]]] = {}
        self.volume_5m: dict[str, deque[float]] = {}

    def add_candle(self, symbol: str, timeframe: str, candle: Candle) -> None:
        lookup = {"1h": self.candles_1h, "4h": self.candles_4h, "1d": self.candles_1d, "5m": self.candles_5m}[timeframe]
        q = lookup.setdefault(symbol, deque(maxlen=600))
        q.append(candle)

    def set_candles(self, symbol: str, timeframe: str, candles: list[Candle]) -> None:
        lookup = {"1h": self.candles_1h, "4h": self.candles_4h, "1d": self.candles_1d, "5m": self.candles_5m}[timeframe]
        q = deque(candles[-600:], maxlen=600)
        lookup[symbol] = q

    def on_trade(self, msg: dict) -> None:
        data = msg.get("data", {})
        symbol = data.get("symbol")
        if not symbol:
            return
        ts = int(data.get("time", int(time.time() * 1000)))
        side = data.get("side", "buy")
        size = float(data.get("size", 0))
        price = float(data.get("price", 0))
        buy_v = size if side == "buy" else 0.0
        sell_v = size if side == "sell" else 0.0
        buy_c = 1 if side == "buy" else 0
        sell_c = 1 if side == "sell" else 0
        self.trades_1m.setdefault(symbol, deque(maxlen=120)).append((ts, buy_v, sell_v, buy_c, sell_c))

        self._update_5m_candle(symbol, ts, price, size)

        if symbol not in self.candles_1h:
            c = Candle(ts=ts, open=price, high=price, low=price, close=price)
            self.add_candle(symbol, "1h", c)
            self.add_candle(symbol, "4h", c)
            self.add_candle(symbol, "1d", c)

    def _update_5m_candle(self, symbol: str, ts: int, price: float, size: float) -> None:
        bucket = (ts // 300_000) * 300_000
        q = self.candles_5m.setdefault(symbol, deque(maxlen=600))
        if q and q[-1].ts == bucket:
            c = q[-1]
            q[-1] = Candle(ts=bucket, open=c.open, high=max(c.high, price),
                           low=min(c.low, price), close=price)
        else:
            if q and q[-1].ts < bucket:
                vol_q = self.volume_5m.setdefault(symbol, deque(maxlen=200))
                vol_q.append(size)
            q.append(Candle(ts=bucket, open=price, high=price, low=price, close=price))
        vol_q = self.volume_5m.setdefault(symbol, deque(maxlen=200))
        if vol_q:
            vol_q[-1] = (vol_q[-1] if isinstance(vol_q[-1], float) else 0.0) + size
        else:
            vol_q.append(size)

    def on_bbo(self, msg: dict) -> None:
        data = msg.get("data", {})
        symbol = data.get("symbol")
        if not symbol:
            return
        price = float(data.get("price", 0) or 0)
        if price > 0 and symbol in self.candles_1h:
            q = self.candles_1h[symbol]
            if q:
                q[-1] = Candle(ts=q[-1].ts, open=q[-1].open, high=max(q[-1].high, price), low=min(q[-1].low, price), close=price)

    @staticmethod
    def _ema(vals: list[float], period: int) -> float:
        if not vals:
            return 0.0
        a = 2 / (period + 1)
        ema = vals[0]
        for v in vals[1:]:
            ema = a * v + (1 - a) * ema
        return ema

    @staticmethod
    def _atr(candles: list[Candle], period: int = 14) -> float:
        if len(candles) < period + 1:
            return 0.0
        trs: list[float] = []
        for i in range(1, len(candles)):
            c = candles[i]
            prev = candles[i - 1]
            tr = max(c.high - c.low, abs(c.high - prev.close), abs(c.low - prev.close))
            trs.append(tr)
        if len(trs) < period:
            return 0.0
        out = sum(trs[:period]) / period
        alpha = 1 / period
        for tr in trs[period:]:
            out = (1 - alpha) * out + alpha * tr
        return out

    @staticmethod
    def _adx(candles: list[Candle], period: int = 14) -> float:
        if len(candles) < period + 2:
            return 0.0
        plus_dm: list[float] = []
        minus_dm: list[float] = []
        trs: list[float] = []
        for i in range(1, len(candles)):
            c = candles[i]
            p = candles[i - 1]
            up = c.high - p.high
            down = p.low - c.low
            plus_dm.append(up if up > down and up > 0 else 0.0)
            minus_dm.append(down if down > up and down > 0 else 0.0)
            trs.append(max(c.high - c.low, abs(c.high - p.close), abs(c.low - p.close)))

        tr_s = sum(trs[:period])
        p_s = sum(plus_dm[:period])
        m_s = sum(minus_dm[:period])
        dxs: list[float] = []
        for i in range(period, len(trs)):
            tr_s = tr_s - (tr_s / period) + trs[i]
            p_s = p_s - (p_s / period) + plus_dm[i]
            m_s = m_s - (m_s / period) + minus_dm[i]
            if tr_s <= 1e-12:
                dxs.append(0.0)
                continue
            p_di = 100.0 * (p_s / tr_s)
            m_di = 100.0 * (m_s / tr_s)
            denom = p_di + m_di
            dxs.append(0.0 if denom <= 1e-12 else 100.0 * abs(p_di - m_di) / denom)
        if not dxs:
            return 0.0
        adx = sum(dxs[:period]) / min(period, len(dxs))
        for dx in dxs[period:]:
            adx = ((adx * (period - 1)) + dx) / period
        return adx

    def _logret(self, closes: list[float], n: int) -> float:
        if len(closes) <= n:
            return 0.0
        return math.log(max(closes[-1], 1e-9) / max(closes[-1 - n], 1e-9))

    def _combined_candles(self, symbols: list[str], timeframe: str, min_len: int) -> list[Candle]:
        source = {"1h": self.candles_1h, "4h": self.candles_4h, "1d": self.candles_1d}[timeframe]
        series = [list(source.get(s, [])) for s in symbols if len(source.get(s, [])) >= min_len]
        if not series:
            return []
        l = min(len(s) for s in series)
        out: list[Candle] = []
        for i in range(-l, 0):
            cs = [s[i] for s in series]
            out.append(
                Candle(
                    ts=cs[0].ts,
                    open=mean([c.open for c in cs]),
                    high=mean([c.high for c in cs]),
                    low=mean([c.low for c in cs]),
                    close=mean([c.close for c in cs]),
                )
            )
        return out

    def compute_regime_metrics(self, proxy_symbols: list[str], breadth_symbols: list[str]) -> dict[str, float]:
        c4h = self._combined_candles(proxy_symbols, "4h", min_len=22)
        c1h = self._combined_candles(proxy_symbols, "1h", min_len=30)
        if len(c4h) < 22 or len(c1h) < 26:
            return {
                "mkt_ret_4h": 0.0,
                "mkt_ret_24h": 0.0,
                "mkt_vol_z": 0.0,
                "breadth_24h": 0.5,
                "ema20": 0.0,
                "ema50": 0.0,
                "adx_4h": 0.0,
            }

        close4 = [c.close for c in c4h]
        close1 = [c.close for c in c1h]
        mkt_ret_4h = self._logret(close1, 4)
        mkt_ret_24h = self._logret(close1, 24)
        ema20 = self._ema(close4[-80:], 20)
        ema50 = self._ema(close4[-80:], 50)
        adx_4h = self._adx(c4h[-120:], 14)

        returns_1h = [math.log(max(close1[i], 1e-9) / max(close1[i - 1], 1e-9)) for i in range(1, len(close1))]
        recent = returns_1h[-24:] if len(returns_1h) >= 24 else returns_1h
        hist_window = 24 * 30
        hist = returns_1h[-hist_window:] if len(returns_1h) >= hist_window else returns_1h
        if recent and hist:
            rv_recent = (sum((x - mean(recent)) ** 2 for x in recent) / max(1, len(recent))) ** 0.5
            rolling_rv = []
            if len(hist) >= 24:
                for i in range(24, len(hist) + 1):
                    w = hist[i - 24 : i]
                    rolling_rv.append((sum((x - mean(w)) ** 2 for x in w) / 24) ** 0.5)
            mu = mean(rolling_rv) if rolling_rv else rv_recent
            sd = ((sum((x - mu) ** 2 for x in rolling_rv) / max(1, len(rolling_rv))) ** 0.5) if rolling_rv else 1.0
            mkt_vol_z = 0.0 if sd <= 1e-12 else (rv_recent - mu) / sd
        else:
            mkt_vol_z = 0.0

        breadth_vals: list[float] = []
        for s in breadth_symbols:
            c = list(self.candles_1h.get(s, []))
            if len(c) < 25:
                continue
            p = [x.close for x in c]
            breadth_vals.append(1.0 if self._logret(p, 24) > 0 else 0.0)
        breadth_24h = mean(breadth_vals) if breadth_vals else 0.5

        return {
            "mkt_ret_4h": mkt_ret_4h,
            "mkt_ret_24h": mkt_ret_24h,
            "mkt_vol_z": mkt_vol_z,
            "breadth_24h": breadth_24h,
            "ema20": ema20,
            "ema50": ema50,
            "adx_4h": adx_4h,
        }

    def max_corr_with_open_positions(self, candidate: str, open_symbols: list[str], lookback_hours: int = 48) -> float:
        if not open_symbols:
            return 0.0
        c = list(self.candles_1h.get(candidate, []))
        min_candles = min(lookback_hours, 24) + 1
        if len(c) < min_candles:
            return 0.0
        avail = min(len(c) - 1, lookback_hours)
        cx = [math.log(c[i].close / c[i - 1].close) for i in range(1, len(c))]
        cx = cx[-avail:]

        def _corr(a: list[float], b: list[float]) -> float:
            n = min(len(a), len(b))
            if n < 8:
                return 0.0
            a = a[-n:]
            b = b[-n:]
            ma = mean(a)
            mb = mean(b)
            cov = sum((a[i] - ma) * (b[i] - mb) for i in range(n)) / n
            va = sum((x - ma) ** 2 for x in a) / n
            vb = sum((x - mb) ** 2 for x in b) / n
            if va <= 1e-12 or vb <= 1e-12:
                return 0.0
            return cov / ((va ** 0.5) * (vb ** 0.5))

        m = 0.0
        for s in open_symbols:
            os_candles = list(self.candles_1h.get(s, []))
            if len(os_candles) < min_candles:
                m = max(m, 0.5)
                continue
            ox = [math.log(os_candles[i].close / os_candles[i - 1].close) for i in range(1, len(os_candles))]
            m = max(m, _corr(cx, ox))
        return m

    def _ofi(self, symbol: str, mins: int) -> tuple[float, float]:
        data = self.trades_1m.get(symbol)
        if not data:
            return 0.0, 0.0
        cutoff = int(time.time() * 1000) - mins * 60_000
        rel = [x for x in data if x[0] >= cutoff]
        if not rel:
            return 0.0, 0.0
        buy_v = sum(x[1] for x in rel)
        sell_v = sum(x[2] for x in rel)
        buy_c = sum(x[3] for x in rel)
        sell_c = sum(x[4] for x in rel)
        ofi = (buy_v - sell_v) / (buy_v + sell_v + 1e-9)
        cfi = (buy_c - sell_c) / (buy_c + sell_c + 1e-9)
        return ofi, cfi

    def volume_surge(self, symbol: str) -> tuple[float, float, float]:
        """Returns (current_5m_vol, median_2h_vol, surge_ratio)."""
        vols = list(self.volume_5m.get(symbol, []))
        if not vols:
            return 0.0, 0.0, 0.0
        current = vols[-1] if isinstance(vols[-1], (int, float)) else 0.0
        window = [v for v in vols[:-1] if isinstance(v, (int, float))]
        lookback = window[-24:] if len(window) >= 24 else window
        if not lookback:
            return current, 0.0, 0.0
        median_vol = sorted(lookback)[len(lookback) // 2]
        ratio = current / max(median_vol, 1e-9)
        return current, median_vol, ratio

    def higher_low_5m(self, symbol: str) -> tuple[bool, float, float]:
        """Check if last two 5m candles form a higher-low pattern."""
        c5m = list(self.candles_5m.get(symbol, []))
        if len(c5m) < 3:
            return False, 0.0, 0.0
        prev_low = c5m[-2].low
        prev_prev_low = c5m[-3].low
        return prev_low > prev_prev_low, c5m[-1].close, prev_low

    def close_5m(self, symbol: str) -> float:
        c5m = list(self.candles_5m.get(symbol, []))
        if not c5m:
            return 0.0
        return c5m[-1].close

    def build_features(self, symbol: str, regime: Regime, feed_health: float, rate_limit_stress: float) -> Optional[FeatureVector]:
        c1h = list(self.candles_1h.get(symbol, []))
        c4h = list(self.candles_4h.get(symbol, []))
        if len(c1h) < 30 or len(c4h) < 22:
            return None

        close_1h = [c.close for c in c1h]
        close_4h = [c.close for c in c4h]
        ema20_4h = self._ema(close_4h[-80:], 20)
        ema50_4h = self._ema(close_4h[-80:], 50)
        ema20_1h = self._ema(close_1h[-80:], 20)
        atr_4h = self._atr(c4h[-120:], 14)
        if close_4h[-1] <= 0:
            return None

        spread = float(self.book_builder.spread_bps(symbol))
        bid50, ask50 = self.book_builder.depth_within_bps(symbol, Decimal("50"))
        bid100, ask100 = self.book_builder.depth_within_bps(symbol, Decimal("100"))
        ofi5, tci5 = self._ofi(symbol, 5)
        ofi15, _ = self._ofi(symbol, 15)

        returns = [math.log(close_1h[i] / close_1h[i - 1]) for i in range(1, len(close_1h))]
        rv48 = (sum((x - (sum(returns[-48:]) / 48 if len(returns) >= 48 else 0)) ** 2 for x in returns[-48:]) / max(1, min(48, len(returns)))) ** 0.5

        donchian = max(c.high for c in c4h[-11:-1]) if len(c4h) >= 11 else max(c.high for c in c4h[:-1])

        vol_5m, vol_5m_med, vol_surge_ratio = self.volume_surge(symbol)
        hl_ok, close5m, prev_low5m = self.higher_low_5m(symbol)
        c5m_list = list(self.candles_5m.get(symbol, []))
        low5m = c5m_list[-1].low if c5m_list else 0.0

        now = int(time.time() * 1000)
        return FeatureVector(
            symbol=symbol,
            ts=now,
            r_1h=self._logret(close_1h, 1),
            r_4h=self._logret(close_1h, 4),
            r_24h=self._logret(close_1h, 24),
            r_3d=self._logret(close_1h, 72),
            r_7d=self._logret(close_1h, 168),
            atr_4h=atr_4h,
            atr_4h_ratio=atr_4h / close_4h[-1],
            vol_z=rv48,
            spread_bps=spread,
            depth_50bps=float(min(bid50, ask50)),
            depth_100bps=float(min(bid100, ask100)),
            slippage_est=float(self.book_builder.slippage_estimate_bps(symbol, "buy", Decimal("100"))),
            ofi_5m=ofi5,
            ofi_15m=ofi15,
            trade_intensity_5m=tci5,
            feed_health=feed_health,
            rate_limit_stress=rate_limit_stress,
            ema20_4h=ema20_4h,
            ema50_4h=ema50_4h,
            ema20_1h=ema20_1h,
            donchian_high_20_4h=donchian,
            close_1h=close_1h[-1],
            close_4h=close_4h[-1],
            low_1h=c1h[-1].low,
            regime=regime,
            vol_5m=vol_5m,
            vol_5m_median_2h=vol_5m_med,
            vol_surge_ratio=vol_surge_ratio,
            close_5m=close5m if close5m else (c5m_list[-1].close if c5m_list else 0.0),
            low_5m=low5m,
            prev_low_5m=prev_low5m,
            higher_low_5m=hl_ok,
        )
