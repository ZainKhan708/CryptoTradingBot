from __future__ import annotations

import asyncio
import logging
import time
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any, Optional

from bot.config import Config
from bot.control_center.server import ControlCenterServer
from bot.execution.engine import ExecutionEngine
from bot.execution.exchange import LiveExchangeAdapter, PaperExchangeAdapter
from bot.market.aggregator import Candle, MarketDataAggregator
from bot.market.orderbook import OrderBookBuilder
from bot.ml.pipeline import MLPipeline
from bot.models import Regime
from bot.portfolio.positions import PositionManager
from bot.reconciliation.service import ReconciliationService
from bot.risk.manager import RiskManager
from bot.services.kucoin_client import KuCoinClient
from bot.services.rate_limiter import WeightedPoolRateLimiter
from bot.services.rest_client import KuCoinRestClient
from bot.services.signer import KuCoinAuthSigner
from bot.services.storage import BotStorage
from bot.services.websocket_manager import WebSocketManager
from bot.strategy.regime import RegimeEngine, RegimeMetrics
from bot.strategy.scoring import ScoringEngine
from bot.strategy.signals import SignalEngine
from bot.strategy.universe import UniverseSelector

logger = logging.getLogger(__name__)


class TradingBotApp:
    def __init__(self, config: Config):
        self.config = config
        self.started_at = int(time.time() * 1000)

        signer = KuCoinAuthSigner(
            config.kucoin_api_key,
            config.kucoin_api_secret,
            config.kucoin_api_passphrase,
            config.kucoin_api_key_version,
        )
        self.limiter = WeightedPoolRateLimiter()
        self.rest = KuCoinRestClient(config.kucoin_base_url, self.limiter, signer)
        self.kucoin = KuCoinClient(self.rest)
        self.ws = WebSocketManager(self.kucoin)

        self.storage = BotStorage(config.storage_db_path)
        self.control_center = ControlCenterServer(
            self.storage,
            self._state_snapshot,
            self._positions_snapshot,
            host=config.control_center_host,
            port=config.control_center_port,
        )

        self.books = OrderBookBuilder()
        self.market = MarketDataAggregator(self.books)
        self.universe = UniverseSelector(config, self.books)
        self.regime = RegimeEngine()
        self.signals = SignalEngine(config)
        self.scoring = ScoringEngine()
        self.risk = RiskManager(config)

        if config.bot_mode == "live" and config.enable_live_trading:
            exchange = LiveExchangeAdapter(self.kucoin)
        else:
            exchange = PaperExchangeAdapter(config, self.books)
        self.exec = ExecutionEngine(config, exchange, self.books)
        self.pos = PositionManager(config)
        self.recon = ReconciliationService()
        self.ml = MLPipeline(storage=self.storage, enabled=config.ml_enabled,
                             min_samples=config.ml_min_samples, gate_enabled=config.ml_gate_enabled)

        self.symbol_meta: dict[str, Any] = {}
        self.all_symbols_cache: list[dict] = []
        self.current_regime = "chop"
        self.last_decision_ts = 0
        self.last_error: Optional[str] = None
        self.last_features: dict[str, Any] = {}
        self.open_trade_ids: dict[str, int] = {}
        self._candle_bootstrapped: set[str] = set()
        self._last_decision_hour: Optional[str] = None
        self._first_decision_done = False
        self._equity = Decimal("10000")

        # Stage-1 watchlist (cheap filter output)
        self._watchlist: list[str] = []
        self._watchlist_features: dict[str, Any] = {}
        self._last_opportunity_scan_ts = 0

        self.storage.add_event("startup", "info", "Bot initialized", {"mode": config.bot_mode})
        self._load_symbol_stats()
        self._restore_positions()

    # ---- Startup / Restore ----

    def _load_symbol_stats(self) -> None:
        all_stats = self.storage.all_symbol_stats()
        self.risk.load_symbol_stats(all_stats)
        logger.info("Loaded symbol stats for %d symbols", len(all_stats))

    def _restore_positions(self) -> None:
        open_trades = self.storage.get_open_trades()
        if not open_trades:
            logger.info("No open trades to restore from DB")
            return

        seen_symbols: set[str] = set()
        restored = 0
        orphaned_ids: list[int] = []

        for t in open_trades:
            symbol = t["symbol"]
            trade_id = t["id"]
            if symbol in seen_symbols:
                orphaned_ids.append(trade_id)
                logger.warning("Duplicate open trade for %s (trade_id=%d), marking as orphaned", symbol, trade_id)
                continue
            seen_symbols.add(symbol)

            entry_price = Decimal(str(t["entry_price"]))
            size = Decimal(str(t["size"]))
            atr_est = entry_price * Decimal("0.02")
            stop_price = entry_price - self.config.stop_atr_multiplier * atr_est
            regime = t.get("regime_at_entry", "chop") or "chop"

            self.pos.restore(symbol, entry_price, t["open_ts"], size, stop_price, regime=regime)
            self.open_trade_ids[symbol] = trade_id
            self.risk.record_entry(symbol, entry_price * size)
            restored += 1

        if orphaned_ids:
            for oid in orphaned_ids:
                self.storage.close_trade(oid, 0.0, 0.0, 0.0, 0, exit_reason="orphan_cleanup")
            logger.info("Closed %d orphaned duplicate trades", len(orphaned_ids))

        kept_ids = set(self.open_trade_ids.values())
        further_orphaned = self.storage.close_orphaned_trades(kept_ids)
        if further_orphaned:
            logger.info("Closed %d further orphaned trades not restored", further_orphaned)

        logger.info("Restored %d positions from DB: %s", restored, list(self.pos.positions.keys()))
        self.storage.add_event("startup", "info", "Positions restored from DB", {
            "restored": restored,
            "orphaned_closed": len(orphaned_ids) + further_orphaned,
            "symbols": list(self.pos.positions.keys()),
        })

    # ---- Snapshots for Control Center ----

    def _state_snapshot(self) -> dict[str, Any]:
        sym_cooldowns = sum(1 for s in self.risk._symbol_stats.values() if self.risk.symbol_in_cooldown(s.symbol))
        return {
            "mode": self.config.bot_mode,
            "safe_mode": self.risk.global_safe_mode,
            "kill_switched": self.risk.kill_switched,
            "regime": self.current_regime,
            "feed_health": self.risk.feed_health_score,
            "positions": len(self.pos.positions),
            "symbols_tracked": len(self.all_symbols_cache),
            "ml_enabled": self.ml.enabled,
            "ml_version": self.ml.version,
            "ml_mode": self.ml.mode,
            "ml_samples": self.ml.sample_count,
            "last_decision_ts": self.last_decision_ts,
            "started_at": self.started_at,
            "uptime_sec": int((int(time.time() * 1000) - self.started_at) / 1000),
            "last_error": self.last_error,
            "health_components": self.storage.get_kv("last_health_components"),
            "equity": float(self._equity),
            "armed_symbols": len(self.signals.armed),
            "watchlist_size": len(self._watchlist),
            "cooldown_active": self.risk.in_cooldown(),
            "symbol_cooldowns": sym_cooldowns,
        }

    def _positions_snapshot(self) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        for symbol, ps in self.pos.positions.items():
            mid = self.books.mid_price(symbol)
            mid_f = float(mid) if mid is not None else None
            entry = float(ps.entry_price)
            size = float(ps.size)
            unrealized = (mid_f - entry) * size if mid_f is not None else None
            fees = float(ps.fees_paid)
            if unrealized is not None:
                unrealized -= fees
            r_val = float(ps.r_value)
            r_mult = (mid_f - entry) / r_val if mid_f is not None and r_val != 0 else None
            result.append({
                "symbol": symbol,
                "entry_price": entry,
                "current_price": mid_f,
                "size": size,
                "initial_size": float(ps.initial_size),
                "stop_price": float(ps.stop_price),
                "r_value": r_val,
                "high_since_entry": float(ps.high_since_entry),
                "trailing_active": ps.trailing_active,
                "trailing_stop": float(ps.trailing_stop) if ps.trailing_stop else None,
                "tp2_done": ps.tp2_done,
                "tp3_done": ps.tp3_done,
                "realized_pnl": float(ps.realized_pnl),
                "unrealized_pnl": unrealized,
                "r_multiple": r_mult,
                "entry_ts": ps.entry_ts,
                "regime_at_entry": ps.regime_at_entry,
                "fees_paid": fees,
            })
        return result

    # ---- WebSocket handler ----

    async def _on_ws(self, msg: dict) -> None:
        topic = msg.get("topic", "")
        if topic.startswith("/market/level2:"):
            self.books.on_delta(msg)
            return
        if topic.startswith("/market/match:"):
            self.market.on_trade(msg)
            return
        if topic.startswith("/market/ticker:"):
            self.market.on_bbo(msg)
            return
        if topic == "/spotMarket/tradeOrders":
            self.exec.on_order_update(msg)
            return
        if topic == "/account/balance":
            self.recon.mark_balance_changed()
            return

    # ---- Data helpers ----

    async def refresh_symbol_meta(self) -> None:
        symbols = await self.kucoin.get_all_symbols()
        try:
            tickers = await self.kucoin.get_all_tickers()
            vol_by_symbol: dict[str, float] = {}
            for t in tickers:
                s = t.get("symbol")
                if not s:
                    continue
                try:
                    v = float(t.get("volValue", 0.0) or 0.0)
                except Exception:
                    v = 0.0
                vol_by_symbol[s] = v
            for s in symbols:
                sym = s.get("symbol")
                if sym in vol_by_symbol:
                    s["volValue"] = vol_by_symbol[sym]
        except Exception as exc:
            self.storage.add_event("symbols_refresh", "warn", "Failed to enrich symbols with tickers", {"error": str(exc)})
        self.all_symbols_cache = symbols

    async def refresh_books(self, symbols: list[str]) -> None:
        now_ms = int(time.time() * 1000)
        stale_ms = self.config.feed_staleness_seconds * 1000
        for s in symbols:
            b = self.books.books.get(s)
            stale = b is not None and (now_ms - b.last_update_ts) > stale_ms
            unhealthy = b is not None and (not b.is_healthy)
            needs_refresh = b is not None and b.needs_refresh and self.config.gap_auto_refresh
            if b is None or stale or unhealthy or needs_refresh:
                snap = await self.kucoin.get_l2_snapshot(s)
                self.books.seed_snapshot(s, snap)

    def _top_volume_symbols(self, max_n: int = 20) -> list[str]:
        filtered = [
            s for s in self.all_symbols_cache
            if s.get("quoteCurrency") == self.config.quote_currency and str(s.get("symbol", "")).endswith("-USDT")
        ]
        ranked = sorted(filtered, key=lambda x: float(x.get("volValue", 0.0)), reverse=True)
        return [x["symbol"] for x in ranked[:max_n]]

    async def sync_candles(self, symbols: list[str]) -> None:
        for symbol in symbols:
            try:
                rows_1h = await self.kucoin.get_candles(symbol, "1hour")
                rows_4h = await self.kucoin.get_candles(symbol, "4hour")
                rows_1d = await self.kucoin.get_candles(symbol, "1day")

                def _to_candles(rows: list[list[str]]) -> list[Candle]:
                    out: list[Candle] = []
                    for r in reversed(rows):
                        ts = int(float(r[0])) * 1000
                        out.append(Candle(ts=ts, open=float(r[1]), close=float(r[2]), high=float(r[3]), low=float(r[4])))
                    return out

                self.market.set_candles(symbol, "1h", _to_candles(rows_1h))
                self.market.set_candles(symbol, "4h", _to_candles(rows_4h))
                self.market.set_candles(symbol, "1d", _to_candles(rows_1d))
                self._candle_bootstrapped.add(symbol)
            except Exception as exc:
                self.storage.add_event(
                    "candle_sync", "warn", f"Failed candle sync for {symbol}",
                    {"symbol": symbol, "error": str(exc)},
                )

    def _feature_to_dict(self, f: Any) -> dict[str, Any]:
        return {
            "r_1h": f.r_1h, "r_4h": f.r_4h, "r_24h": f.r_24h, "r_3d": f.r_3d, "r_7d": f.r_7d,
            "atr_4h": f.atr_4h, "atr_4h_ratio": f.atr_4h_ratio, "vol_z": f.vol_z,
            "spread_bps": f.spread_bps, "depth_50bps": f.depth_50bps, "depth_100bps": f.depth_100bps,
            "slippage_est": f.slippage_est, "ofi_5m": f.ofi_5m, "ofi_15m": f.ofi_15m,
            "trade_intensity_5m": f.trade_intensity_5m, "feed_health": f.feed_health,
            "rate_limit_stress": f.rate_limit_stress,
        }

    async def _get_meta(self, symbol: str) -> Any:
        if symbol not in self.symbol_meta:
            self.symbol_meta[symbol] = await self.kucoin.get_symbol_meta(symbol)
        return self.symbol_meta[symbol]

    # ---- Stage 1: Opportunity scan (fast, every 10-20s) ----

    async def opportunity_scan(self) -> None:
        """Cheap checks to build a watchlist and arm setups."""
        now_ms = int(time.time() * 1000)
        seed_symbols = self._top_volume_symbols(max_n=30)
        if not seed_symbols:
            return

        # Pre-filter: strip symbols risk will always reject
        eligible = self.risk.eligible_symbols(seed_symbols, self.pos.positions, self._equity)
        if not eligible:
            return

        stale = self.books.symbols_needing_refresh(
            max_age_ms=self.config.feed_staleness_seconds * 1000,
        )
        if stale:
            for s in stale[:5]:
                try:
                    snap = await self.kucoin.get_l2_snapshot(s)
                    self.books.seed_snapshot(s, snap)
                except Exception:
                    pass

        watchlist: list[str] = []
        for s in eligible:
            tob = self.books.top_of_book(s)
            if not tob:
                continue
            spread = self.books.spread_bps(s)
            if spread > self.config.max_spread_bps * Decimal("2"):
                continue
            bid50, _ = self.books.depth_within_bps(s, Decimal("50"))
            if bid50 < self.config.min_depth_50bps * Decimal("0.5"):
                continue
            if self.books.is_stale(s, max_age_ms=self.config.feed_staleness_seconds * 1000):
                continue
            watchlist.append(s)
            if len(watchlist) >= self.config.max_watchlist_size:
                break

        self._watchlist = watchlist

        feature_map = {}
        for s in watchlist:
            f = self.market.build_features(s, Regime(self.current_regime), self.risk.feed_health_score, 0.0)
            if f:
                feature_map[s] = f
                self.last_features[s] = f
                self._watchlist_features[s] = f

        if feature_map:
            self.signals.check_setups(feature_map, Regime(self.current_regime))

        self._last_opportunity_scan_ts = now_ms

    # ---- Stage 2: Trigger check + Full evaluation ----

    async def decision_cycle(self) -> None:
        now = datetime.now(timezone.utc)
        slot_key = now.strftime("%Y-%m-%dT%H:") + str(now.minute // 15)
        decision_mode = "periodic_scan"
        immediate_allowed = self.config.first_decision_immediate and (not self._first_decision_done)
        if not self.config.debug_permissive_mode:
            if immediate_allowed:
                decision_mode = "startup_immediate"
            elif self._last_decision_hour == slot_key:
                return
            elif now.minute == 0:
                decision_mode = "hourly_close"
            elif now.minute % 15 == 0:
                decision_mode = "15m_scan"
            else:
                return

        logger.info("=== Decision cycle [%s] ===", decision_mode)
        seed_symbols = self._top_volume_symbols(max_n=20)
        logger.info("Top volume symbols: %d found", len(seed_symbols))
        if not seed_symbols:
            logger.warning("No USDT symbols available, skipping cycle")
            self._last_decision_hour = slot_key
            self._first_decision_done = True
            return
        await self.refresh_books(seed_symbols)
        await self.sync_candles(seed_symbols)

        candle_counts = {s: len(self.market.candles_1h.get(s, [])) for s in seed_symbols[:5]}
        logger.info("Candle counts (sample): %s", candle_counts)

        proxy = ["BTC-USDT"] + [s for s in seed_symbols if s != "BTC-USDT"][:9]
        rm = self.market.compute_regime_metrics(proxy_symbols=proxy, breadth_symbols=seed_symbols)
        logger.info("Regime metrics: ret_4h=%.4f ret_24h=%.4f vol_z=%.2f breadth=%.2f ema20=%.2f ema50=%.2f adx=%.1f",
                     rm["mkt_ret_4h"], rm["mkt_ret_24h"], rm["mkt_vol_z"], rm["breadth_24h"], rm["ema20"], rm["ema50"], rm["adx_4h"])
        regime = self.regime.classify(
            RegimeMetrics(
                mkt_ret_4h=rm["mkt_ret_4h"],
                mkt_ret_24h=rm["mkt_ret_24h"],
                mkt_vol_z=rm["mkt_vol_z"],
                breadth_24h=rm["breadth_24h"],
                ema20=rm["ema20"],
                ema50=rm["ema50"],
                adx_4h=rm["adx_4h"],
            )
        )
        self.current_regime = regime.value
        self._last_decision_hour = slot_key
        self._first_decision_done = True
        logger.info("Regime classified: %s", regime.value)

        symbols = self.universe.select(self.all_symbols_cache, regime)
        logger.info("Universe filter: %d symbols passed (from %d total)", len(symbols), len(self.all_symbols_cache))

        # Pre-filter: remove symbols that risk will always block
        eligible = self.risk.eligible_symbols(symbols, self.pos.positions, self._equity)
        pre_filtered = len(symbols) - len(eligible)
        logger.info("Portfolio pre-filter: %d eligible, %d stripped (open/cooldown/blocked)", len(eligible), pre_filtered)

        feature_map = {}
        feature_fail = 0
        for s in eligible:
            f = self.market.build_features(s, regime, self.risk.feed_health_score, 0.0)
            if f:
                feature_map[s] = f
                self.last_features[s] = f
            else:
                feature_fail += 1
        logger.info("Features built: %d symbols, %d failed", len(feature_map), feature_fail)

        # Setup→Trigger: update armed list, then check triggers
        self.signals.check_setups(feature_map, regime)
        trigger_candidates = self.signals.check_triggers(feature_map, regime)
        logger.info("Armed symbols: %d, trigger candidates: %d", len(self.signals.armed), len(trigger_candidates))

        # Also run classic full evaluation as fallback
        classic_candidates = []
        signal_reject_reasons: dict[str, str] = {}
        for symbol, f in feature_map.items():
            c, reason = self.signals.evaluate_symbol(f, regime)
            if c:
                classic_candidates.append(c)
            else:
                signal_reject_reasons[symbol] = reason
        logger.info("Classic signal scan: %d candidates, %d rejected", len(classic_candidates), len(signal_reject_reasons))
        if signal_reject_reasons:
            reason_summary: dict[str, int] = {}
            for r in signal_reject_reasons.values():
                reason_summary[r] = reason_summary.get(r, 0) + 1
            logger.info("Reject reasons: %s", reason_summary)

        for symbol, reason in signal_reject_reasons.items():
            f = feature_map[symbol]
            self.storage.add_decision(symbol, "-", 0.0, False, f"signal_reject:{reason}", self._feature_to_dict(f))

        # Merge trigger candidates with classic (deduplicate by symbol)
        seen_symbols: set[str] = set()
        candidates = []
        for c in trigger_candidates:
            if c.symbol not in seen_symbols:
                candidates.append(c)
                seen_symbols.add(c.symbol)
        for c in classic_candidates:
            if c.symbol not in seen_symbols:
                candidates.append(c)
                seen_symbols.add(c.symbol)

        open_symbols = list(self.pos.positions.keys())
        corr_to_port = {c.symbol: self.market.max_corr_with_open_positions(c.symbol, open_symbols) for c in candidates}
        corr_pen = {s: self.risk.corr_penalty(v) for s, v in corr_to_port.items()}
        ops_pen = {c.symbol: (1.0 - c.features.feed_health) for c in candidates}
        sym_pen = {c.symbol: self.risk.symbol_penalty(c.symbol) for c in candidates}
        ranked = self.scoring.rank(candidates, corr_pen, ops_pen, sym_pen)

        equity = self._equity
        open_risk = Decimal("0")
        for ps in self.pos.positions.values():
            if equity > 0:
                open_risk += (ps.r_value * ps.size) / equity
        risk_per_trade = self.config.risk_per_trade if regime == Regime.TREND else (self.config.risk_per_trade * Decimal("0.5") if regime == Regime.CHOP else Decimal("0"))
        portfolio_cap = self.config.portfolio_risk_cap if regime != Regime.CRASH else Decimal("0.02")
        logger.info("Evaluating %d ranked candidates (regime=%s, risk_per_trade=%.4f, portfolio_cap=%.4f)",
                     len(ranked), regime.value, float(risk_per_trade), float(portfolio_cap))
        accepted = 0
        for r in ranked:
            c = r.candidate
            if c.symbol not in self.symbol_meta:
                self.symbol_meta[c.symbol] = await self.kucoin.get_symbol_meta(c.symbol)
            meta = self.symbol_meta[c.symbol]

            # ML ranking boost
            ml_score = self.ml.ranking_score(c.features)

            reason = "accepted"
            accepted_now = True
            if regime == Regime.CRASH and not self.config.debug_permissive_mode:
                accepted_now = False
                reason = "crash_regime_block"

            # Atomic position check + entry under lock
            if accepted_now:
                async with self.risk.entry_lock:
                    can_open, gate_reason = self.risk.can_open(
                        c, self.pos.positions, open_risk, corr_to_port.get(c.symbol, 0.0),
                        portfolio_risk_cap=portfolio_cap, equity=equity,
                    )
                    if not can_open:
                        accepted_now = False
                        reason = f"risk_gate:{gate_reason}"
                    else:
                        entry_price = Decimal(str(c.entry_mid))
                        atr = Decimal(str(c.features.atr_4h))
                        stop = self.risk.compute_stop(entry_price, atr, meta)
                        existing_notional = sum(ps.size * ps.entry_price for ps in self.pos.positions.values())
                        size = self.risk.size_position(equity, entry_price, stop, meta, risk_fraction=risk_per_trade, existing_notional=existing_notional)

                        # Confidence-based sizing: scale by TQS percentile
                        conf_mult = self.scoring.confidence_size_multiplier(
                            r.tqs,
                            floor_tqs=self.config.confidence_tqs_floor,
                            elite_tqs=self.config.confidence_tqs_elite,
                            size_min=self.config.confidence_size_min,
                            size_max=self.config.confidence_size_max,
                        )
                        size = size * Decimal(str(conf_mult))
                        size = Decimal(str(float(size)))
                        if size <= 0:
                            accepted_now = False
                            reason = "zero_size"
                        else:
                            valid, why = self.risk.validate_order(entry_price, size, meta)
                            if not valid:
                                accepted_now = False
                                reason = f"validation:{why}"
                            else:
                                logger.info("Entering %s: size=%.8f price=%.8f stop=%.8f (archetype=%s tqs=%.4f ml=%.3f)",
                                            c.symbol, float(size), float(entry_price), float(stop), c.archetype, r.tqs, ml_score)
                                order = await self.exec.enter(c, "buy", size, meta)
                                if order and order.accepted:
                                    accepted += 1
                                    fill_px = order.fill_price if order.fill_price else entry_price
                                    logger.info("Order filled for %s: id=%s fill_price=%.8f fee=%.8f slippage=%.2f bps",
                                                c.symbol, order.order_id, float(fill_px), float(order.fee_estimate), float(order.slippage_bps))
                                    ps = self.pos.open(c.symbol, fill_px, size, stop, regime=regime.value)
                                    ps.fees_paid += order.fee_estimate
                                    ps.slippage_paid += fill_px * size * order.slippage_bps / Decimal("10000")
                                    if equity > 0:
                                        open_risk += (ps.r_value * ps.size) / equity
                                    self.risk.record_entry(c.symbol, fill_px * size)
                                    trade_id = self.storage.open_trade(
                                        symbol=c.symbol,
                                        entry_price=float(fill_px),
                                        size=float(ps.size),
                                        archetype=c.archetype,
                                        features=self._feature_to_dict(c.features),
                                        fees_estimate=float(order.fee_estimate),
                                        slippage_estimate=float(order.slippage_bps),
                                        regime_at_entry=regime.value,
                                        fill_price=float(fill_px),
                                    )
                                    self.open_trade_ids[c.symbol] = trade_id
                                    self.storage.add_order({
                                        "client_oid": order.client_oid, "order_id": order.order_id,
                                        "symbol": order.symbol, "side": order.side,
                                        "price": float(order.price or 0), "size": float(order.size or 0),
                                        "status": order.status, "post_only": order.post_only,
                                    })
                                elif order:
                                    reason = f"order_rejected:{order.status}"
                                    accepted_now = False
                                else:
                                    reason = "order_failed"
                                    accepted_now = False

            self.storage.add_decision(
                c.symbol, c.archetype, r.tqs, accepted_now, reason,
                self._feature_to_dict(c.features),
            )

        self.last_decision_ts = int(time.time() * 1000)
        self.storage.add_event(
            "decision_cycle", "info", "Decision cycle complete",
            {
                "seed_symbols": len(seed_symbols), "symbols": len(symbols),
                "pre_filtered": pre_filtered, "eligible": len(eligible),
                "candidates": len(candidates), "trigger_candidates": len(trigger_candidates),
                "classic_candidates": len(classic_candidates),
                "accepted": accepted, "regime": self.current_regime,
                "risk_per_trade": float(risk_per_trade), "portfolio_cap": float(portfolio_cap),
                "decision_mode": decision_mode, "armed_symbols": len(self.signals.armed),
                "ml_mode": self.ml.mode,
            },
        )

    # ---- Trigger check (fast, every 10-20s between full cycles) ----

    async def trigger_check(self) -> None:
        """Frequent trigger check on armed symbols only."""
        if not self.signals.armed:
            return

        regime = Regime(self.current_regime)
        armed_symbols = list(self.signals.armed.keys())

        # Pre-filter: only check armed symbols that are still eligible
        eligible = set(self.risk.eligible_symbols(armed_symbols, self.pos.positions, self._equity))
        armed_symbols = [s for s in armed_symbols if s in eligible]
        if not armed_symbols:
            return

        await self.refresh_books(armed_symbols[:10])

        feature_map = {}
        for s in armed_symbols:
            f = self.market.build_features(s, regime, self.risk.feed_health_score, 0.0)
            if f:
                feature_map[s] = f
                self.last_features[s] = f

        fired = self.signals.check_triggers(feature_map, regime)
        if not fired:
            return

        logger.info("Trigger fired for %d symbols: %s", len(fired), [c.symbol for c in fired])

        equity = self._equity
        open_risk = Decimal("0")
        for ps in self.pos.positions.values():
            if equity > 0:
                open_risk += (ps.r_value * ps.size) / equity
        risk_per_trade = self.config.risk_per_trade if regime == Regime.TREND else self.config.risk_per_trade * Decimal("0.5")
        portfolio_cap = self.config.portfolio_risk_cap

        for c in fired:
            if c.symbol not in self.symbol_meta:
                self.symbol_meta[c.symbol] = await self.kucoin.get_symbol_meta(c.symbol)
            meta = self.symbol_meta[c.symbol]

            async with self.risk.entry_lock:
                can_open, gate_reason = self.risk.can_open(
                    c, self.pos.positions, open_risk, 0.0,
                    portfolio_risk_cap=portfolio_cap, equity=equity,
                )
                if not can_open:
                    self.storage.add_decision(c.symbol, c.archetype, 0.0, False,
                                              f"trigger_risk_gate:{gate_reason}", self._feature_to_dict(c.features))
                    continue

                entry_price = Decimal(str(c.entry_mid))
                atr = Decimal(str(c.features.atr_4h))
                stop = self.risk.compute_stop(entry_price, atr, meta)
                existing_notional = sum(ps.size * ps.entry_price for ps in self.pos.positions.values())
                size = self.risk.size_position(equity, entry_price, stop, meta,
                                               risk_fraction=risk_per_trade, existing_notional=existing_notional)
                if size <= 0:
                    continue
                valid, why = self.risk.validate_order(entry_price, size, meta)
                if not valid:
                    continue

                order = await self.exec.enter(c, "buy", size, meta)
                if order and order.accepted:
                    fill_px = order.fill_price if order.fill_price else entry_price
                    ps = self.pos.open(c.symbol, fill_px, size, stop, regime=regime.value)
                    ps.fees_paid += order.fee_estimate
                    if equity > 0:
                        open_risk += (ps.r_value * ps.size) / equity
                    self.risk.record_entry(c.symbol, fill_px * size)
                    trade_id = self.storage.open_trade(
                        symbol=c.symbol, entry_price=float(fill_px), size=float(ps.size),
                        archetype=c.archetype, features=self._feature_to_dict(c.features),
                        fees_estimate=float(order.fee_estimate), slippage_estimate=float(order.slippage_bps),
                        regime_at_entry=regime.value, fill_price=float(fill_px),
                    )
                    self.open_trade_ids[c.symbol] = trade_id
                    self.storage.add_order({
                        "client_oid": order.client_oid, "order_id": order.order_id,
                        "symbol": order.symbol, "side": order.side,
                        "price": float(order.price or 0), "size": float(order.size or 0),
                        "status": order.status, "post_only": order.post_only,
                    })
                    self.storage.add_decision(c.symbol, c.archetype, 0.0, True, "trigger_accepted",
                                              self._feature_to_dict(c.features))
                    logger.info("Trigger entry %s: fill=%.8f size=%.8f", c.symbol, float(fill_px), float(size))

    # ---- Position management ----

    async def manage_positions(self) -> None:
        to_close: list[tuple[str, Decimal, str]] = []
        for symbol, ps in list(self.pos.positions.items()):
            f = self.last_features.get(symbol)
            ofi_5m = f.ofi_5m if f else 0.0
            ema20_1h = f.ema20_1h if f else 0.0
            if not f:
                mid = self.books.mid_price(symbol)
                if not mid:
                    continue
                atr = Decimal("0")
                spread_bps = Decimal("0")
            else:
                mid = Decimal(str(f.close_1h))
                atr = Decimal(str(f.atr_4h))
                spread_bps = Decimal(str(f.spread_bps))

            spread_cap = self.config.max_spread_bps_trend if self.current_regime == "trend" else self.config.max_spread_bps
            checks = self.pos.on_price(symbol, mid, atr, spread_bps, spread_cap,
                                       current_regime=self.current_regime, ofi_5m=ofi_5m,
                                       ema20_1h=ema20_1h)

            # Partial exits with proper PnL
            if checks.get("tp2") and not ps.tp2_done:
                qty = ps.initial_size * self.config.tp1_pct
                qty = min(qty, ps.size)
                if qty > 0:
                    meta = await self._get_meta(symbol)
                    order = await self.exec.exit_position(symbol, qty, meta, reason="tp2")
                    exit_px = mid
                    if order and order.fill_price:
                        exit_px = order.fill_price
                    if order:
                        self.storage.add_order({
                            "client_oid": order.client_oid, "order_id": order.order_id,
                            "symbol": symbol, "side": "sell",
                            "price": float(order.price or 0), "size": float(qty),
                            "status": order.status, "post_only": order.post_only,
                        })
                    pnl = (exit_px - ps.entry_price) * qty
                    fee = exit_px * qty * self.config.paper_taker_fee_bps / Decimal("10000")
                    pnl -= fee
                    ps.size -= qty
                    ps.tp2_done = True
                    ps.realized_pnl += pnl
                    ps.fees_paid += fee
                    ps.partial_exits.append({"reason": "tp2", "qty": float(qty), "price": float(exit_px), "pnl": float(pnl)})
                    self._equity += pnl
                    ps.stop_price = max(ps.stop_price, ps.entry_price)
                    self.storage.add_event("position_partial", "info", f"TP2 partial for {symbol}",
                                           {"symbol": symbol, "qty": float(qty), "pnl": float(pnl), "exit_price": float(exit_px)})

            if checks.get("tp3") and not ps.tp3_done:
                qty = ps.initial_size * self.config.tp2_pct
                qty = min(qty, ps.size)
                if qty > 0:
                    meta = await self._get_meta(symbol)
                    order = await self.exec.exit_position(symbol, qty, meta, reason="tp3")
                    exit_px = mid
                    if order and order.fill_price:
                        exit_px = order.fill_price
                    if order:
                        self.storage.add_order({
                            "client_oid": order.client_oid, "order_id": order.order_id,
                            "symbol": symbol, "side": "sell",
                            "price": float(order.price or 0), "size": float(qty),
                            "status": order.status, "post_only": order.post_only,
                        })
                    pnl = (exit_px - ps.entry_price) * qty
                    fee = exit_px * qty * self.config.paper_taker_fee_bps / Decimal("10000")
                    pnl -= fee
                    ps.size -= qty
                    ps.tp3_done = True
                    ps.realized_pnl += pnl
                    ps.fees_paid += fee
                    ps.partial_exits.append({"reason": "tp3", "qty": float(qty), "price": float(exit_px), "pnl": float(pnl)})
                    self._equity += pnl
                    self.storage.add_event("position_partial", "info", f"TP3 partial for {symbol}",
                                           {"symbol": symbol, "qty": float(qty), "pnl": float(pnl), "exit_price": float(exit_px)})

            if checks.get("stop_hit"):
                to_close.append((symbol, mid, "stop"))
            elif checks.get("failure_exit"):
                to_close.append((symbol, mid, "failure_exit"))
            elif checks.get("time_stop"):
                to_close.append((symbol, mid, "time_stop"))
            elif checks.get("liq_stop"):
                to_close.append((symbol, mid, "liquidity_stop"))

        for symbol, exit_mid, reason in to_close:
            ps = self.pos.positions.get(symbol)
            if not ps:
                continue
            meta = await self._get_meta(symbol)
            order = await self.exec.exit_position(symbol, ps.size, meta, reason=reason)
            exit_px = exit_mid
            if order and order.fill_price:
                exit_px = order.fill_price
            if order:
                self.storage.add_order({
                    "client_oid": order.client_oid, "order_id": order.order_id,
                    "symbol": symbol, "side": "sell",
                    "price": float(order.price or 0), "size": float(ps.size),
                    "status": order.status, "post_only": order.post_only,
                })
            exit_fee = exit_px * ps.size * self.config.paper_taker_fee_bps / Decimal("10000")
            ps = self.pos.close(symbol)
            if not ps:
                continue
            pnl = (exit_px - ps.entry_price) * ps.size
            total_fees = ps.fees_paid + exit_fee
            pnl -= exit_fee
            total_pnl = ps.realized_pnl + pnl
            denom = ps.initial_size * ps.r_value
            r_mult = float(total_pnl / denom) if denom != 0 else 0.0
            label = 1 if r_mult >= 2.0 else 0
            trade_id = self.open_trade_ids.pop(symbol, None)
            if trade_id:
                self.storage.close_trade(
                    trade_id, float(exit_px), float(total_pnl), float(r_mult), label,
                    exit_reason=reason, fees_estimate=float(total_fees),
                )
            self.risk.record_exit(symbol, ps.entry_price * ps.initial_size)

            # Adaptive symbol stats
            cooldown_ts = self.risk.record_symbol_result(symbol, float(total_pnl), float(r_mult))
            self.storage.update_symbol_stats(
                symbol, float(total_pnl), float(r_mult),
                max_recent=self.config.symbol_recent_window,
                cooldown_ts=cooldown_ts,
            )

            self.storage.add_event(
                "position_close", "info" if total_pnl >= 0 else "warn",
                f"Closed {symbol} via {reason}",
                {
                    "symbol": symbol, "pnl": float(total_pnl), "r_multiple": float(r_mult),
                    "exit_price": float(exit_px), "fees": float(total_fees), "reason": reason,
                },
            )
            self.risk.mark_realized_pnl(Decimal(str(total_pnl)))
            self._equity += pnl

        drawdown_7d = self.risk.update_equity(self._equity)
        self.risk.check_loss_limits(self._equity, drawdown_7d)

    # ---- Health check ----

    async def health_check(self) -> None:
        now_ms = int(time.time() * 1000)
        tracked = set(self._top_volume_symbols(max_n=20))
        books = [b for s, b in self.books.books.items() if s in tracked]
        if not books:
            self.risk.update_feed_health(0.5, now_ms)
            return
        max_age = self.config.feed_staleness_seconds * 1000
        fresh = 0
        stale_symbols: list[str] = []
        for b in books:
            age = now_ms - b.last_update_ts
            if b.is_healthy and age <= max_age:
                fresh += 1
            elif age > max_age:
                stale_symbols.append(b.symbol)
        book_score = fresh / max(1, len(books))
        public_up = 1.0 if self.ws.public.ws is not None else 0.0
        private_up = 1.0 if self.ws.private.ws is not None else 0.0
        if self.config.bot_mode == "paper":
            ws_score = 0.8 * public_up + 0.2 * private_up
        else:
            ws_score = 0.5 * public_up + 0.5 * private_up
        feed_health = 0.75 * book_score + 0.25 * ws_score
        self.risk.update_feed_health(feed_health, now_ms)
        self.storage.put_kv(
            "last_health_components",
            {
                "ts": now_ms, "book_score": book_score, "ws_score": ws_score,
                "public_up": public_up, "private_up": private_up,
                "books": len(books), "fresh_books": fresh,
                "stale_books": len(stale_symbols),
                "feed_health": feed_health, "safe_mode": self.risk.global_safe_mode,
                "gap_count": sum(b.gap_count for b in books),
            },
        )

    # ---- ML training ----

    async def train_model(self) -> None:
        if not self.ml.enabled:
            return
        result = self.ml.train()
        if result.get("trained"):
            self.storage.add_event("ml", "info", "Model retrained", result)
        else:
            self.storage.add_event("ml", "info", "Model skipped", result)

    # ---- Main loop ----

    async def run(self) -> None:
        await self.rest.start()
        await self.control_center.start()
        logger.info("Control Center: http://%s:%s", self.config.control_center_host, self.config.control_center_port)
        self.storage.add_event(
            "control_center", "info", "Control Center started",
            {"url": f"http://{self.config.control_center_host}:{self.config.control_center_port}"},
        )

        try:
            self.ws.add_handler(self._on_ws)
            await self.refresh_symbol_meta()

            for sym in self._top_volume_symbols(max_n=20):
                await self.ws.subscribe_public(f"/market/level2:{sym}")
                await self.ws.subscribe_public(f"/market/match:{sym}")
                await self.ws.subscribe_public(f"/market/ticker:{sym}")
            await self.ws.subscribe_private("/spotMarket/tradeOrders")
            await self.ws.subscribe_private("/account/balance")
            await self.ws.subscribe_private("/spotMarket/advancedOrders")

            async def periodic(interval: int, coro, name: str):
                while True:
                    try:
                        await coro()
                    except Exception as exc:
                        self.last_error = str(exc)
                        self.storage.add_event(name, "error", "Periodic task failed", {"error": str(exc)})
                        logger.exception("periodic task failed (%s): %s", name, exc)
                    await asyncio.sleep(interval)

            await asyncio.gather(
                self.ws.start(),
                periodic(60, self.recon.reconcile, "reconcile"),
                periodic(self.config.symbols_refresh_seconds, self.refresh_symbol_meta, "symbols_refresh"),
                periodic(self.config.decision_cycle_seconds, self.decision_cycle, "decision_cycle"),
                periodic(self.config.position_check_seconds, self.manage_positions, "position_mgmt"),
                periodic(5, self.health_check, "health_check"),
                periodic(self.config.ml_train_interval_seconds, self.train_model, "ml_train"),
                periodic(self.config.opportunity_scan_seconds, self.opportunity_scan, "opportunity_scan"),
                periodic(self.config.trigger_check_seconds, self.trigger_check, "trigger_check"),
            )
        finally:
            await self.ws.stop()
            await self.control_center.stop()
            await self.rest.close()
