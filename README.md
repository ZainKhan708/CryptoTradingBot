# KuCoin High-Risk High-Reward Trading Bot

Production-oriented, event-driven crypto bot built to the provided KuCoin specification.

## Features
- Spot-focused KuCoin integration (`/api/v1/hf/*` for orders)
- WebSocket token lifecycle, heartbeat, reconnect, idempotent re-subscribe
- Local L2 order book with snapshot+delta sequence checks and stale protection
- Strategy with two archetypes (breakout continuation + trend pullback)
- Regime engine (trend/chop/crash), universe filters, TQS ranking
- Risk controls: kill switch, caps, feed-health safe mode, daily/DD limits
- Execution policy: post-only TTL, requotes, marketable-limit fallback
- Position manager: mandatory stop plan, +2R/+3R partials, trailing stop, time stop
- Paper mode and mockable adapter for sandbox-independent testing
- Control Center dashboard (live state, decisions, trades, model status)
- Persistent SQLite telemetry for replay/training (`STORAGE_DB_PATH`)
- Self-learning meta-model retraining from closed-trade labels

## Quick Start
1. Create and activate a virtual env.
2. Install dependencies:
   - `pip install -e .[dev]`
3. Configure:
   - `cp .env.example .env`
4. Run:
   - `python -m bot.main`
5. Open Control Center:
   - `http://127.0.0.1:8787` (configurable via env)
6. Optional for faster testing visibility:
   - set `DECISION_CYCLE_SECONDS=60` and `ML_TRAIN_INTERVAL_SECONDS=300` in `.env`
   - set `DEBUG_PERMISSIVE_MODE=true` to relax entry filters for paper-trade validation

## Safety Defaults
- Default mode is paper trading.
- Live trading requires `ENABLE_LIVE_TRADING=true` and `BOT_MODE=live`.
- API keys should be trade-only with withdrawals disabled.

## Tests
- `pytest -q`
