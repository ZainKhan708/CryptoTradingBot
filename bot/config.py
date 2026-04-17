from __future__ import annotations

import os
from dataclasses import dataclass
from decimal import Decimal

try:
    from dotenv import load_dotenv
except Exception:  # pragma: no cover - optional dependency fallback
    def load_dotenv() -> None:
        return None


@dataclass
class Config:
    bot_mode: str = "paper"
    enable_live_trading: bool = False
    control_center_host: str = "127.0.0.1"
    control_center_port: int = 8787
    storage_db_path: str = "./data/control_center.db"
    ml_enabled: bool = True
    ml_train_interval_seconds: int = 3600
    ml_min_samples: int = 10
    decision_cycle_seconds: int = 60
    first_decision_immediate: bool = True
    position_check_seconds: int = 20
    symbols_refresh_seconds: int = 900
    debug_permissive_mode: bool = False

    kucoin_api_key: str = ""
    kucoin_api_secret: str = ""
    kucoin_api_passphrase: str = ""
    kucoin_api_key_version: str = "2"
    kucoin_base_url: str = "https://api.kucoin.com"
    kucoin_ws_public_token_url: str = "/api/v1/bullet-public"
    kucoin_ws_private_token_url: str = "/api/v1/bullet-private"

    quote_currency: str = "USDT"
    max_symbols: int = 50
    min_quote_volume: Decimal = Decimal("10000000")
    max_spread_bps: Decimal = Decimal("30")
    max_spread_bps_trend: Decimal = Decimal("50")
    min_depth_50bps: Decimal = Decimal("100000")

    risk_per_trade: Decimal = Decimal("0.01")
    max_concurrent_positions: int = 5
    portfolio_risk_cap: Decimal = Decimal("0.06")
    single_symbol_risk_cap: Decimal = Decimal("0.02")

    max_notional_pct: Decimal = Decimal("1.50")

    stop_atr_multiplier: Decimal = Decimal("2.0")
    trailing_atr_multiplier: Decimal = Decimal("2.5")
    trailing_activation_r: Decimal = Decimal("1.0")
    tp1_r: Decimal = Decimal("2.0")
    tp1_pct: Decimal = Decimal("0.35")
    tp2_r: Decimal = Decimal("3.0")
    tp2_pct: Decimal = Decimal("0.25")

    post_only_ttl_seconds: int = 15
    max_entry_requotes: int = 3
    max_slippage: Decimal = Decimal("0.003")

    daily_loss_limit: Decimal = Decimal("-0.04")
    drawdown_7d_limit: Decimal = Decimal("-0.10")

    # --- Two-stage pipeline ---
    opportunity_scan_seconds: int = 15
    full_eval_seconds: int = 120
    max_watchlist_size: int = 30

    # --- Setup→Trigger ---
    trigger_check_seconds: int = 15
    max_armed_age_seconds: int = 14400

    # --- Regime-aware exits ---
    trend_trailing_atr_mult: Decimal = Decimal("2.0")
    chop_trailing_atr_mult: Decimal = Decimal("1.5")
    chop_time_stop_hours: int = 8
    trend_time_stop_hours: int = 24

    # --- Failure exit ---
    failure_exit_ofi_threshold: float = -0.25
    failure_exit_max_age_seconds: int = 3600

    # --- Paper fill realism ---
    paper_fill_slippage_bps: Decimal = Decimal("5")
    paper_taker_fee_bps: Decimal = Decimal("10")
    paper_maker_fee_bps: Decimal = Decimal("1")
    paper_require_trade_through: bool = True

    # --- Safety rails ---
    max_daily_loss_pct: Decimal = Decimal("0.04")
    max_slippage_per_trade_bps: Decimal = Decimal("30")
    consecutive_loss_cooldown: int = 3
    cooldown_seconds: int = 1800
    max_per_symbol_exposure_pct: Decimal = Decimal("0.25")

    # --- Feed health ---
    feed_staleness_seconds: int = 120
    gap_auto_refresh: bool = True

    # --- Confirmation triggers ---
    vol_surge_threshold: float = 1.5
    breakout_close_confirm: bool = True
    pullback_higher_low_confirm: bool = True
    reclaim_candles_required: int = 2

    # --- Adaptive symbol penalty ---
    symbol_max_losses_recent: int = 2
    symbol_recent_window: int = 3
    symbol_cooldown_seconds: int = 7200
    symbol_penalty_weight: float = 0.10

    # --- Confidence-based sizing ---
    confidence_size_min: float = 0.5
    confidence_size_max: float = 1.2
    confidence_tqs_floor: float = 0.40
    confidence_tqs_elite: float = 0.70

    # --- ML mode ---
    ml_gate_enabled: bool = False



def _bool(name: str, default: bool = False) -> bool:
    v = os.getenv(name)
    if v is None:
        return default
    return v.strip().lower() in {"1", "true", "yes", "on"}


def load_config() -> Config:
    load_dotenv()
    return Config(
        bot_mode=os.getenv("BOT_MODE", "paper").lower(),
        enable_live_trading=_bool("ENABLE_LIVE_TRADING", False),
        control_center_host=os.getenv("CONTROL_CENTER_HOST", "127.0.0.1"),
        control_center_port=int(os.getenv("CONTROL_CENTER_PORT", "8787")),
        storage_db_path=os.getenv("STORAGE_DB_PATH", "./data/control_center.db"),
        ml_enabled=_bool("ML_ENABLED", True),
        ml_train_interval_seconds=int(os.getenv("ML_TRAIN_INTERVAL_SECONDS", "3600")),
        ml_min_samples=int(os.getenv("ML_MIN_SAMPLES", "10")),
        decision_cycle_seconds=int(os.getenv("DECISION_CYCLE_SECONDS", "60")),
        first_decision_immediate=_bool("FIRST_DECISION_IMMEDIATE", True),
        position_check_seconds=int(os.getenv("POSITION_CHECK_SECONDS", "20")),
        symbols_refresh_seconds=int(os.getenv("SYMBOLS_REFRESH_SECONDS", "900")),
        debug_permissive_mode=_bool("DEBUG_PERMISSIVE_MODE", False),
        kucoin_api_key=os.getenv("KUCOIN_API_KEY", ""),
        kucoin_api_secret=os.getenv("KUCOIN_API_SECRET", ""),
        kucoin_api_passphrase=os.getenv("KUCOIN_API_PASSPHRASE", ""),
        kucoin_api_key_version=os.getenv("KUCOIN_API_KEY_VERSION", "2"),
        kucoin_base_url=os.getenv("KUCOIN_BASE_URL", "https://api.kucoin.com"),
        kucoin_ws_public_token_url=os.getenv("KUCOIN_WS_PUBLIC_TOKEN_URL", "/api/v1/bullet-public"),
        kucoin_ws_private_token_url=os.getenv("KUCOIN_WS_PRIVATE_TOKEN_URL", "/api/v1/bullet-private"),
        quote_currency=os.getenv("QUOTE_CURRENCY", "USDT"),
        max_symbols=int(os.getenv("MAX_SYMBOLS", "50")),
        min_quote_volume=Decimal(os.getenv("MIN_QUOTE_VOLUME", "10000000")),
        max_spread_bps=Decimal(os.getenv("MAX_SPREAD_BPS", "30")),
        max_spread_bps_trend=Decimal(os.getenv("MAX_SPREAD_BPS_TREND", "50")),
        min_depth_50bps=Decimal(os.getenv("MIN_DEPTH_50BPS", "100000")),
        risk_per_trade=Decimal(os.getenv("RISK_PER_TRADE", "0.01")),
        max_concurrent_positions=int(os.getenv("MAX_CONCURRENT_POSITIONS", "5")),
        portfolio_risk_cap=Decimal(os.getenv("PORTFOLIO_RISK_CAP", "0.06")),
        max_notional_pct=Decimal(os.getenv("MAX_NOTIONAL_PCT", "1.50")),
        stop_atr_multiplier=Decimal(os.getenv("STOP_ATR_MULTIPLIER", "2.0")),
        trailing_atr_multiplier=Decimal(os.getenv("TRAILING_ATR_MULTIPLIER", "2.5")),
        max_entry_requotes=int(os.getenv("MAX_ENTRY_REQUOTES", "3")),
        post_only_ttl_seconds=int(os.getenv("POST_ONLY_TTL_SECONDS", "15")),
        max_slippage=Decimal(os.getenv("MAX_SLIPPAGE", "0.003")),
        # Two-stage pipeline
        opportunity_scan_seconds=int(os.getenv("OPPORTUNITY_SCAN_SECONDS", "15")),
        full_eval_seconds=int(os.getenv("FULL_EVAL_SECONDS", "120")),
        max_watchlist_size=int(os.getenv("MAX_WATCHLIST_SIZE", "30")),
        # Setup→Trigger
        trigger_check_seconds=int(os.getenv("TRIGGER_CHECK_SECONDS", "15")),
        max_armed_age_seconds=int(os.getenv("MAX_ARMED_AGE_SECONDS", "14400")),
        # Regime-aware exits
        trend_trailing_atr_mult=Decimal(os.getenv("TREND_TRAILING_ATR_MULT", "2.0")),
        chop_trailing_atr_mult=Decimal(os.getenv("CHOP_TRAILING_ATR_MULT", "1.5")),
        chop_time_stop_hours=int(os.getenv("CHOP_TIME_STOP_HOURS", "8")),
        trend_time_stop_hours=int(os.getenv("TREND_TIME_STOP_HOURS", "24")),
        # Failure exit
        failure_exit_ofi_threshold=float(os.getenv("FAILURE_EXIT_OFI_THRESHOLD", "-0.25")),
        failure_exit_max_age_seconds=int(os.getenv("FAILURE_EXIT_MAX_AGE_SECONDS", "3600")),
        # Paper fill realism
        paper_fill_slippage_bps=Decimal(os.getenv("PAPER_FILL_SLIPPAGE_BPS", "5")),
        paper_taker_fee_bps=Decimal(os.getenv("PAPER_TAKER_FEE_BPS", "10")),
        paper_maker_fee_bps=Decimal(os.getenv("PAPER_MAKER_FEE_BPS", "1")),
        paper_require_trade_through=_bool("PAPER_REQUIRE_TRADE_THROUGH", True),
        # Safety rails
        max_daily_loss_pct=Decimal(os.getenv("MAX_DAILY_LOSS_PCT", "0.04")),
        max_slippage_per_trade_bps=Decimal(os.getenv("MAX_SLIPPAGE_PER_TRADE_BPS", "30")),
        consecutive_loss_cooldown=int(os.getenv("CONSECUTIVE_LOSS_COOLDOWN", "3")),
        cooldown_seconds=int(os.getenv("COOLDOWN_SECONDS", "1800")),
        max_per_symbol_exposure_pct=Decimal(os.getenv("MAX_PER_SYMBOL_EXPOSURE_PCT", "0.25")),
        # Feed health
        feed_staleness_seconds=int(os.getenv("FEED_STALENESS_SECONDS", "120")),
        gap_auto_refresh=_bool("GAP_AUTO_REFRESH", True),
        # Confirmation triggers
        vol_surge_threshold=float(os.getenv("VOL_SURGE_THRESHOLD", "1.5")),
        breakout_close_confirm=_bool("BREAKOUT_CLOSE_CONFIRM", True),
        pullback_higher_low_confirm=_bool("PULLBACK_HIGHER_LOW_CONFIRM", True),
        reclaim_candles_required=int(os.getenv("RECLAIM_CANDLES_REQUIRED", "2")),
        # Adaptive symbol penalty
        symbol_max_losses_recent=int(os.getenv("SYMBOL_MAX_LOSSES_RECENT", "2")),
        symbol_recent_window=int(os.getenv("SYMBOL_RECENT_WINDOW", "3")),
        symbol_cooldown_seconds=int(os.getenv("SYMBOL_COOLDOWN_SECONDS", "7200")),
        symbol_penalty_weight=float(os.getenv("SYMBOL_PENALTY_WEIGHT", "0.10")),
        # Confidence-based sizing
        confidence_size_min=float(os.getenv("CONFIDENCE_SIZE_MIN", "0.5")),
        confidence_size_max=float(os.getenv("CONFIDENCE_SIZE_MAX", "1.2")),
        confidence_tqs_floor=float(os.getenv("CONFIDENCE_TQS_FLOOR", "0.40")),
        confidence_tqs_elite=float(os.getenv("CONFIDENCE_TQS_ELITE", "0.70")),
        # ML mode
        ml_gate_enabled=_bool("ML_GATE_ENABLED", False),
    )
