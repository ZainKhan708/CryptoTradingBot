from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from enum import Enum
from typing import Any, Optional


class Regime(str, Enum):
    TREND = "trend"
    CHOP = "chop"
    CRASH = "crash"


@dataclass
class SymbolMeta:
    symbol: str
    base_currency: str
    quote_currency: str
    price_increment: Decimal
    base_increment: Decimal
    base_min_size: Decimal
    base_max_size: Decimal
    min_funds: Decimal
    price_limit_rate: Decimal = Decimal("0")
    enable_trading: bool = True
    maker_fee: Decimal = Decimal("0.001")
    taker_fee: Decimal = Decimal("0.001")


@dataclass
class BookSideLevel:
    price: Decimal
    size: Decimal


@dataclass
class OrderBookL2:
    symbol: str
    bids: dict[Decimal, Decimal] = field(default_factory=dict)
    asks: dict[Decimal, Decimal] = field(default_factory=dict)
    sequence: int = 0
    last_update_ts: int = 0
    is_healthy: bool = False
    gap_count: int = 0
    needs_refresh: bool = False


@dataclass
class FeatureVector:
    symbol: str
    ts: int
    r_1h: float = 0.0
    r_4h: float = 0.0
    r_24h: float = 0.0
    r_3d: float = 0.0
    r_7d: float = 0.0
    atr_4h: float = 0.0
    atr_4h_ratio: float = 0.0
    vol_z: float = 0.0
    spread_bps: float = 0.0
    depth_50bps: float = 0.0
    depth_100bps: float = 0.0
    slippage_est: float = 0.0
    ofi_5m: float = 0.0
    ofi_15m: float = 0.0
    trade_intensity_5m: float = 0.0
    feed_health: float = 1.0
    rate_limit_stress: float = 0.0
    ema20_4h: float = 0.0
    ema50_4h: float = 0.0
    ema20_1h: float = 0.0
    donchian_high_20_4h: float = 0.0
    close_1h: float = 0.0
    close_4h: float = 0.0
    low_1h: float = 0.0
    regime: Regime = Regime.CHOP
    vol_5m: float = 0.0
    vol_5m_median_2h: float = 0.0
    vol_surge_ratio: float = 0.0
    close_5m: float = 0.0
    low_5m: float = 0.0
    prev_low_5m: float = 0.0
    higher_low_5m: bool = False


@dataclass
class Candidate:
    symbol: str
    archetype: str
    features: FeatureVector
    breakout_level: float
    entry_mid: float
    confirmation_score: float = 0.0


@dataclass
class SymbolStats:
    """Adaptive per-symbol performance tracking."""
    symbol: str
    total_trades: int = 0
    wins: int = 0
    losses: int = 0
    avg_r: float = 0.0
    recent_results: list[float] = field(default_factory=list)
    last_loss_ts: int = 0
    cooldown_until_ts: int = 0


@dataclass
class RankedCandidate:
    candidate: Candidate
    tqs: float


@dataclass
class SetupState:
    """A symbol that has met slow-changing setup conditions and is armed for trigger."""
    symbol: str
    archetype: str
    armed_ts: int
    setup_conditions: dict[str, bool] = field(default_factory=dict)
    trigger_level: float = 0.0
    trigger_checks: int = 0
    last_trigger_ts: int = 0


@dataclass
class PositionState:
    symbol: str
    entry_price: Decimal
    entry_ts: int
    size: Decimal
    initial_size: Decimal
    stop_price: Decimal
    r_value: Decimal
    high_since_entry: Decimal
    trailing_active: bool = False
    trailing_stop: Optional[Decimal] = None
    tp2_done: bool = False
    tp3_done: bool = False
    liq_widen_since_ts: Optional[int] = None
    realized_pnl: Decimal = Decimal("0")
    regime_at_entry: str = "chop"
    fees_paid: Decimal = Decimal("0")
    slippage_paid: Decimal = Decimal("0")
    partial_exits: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class OrderState:
    client_oid: str
    symbol: str
    side: str
    order_type: str
    post_only: bool = False
    tif: str = "GTC"
    price: Optional[Decimal] = None
    size: Optional[Decimal] = None
    status: str = "created"
    accepted: bool = True
    liquidity: Optional[str] = None
    order_id: Optional[str] = None
    fill_price: Optional[Decimal] = None
    fee_estimate: Decimal = Decimal("0")
    slippage_bps: Decimal = Decimal("0")
    timestamps: dict[str, int] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)
