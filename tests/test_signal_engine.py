from bot.models import FeatureVector, Regime
from bot.strategy.signals import SignalEngine


def test_archetype_a_passes_on_valid_breakout():
    se = SignalEngine()
    f = FeatureVector(
        symbol="ETH-USDT",
        ts=1,
        atr_4h=100,
        atr_4h_ratio=0.02,
        spread_bps=20,
        depth_50bps=200000,
        ofi_5m=0.2,
        ema20_4h=4100,
        ema50_4h=4000,
        close_4h=4200,
        close_1h=4230,
        donchian_high_20_4h=4180,
    )
    out = se.scan({"ETH-USDT": f}, Regime.TREND)
    assert len(out) == 1
    assert out[0].archetype == "A"
