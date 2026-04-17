from pathlib import Path

from bot.ml.pipeline import MLPipeline
from bot.services.storage import BotStorage


def test_storage_and_ml_train(tmp_path: Path):
    db = tmp_path / "bot.db"
    s = BotStorage(str(db))

    # Seed enough closed trades for training.
    for i in range(40):
        tid = s.open_trade(
            symbol="ETH-USDT",
            entry_price=1000.0,
            size=1.0,
            archetype="A",
            features={
                "r_1h": 0.01 * (i % 3),
                "r_4h": 0.02,
                "r_24h": 0.03,
                "r_3d": 0.04,
                "r_7d": 0.05,
                "atr_4h_ratio": 0.02,
                "vol_z": 1.0,
                "spread_bps": 10 + i,
                "depth_50bps": 150000,
                "depth_100bps": 220000,
                "slippage_est": 4.0,
                "ofi_5m": 0.2 if i % 2 == 0 else -0.1,
                "ofi_15m": 0.1,
                "trade_intensity_5m": 0.05,
                "feed_health": 1.0,
                "rate_limit_stress": 0.0,
            },
        )
        label = 1 if i % 2 == 0 else 0
        s.close_trade(tid, exit_price=1010.0, pnl_usdt=10.0 if label else -8.0, r_multiple=2.1 if label else -0.9, label_hit_2r_before_stop=label)

    ml = MLPipeline(storage=s, enabled=True, min_samples=30)
    out = ml.train()
    assert out["trained"] is True
    assert out["samples"] >= 30
    assert s.latest_model() is not None
