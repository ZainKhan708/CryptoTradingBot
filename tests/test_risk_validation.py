from decimal import Decimal

from bot.config import Config
from bot.models import SymbolMeta
from bot.risk.manager import RiskManager


def test_validate_increment_rules():
    rm = RiskManager(Config())
    meta = SymbolMeta(
        symbol="BTC-USDT",
        base_currency="BTC",
        quote_currency="USDT",
        price_increment=Decimal("0.1"),
        base_increment=Decimal("0.0001"),
        base_min_size=Decimal("0.0001"),
        base_max_size=Decimal("10"),
        min_funds=Decimal("10"),
    )
    ok, _ = rm.validate_order(Decimal("50000.1"), Decimal("0.0010"), meta)
    assert ok

    bad, reason = rm.validate_order(Decimal("50000.15"), Decimal("0.0010"), meta)
    assert not bad
    assert reason == "price_increment"
