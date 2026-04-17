from __future__ import annotations

from decimal import Decimal, ROUND_DOWN, ROUND_HALF_UP


def floor_to_increment(value: Decimal, inc: Decimal) -> Decimal:
    if inc <= 0:
        raise ValueError("increment must be > 0")
    q = (value / inc).to_integral_value(rounding=ROUND_DOWN)
    return q * inc


def round_to_increment(value: Decimal, inc: Decimal) -> Decimal:
    if inc <= 0:
        raise ValueError("increment must be > 0")
    q = (value / inc).to_integral_value(rounding=ROUND_HALF_UP)
    return q * inc
