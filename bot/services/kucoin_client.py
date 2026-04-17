from __future__ import annotations

import logging
from decimal import Decimal
from typing import Any, Optional

from bot.models import SymbolMeta
from bot.services.rest_client import KuCoinRestClient

logger = logging.getLogger(__name__)


class KuCoinClient:
    def __init__(self, rest: KuCoinRestClient):
        self.rest = rest

    async def get_all_symbols(self) -> list[dict[str, Any]]:
        data = await self.rest.request("GET", "/api/v2/symbols", pool="public")
        return data.get("data", [])

    async def get_all_tickers(self) -> list[dict[str, Any]]:
        data = await self.rest.request("GET", "/api/v1/market/allTickers", pool="public")
        d = data.get("data", {})
        return d.get("ticker", []) if isinstance(d, dict) else []

    async def get_symbol_meta(self, symbol: str) -> SymbolMeta:
        data = await self.rest.request("GET", f"/api/v2/symbols/{symbol}", pool="public")
        s = data["data"]
        return SymbolMeta(
            symbol=s["symbol"],
            base_currency=s["baseCurrency"],
            quote_currency=s["quoteCurrency"],
            price_increment=Decimal(s["priceIncrement"]),
            base_increment=Decimal(s["baseIncrement"]),
            base_min_size=Decimal(s["baseMinSize"]),
            base_max_size=Decimal(s["baseMaxSize"]),
            min_funds=Decimal(s["minFunds"]),
            price_limit_rate=Decimal(str(s.get("priceLimitRate", "0"))),
            enable_trading=bool(s.get("enableTrading", True)),
        )

    async def get_trade_fees(self, symbols: list[str]) -> dict[str, dict[str, Decimal]]:
        if not symbols:
            return {}
        data = await self.rest.request(
            "GET",
            "/api/v1/trade-fees",
            pool="private",
            private=True,
            params={"symbols": ",".join(symbols[:10])},
        )
        out: dict[str, dict[str, Decimal]] = {}
        for row in data.get("data", []):
            out[row["symbol"]] = {
                "maker": Decimal(str(row.get("makerFeeRate", "0.001"))),
                "taker": Decimal(str(row.get("takerFeeRate", "0.001"))),
            }
        return out

    async def get_l2_snapshot(self, symbol: str) -> dict[str, Any]:
        return await self.rest.request("GET", "/api/v1/market/orderbook/level2_100", params={"symbol": symbol}, pool="public")

    async def get_candles(self, symbol: str, candle_type: str, start_at: Optional[int] = None, end_at: Optional[int] = None) -> list[list[str]]:
        import time as _time

        params: dict[str, Any] = {"symbol": symbol, "type": candle_type}
        if start_at is not None:
            params["startAt"] = start_at
        else:
            lookback_map = {
                "1min": 3600 * 4,
                "5min": 3600 * 24,
                "15min": 3600 * 48,
                "30min": 3600 * 96,
                "1hour": 3600 * 24 * 10,
                "4hour": 3600 * 24 * 30,
                "1day": 3600 * 24 * 200,
            }
            lookback = lookback_map.get(candle_type, 3600 * 24 * 10)
            params["startAt"] = int(_time.time()) - lookback
        if end_at is not None:
            params["endAt"] = end_at
        data = await self.rest.request("GET", "/api/v1/market/candles", params=params, pool="public")
        return data.get("data", [])

    async def place_hf_order(self, payload: dict[str, Any]) -> dict[str, Any]:
        return await self.rest.request("POST", "/api/v1/hf/orders", private=True, pool="spot", body=payload)

    async def cancel_all_hf_orders(self, symbol: Optional[str] = None) -> dict[str, Any]:
        params = {"symbol": symbol} if symbol else None
        return await self.rest.request("DELETE", "/api/v1/hf/orders/cancelAll", private=True, pool="spot", params=params)

    async def get_public_ws_token(self, endpoint: str = "/api/v1/bullet-public") -> dict[str, Any]:
        return await self.rest.request("POST", endpoint, pool="public")

    async def get_private_ws_token(self, endpoint: str = "/api/v1/bullet-private") -> dict[str, Any]:
        return await self.rest.request("POST", endpoint, private=True, pool="private")
