from __future__ import annotations

import asyncio
import gzip
import json
import logging
import zlib
from typing import Any, Optional

import aiohttp

from bot.services.rate_limiter import WeightedPoolRateLimiter
from bot.services.signer import KuCoinAuthSigner

logger = logging.getLogger(__name__)


class KuCoinRestClient:
    def __init__(self, base_url: str, limiter: WeightedPoolRateLimiter, signer: Optional[KuCoinAuthSigner] = None):
        self.base_url = base_url.rstrip("/")
        self.limiter = limiter
        self.signer = signer
        self._session: Optional[aiohttp.ClientSession] = None

    async def start(self) -> None:
        if self._session is None:
            self._session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=20),
                auto_decompress=False,
                headers={"Accept-Encoding": "identity"},
            )

    async def close(self) -> None:
        if self._session:
            await self._session.close()
            self._session = None

    async def request(
        self,
        method: str,
        endpoint: str,
        *,
        pool: str = "public",
        weight: int = 1,
        private: bool = False,
        params: Optional[dict[str, Any]] = None,
        body: Optional[dict[str, Any]] = None,
        retries: int = 3,
    ) -> dict[str, Any]:
        if self._session is None:
            raise RuntimeError("Rest client not started")

        for attempt in range(1, retries + 1):
            await self.limiter.acquire(pool, weight)
            headers: dict[str, str] = {}
            if private:
                if self.signer is None:
                    raise RuntimeError("private endpoint requires signer")
                headers.update(self.signer.sign(method, endpoint, body))

            async with self._session.request(
                method,
                f"{self.base_url}{endpoint}",
                params=params,
                json=body,
                headers=headers,
            ) as resp:
                hdrs = {k.lower(): v for k, v in resp.headers.items()}
                self.limiter.update_from_headers(pool, hdrs)
                raw = await resp.read()
                data = self._decode_json(raw, hdrs.get("content-encoding", ""))

                if resp.status == 429 or str(data.get("code")) == "429000":
                    reset_ms = int(hdrs.get("gw-ratelimit-reset", "500"))
                    sleep_for = max(0.5, reset_ms / 1000.0)
                    logger.warning("429 from kucoin, backoff %.2fs", sleep_for)
                    await asyncio.sleep(sleep_for)
                    continue

                if resp.status >= 400:
                    raise RuntimeError(f"HTTP {resp.status}: {data}")
                return data

        raise RuntimeError(f"request failed after retries: {method} {endpoint}")

    @staticmethod
    def _decode_json(raw: bytes, content_encoding: str) -> dict[str, Any]:
        enc = (content_encoding or "").strip().lower()
        payload = raw

        if enc == "gzip":
            payload = gzip.decompress(raw)
        elif enc == "deflate":
            payload = zlib.decompress(raw)
        elif enc == "br":
            try:
                import brotli  # type: ignore
            except Exception as exc:
                raise RuntimeError(
                    "Response is Brotli-compressed but 'brotli' package is unavailable."
                ) from exc
            payload = brotli.decompress(raw)

        if not payload:
            return {}
        return json.loads(payload.decode("utf-8"))
