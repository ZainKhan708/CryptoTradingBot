from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from dataclasses import dataclass
from typing import Optional


@dataclass
class KuCoinAuthSigner:
    api_key: str
    api_secret: str
    api_passphrase: str
    key_version: str = "2"

    def _b64_hmac(self, payload: str) -> str:
        digest = hmac.new(
            self.api_secret.encode("utf-8"),
            payload.encode("utf-8"),
            hashlib.sha256,
        ).digest()
        return base64.b64encode(digest).decode("ascii")

    def sign(self, method: str, endpoint: str, body: Optional[dict] = None, ts_ms: Optional[int] = None) -> dict[str, str]:
        if ts_ms is None:
            ts_ms = int(time.time() * 1000)
        body_str = "" if not body else json.dumps(body, separators=(",", ":"))
        payload = f"{ts_ms}{method.upper()}{endpoint}{body_str}"

        return {
            "KC-API-KEY": self.api_key,
            "KC-API-SIGN": self._b64_hmac(payload),
            "KC-API-TIMESTAMP": str(ts_ms),
            "KC-API-PASSPHRASE": self._b64_hmac(self.api_passphrase),
            "KC-API-KEY-VERSION": self.key_version,
        }
