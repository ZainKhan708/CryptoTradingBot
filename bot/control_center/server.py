from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Optional

from aiohttp import web

from bot.services.storage import BotStorage


class ControlCenterServer:
    def __init__(
        self,
        storage: BotStorage,
        state_provider: Callable[[], dict[str, Any]],
        positions_provider: Callable[[], list[dict[str, Any]]],
        host: str = "127.0.0.1",
        port: int = 8787,
    ):
        self.storage = storage
        self.state_provider = state_provider
        self.positions_provider = positions_provider
        self.host = host
        self.port = port
        self._runner: Optional[web.AppRunner] = None
        self._site: Optional[web.TCPSite] = None
        self._html: str = ""

    async def start(self) -> None:
        html_path = Path(__file__).parent / "dashboard.html"
        self._html = html_path.read_text(encoding="utf-8")

        app = web.Application()
        app.router.add_get("/", self.index)
        app.router.add_get("/api/state", self.api_state)
        app.router.add_get("/api/events", self.api_events)
        app.router.add_get("/api/decisions", self.api_decisions)
        app.router.add_get("/api/orders", self.api_orders)
        app.router.add_get("/api/trades", self.api_trades)
        app.router.add_get("/api/stats", self.api_stats)
        app.router.add_get("/api/model", self.api_model)
        app.router.add_get("/api/positions", self.api_positions)

        self._runner = web.AppRunner(app)
        await self._runner.setup()
        self._site = web.TCPSite(self._runner, host=self.host, port=self.port)
        await self._site.start()

    async def stop(self) -> None:
        if self._runner:
            await self._runner.cleanup()
            self._runner = None
            self._site = None

    async def index(self, _request: web.Request) -> web.Response:
        return web.Response(text=self._html, content_type="text/html")

    async def api_state(self, _request: web.Request) -> web.Response:
        return web.json_response(self.state_provider())

    async def api_events(self, request: web.Request) -> web.Response:
        limit = int(request.query.get("limit", "100"))
        return web.json_response(self.storage.recent("events", limit=limit))

    async def api_decisions(self, request: web.Request) -> web.Response:
        limit = int(request.query.get("limit", "100"))
        return web.json_response(self.storage.recent("decisions", limit=limit))

    async def api_orders(self, request: web.Request) -> web.Response:
        limit = int(request.query.get("limit", "100"))
        return web.json_response(self.storage.recent("orders", limit=limit))

    async def api_trades(self, request: web.Request) -> web.Response:
        limit = int(request.query.get("limit", "100"))
        return web.json_response(self.storage.recent("trades", limit=limit))

    async def api_stats(self, _request: web.Request) -> web.Response:
        return web.json_response(self.storage.stats())

    async def api_model(self, _request: web.Request) -> web.Response:
        model = self.storage.latest_model()
        return web.json_response(model or {})

    async def api_positions(self, _request: web.Request) -> web.Response:
        return web.json_response(self.positions_provider())
