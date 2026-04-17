from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Optional

import websockets

from bot.services.kucoin_client import KuCoinClient

logger = logging.getLogger(__name__)
MessageHandler = Callable[[dict[str, Any]], Awaitable[None]]


@dataclass
class WSConnState:
    name: str
    ws: Optional[websockets.WebSocketClientProtocol] = None
    ping_interval_ms: int = 18000
    ping_timeout_ms: int = 10000
    connected_at: float = 0.0
    last_pong_at: float = 0.0
    subscriptions: set[str] = field(default_factory=set)


class WebSocketManager:
    def __init__(self, client: KuCoinClient):
        self.client = client
        self._handlers: list[MessageHandler] = []
        self.public = WSConnState("public")
        self.private = WSConnState("private")
        self._run = False
        self._desired_public: set[str] = set()
        self._desired_private: set[str] = set()

    def add_handler(self, handler: MessageHandler) -> None:
        self._handlers.append(handler)

    async def _connect_and_subscribe(self, private: bool) -> WSConnState:
        token_data = (
            await self.client.get_private_ws_token()
            if private
            else await self.client.get_public_ws_token()
        )
        data = token_data["data"]
        server = data["instanceServers"][0]
        token = data["token"]
        url = f"{server['endpoint']}?token={token}&connectId={uuid.uuid4().hex}"
        state = self.private if private else self.public

        if state.ws is not None:
            try:
                await state.ws.close()
            except Exception:
                pass
            state.ws = None

        state.ping_interval_ms = int(server.get("pingInterval", 18000))
        state.ping_timeout_ms = int(server.get("pingTimeout", 10000))
        state.ws = await websockets.connect(url, ping_interval=None)
        state.connected_at = time.time()
        state.last_pong_at = state.connected_at
        state.subscriptions.clear()
        logger.info("ws connected: %s", state.name)

        try:
            raw = await asyncio.wait_for(state.ws.recv(), timeout=5.0)
            welcome = json.loads(raw)
            logger.info("ws %s welcome: type=%s", state.name, welcome.get("type"))
        except Exception as exc:
            logger.warning("ws %s no welcome within 5s: %s", state.name, exc)

        desired = self._desired_private if private else self._desired_public
        for topic in desired:
            try:
                await self._send_subscribe(state, topic, private_channel=private)
            except Exception as exc:
                logger.warning("ws subscribe failed %s %s: %s", state.name, topic, exc)
        logger.info("ws %s: %d subscriptions sent", state.name, len(state.subscriptions))
        return state

    async def _subscribe(self, state: WSConnState, topic: str, private_channel: bool = False) -> None:
        if private_channel:
            self._desired_private.add(topic)
        else:
            self._desired_public.add(topic)
        if state.ws is None:
            return
        await self._send_subscribe(state, topic, private_channel)

    async def _send_subscribe(self, state: WSConnState, topic: str, private_channel: bool) -> None:
        msg = {
            "id": str(int(time.time() * 1000)),
            "type": "subscribe",
            "topic": topic,
            "privateChannel": private_channel,
            "response": True,
        }
        await state.ws.send(json.dumps(msg))
        state.subscriptions.add(topic)

    async def subscribe_public(self, topic: str) -> None:
        await self._subscribe(self.public, topic, False)

    async def subscribe_private(self, topic: str) -> None:
        await self._subscribe(self.private, topic, True)

    async def _heartbeat_loop(self, state: WSConnState) -> None:
        while self._run:
            await asyncio.sleep(max(1, state.ping_interval_ms // 2000))
            if state.ws is None:
                continue
            try:
                await state.ws.send(json.dumps({"id": str(int(time.time() * 1000)), "type": "ping"}))
                if time.time() - state.last_pong_at > (state.ping_timeout_ms / 1000.0):
                    logger.warning("ws %s pong timeout, closing", state.name)
                    await state.ws.close()
                    state.ws = None
            except Exception as exc:
                logger.warning("ws %s heartbeat error: %s", state.name, exc)
                state.ws = None

    async def _reader_loop(self, state: WSConnState) -> None:
        while self._run:
            if state.ws is None:
                await asyncio.sleep(1.0)
                continue
            try:
                raw = await state.ws.recv()
                msg = json.loads(raw)
                if msg.get("type") == "pong":
                    state.last_pong_at = time.time()
                elif msg.get("type") == "error":
                    logger.warning("ws %s error message: %s", state.name, msg)
                for h in self._handlers:
                    await h(msg)
            except Exception as exc:
                logger.warning("ws %s reader error: %s", state.name, exc)
                state.ws = None

    async def _reconnector(self, private: bool) -> None:
        state = self.private if private else self.public
        while self._run:
            force_refresh = state.connected_at and (time.time() - state.connected_at > 23 * 3600)
            if state.ws is None or force_refresh:
                reason = "force_refresh" if force_refresh else "disconnected"
                logger.info("ws %s reconnecting (%s)...", state.name, reason)
                try:
                    state = await self._connect_and_subscribe(private)
                except Exception as exc:
                    logger.warning("ws reconnect failed (%s): %s", state.name, exc)
            await asyncio.sleep(2.0)

    async def start(self) -> None:
        self._run = True
        try:
            await self._connect_and_subscribe(private=False)
        except Exception as exc:
            logger.warning("initial public ws connect failed: %s", exc)
        try:
            await self._connect_and_subscribe(private=True)
        except Exception as exc:
            logger.warning("initial private ws connect failed: %s", exc)

        await asyncio.gather(
            self._heartbeat_loop(self.public),
            self._heartbeat_loop(self.private),
            self._reader_loop(self.public),
            self._reader_loop(self.private),
            self._reconnector(False),
            self._reconnector(True),
        )

    async def stop(self) -> None:
        self._run = False
        for st in (self.public, self.private):
            if st.ws:
                await st.ws.close()
                st.ws = None
