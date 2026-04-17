from __future__ import annotations

import asyncio

from bot.app import TradingBotApp
from bot.config import load_config
from bot.services.logging import setup_logging


def main() -> None:
    setup_logging()
    cfg = load_config()
    app = TradingBotApp(cfg)
    asyncio.run(app.run())


if __name__ == "__main__":
    main()
