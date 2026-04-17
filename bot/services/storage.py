from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Optional


class BotStorage:
    def __init__(self, db_path: str):
        self.db_path = str(Path(db_path).expanduser())
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._conn() as c:
            c.executescript(
                """
                CREATE TABLE IF NOT EXISTS events (
                  id INTEGER PRIMARY KEY AUTOINCREMENT,
                  ts INTEGER NOT NULL,
                  kind TEXT NOT NULL,
                  level TEXT NOT NULL,
                  message TEXT NOT NULL,
                  payload TEXT
                );
                CREATE TABLE IF NOT EXISTS decisions (
                  id INTEGER PRIMARY KEY AUTOINCREMENT,
                  ts INTEGER NOT NULL,
                  symbol TEXT NOT NULL,
                  archetype TEXT NOT NULL,
                  tqs REAL NOT NULL,
                  accepted INTEGER NOT NULL,
                  reason TEXT,
                  features TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS orders (
                  id INTEGER PRIMARY KEY AUTOINCREMENT,
                  ts INTEGER NOT NULL,
                  client_oid TEXT,
                  order_id TEXT,
                  symbol TEXT,
                  side TEXT,
                  price REAL,
                  size REAL,
                  status TEXT,
                  post_only INTEGER,
                  payload TEXT
                );
                CREATE TABLE IF NOT EXISTS trades (
                  id INTEGER PRIMARY KEY AUTOINCREMENT,
                  open_ts INTEGER NOT NULL,
                  close_ts INTEGER,
                  symbol TEXT NOT NULL,
                  entry_price REAL NOT NULL,
                  exit_price REAL,
                  size REAL NOT NULL,
                  pnl_usdt REAL,
                  r_multiple REAL,
                  archetype TEXT,
                  label_hit_2r_before_stop INTEGER,
                  features TEXT,
                  status TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS models (
                  id INTEGER PRIMARY KEY AUTOINCREMENT,
                  ts INTEGER NOT NULL,
                  version TEXT NOT NULL,
                  threshold REAL NOT NULL,
                  sample_count INTEGER NOT NULL,
                  weights TEXT NOT NULL,
                  metrics TEXT
                );
                CREATE TABLE IF NOT EXISTS key_values (
                  key TEXT PRIMARY KEY,
                  value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS symbol_stats (
                  symbol TEXT PRIMARY KEY,
                  total_trades INTEGER DEFAULT 0,
                  wins INTEGER DEFAULT 0,
                  losses INTEGER DEFAULT 0,
                  avg_r REAL DEFAULT 0,
                  recent_results TEXT DEFAULT '[]',
                  last_loss_ts INTEGER DEFAULT 0,
                  cooldown_until_ts INTEGER DEFAULT 0
                );
                """
            )
            self._migrate(c)

    def _migrate(self, c: sqlite3.Connection) -> None:
        """Add columns that may be missing from older schemas."""
        cols = {row[1] for row in c.execute("PRAGMA table_info(trades)").fetchall()}
        migrations = {
            "fees_estimate": "ALTER TABLE trades ADD COLUMN fees_estimate REAL DEFAULT 0",
            "slippage_estimate": "ALTER TABLE trades ADD COLUMN slippage_estimate REAL DEFAULT 0",
            "exit_reason": "ALTER TABLE trades ADD COLUMN exit_reason TEXT DEFAULT ''",
            "regime_at_entry": "ALTER TABLE trades ADD COLUMN regime_at_entry TEXT DEFAULT 'chop'",
            "fill_price": "ALTER TABLE trades ADD COLUMN fill_price REAL",
        }
        for col, sql in migrations.items():
            if col not in cols:
                c.execute(sql)

    def put_kv(self, key: str, value: Any) -> None:
        with self._lock, self._conn() as c:
            c.execute(
                "INSERT INTO key_values(key, value) VALUES(?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (key, json.dumps(value)),
            )

    def get_kv(self, key: str) -> Any:
        with self._lock, self._conn() as c:
            row = c.execute("SELECT value FROM key_values WHERE key=?", (key,)).fetchone()
        if not row:
            return None
        return json.loads(row["value"])

    def add_event(self, kind: str, level: str, message: str, payload: Optional[dict[str, Any]] = None) -> None:
        with self._lock, self._conn() as c:
            c.execute(
                "INSERT INTO events(ts, kind, level, message, payload) VALUES(?, ?, ?, ?, ?)",
                (int(time.time() * 1000), kind, level, message, json.dumps(payload or {})),
            )

    def add_decision(self, symbol: str, archetype: str, tqs: float, accepted: bool, reason: str, features: dict[str, Any]) -> None:
        with self._lock, self._conn() as c:
            c.execute(
                "INSERT INTO decisions(ts, symbol, archetype, tqs, accepted, reason, features) VALUES(?, ?, ?, ?, ?, ?, ?)",
                (int(time.time() * 1000), symbol, archetype, tqs, int(accepted), reason, json.dumps(features)),
            )

    def add_order(self, order: dict[str, Any]) -> None:
        with self._lock, self._conn() as c:
            c.execute(
                """
                INSERT INTO orders(ts, client_oid, order_id, symbol, side, price, size, status, post_only, payload)
                VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(time.time() * 1000),
                    order.get("client_oid"),
                    order.get("order_id"),
                    order.get("symbol"),
                    order.get("side"),
                    float(order.get("price", 0) or 0),
                    float(order.get("size", 0) or 0),
                    order.get("status"),
                    int(bool(order.get("post_only"))),
                    json.dumps(order),
                ),
            )

    def open_trade(self, symbol: str, entry_price: float, size: float, archetype: str,
                   features: dict[str, Any], fees_estimate: float = 0.0,
                   slippage_estimate: float = 0.0, regime_at_entry: str = "chop",
                   fill_price: Optional[float] = None) -> int:
        with self._lock, self._conn() as c:
            cur = c.execute(
                """
                INSERT INTO trades(open_ts, symbol, entry_price, size, archetype, features, status,
                                   fees_estimate, slippage_estimate, regime_at_entry, fill_price)
                VALUES(?, ?, ?, ?, ?, ?, 'open', ?, ?, ?, ?)
                """,
                (int(time.time() * 1000), symbol, entry_price, size, archetype,
                 json.dumps(features), fees_estimate, slippage_estimate, regime_at_entry, fill_price),
            )
            return int(cur.lastrowid)

    def close_trade(self, trade_id: int, exit_price: float, pnl_usdt: float,
                    r_multiple: float, label_hit_2r_before_stop: int,
                    exit_reason: str = "", fees_estimate: float = 0.0) -> None:
        with self._lock, self._conn() as c:
            c.execute(
                """
                UPDATE trades
                SET close_ts=?, exit_price=?, pnl_usdt=?, r_multiple=?, label_hit_2r_before_stop=?,
                    status='closed', exit_reason=?
                WHERE id=?
                """,
                (int(time.time() * 1000), exit_price, pnl_usdt, r_multiple,
                 label_hit_2r_before_stop, exit_reason, trade_id),
            )

    def save_model(self, version: str, threshold: float, sample_count: int, weights: dict[str, float], metrics: dict[str, Any]) -> None:
        with self._lock, self._conn() as c:
            c.execute(
                "INSERT INTO models(ts, version, threshold, sample_count, weights, metrics) VALUES(?, ?, ?, ?, ?, ?)",
                (int(time.time() * 1000), version, threshold, sample_count, json.dumps(weights), json.dumps(metrics)),
            )

    def latest_model(self) -> Optional[dict[str, Any]]:
        with self._lock, self._conn() as c:
            row = c.execute("SELECT * FROM models ORDER BY id DESC LIMIT 1").fetchone()
        if not row:
            return None
        out = dict(row)
        out["weights"] = json.loads(out["weights"])
        out["metrics"] = json.loads(out["metrics"] or "{}")
        return out

    def recent(self, table: str, limit: int = 100) -> list[dict[str, Any]]:
        if table not in {"events", "decisions", "orders", "trades", "models"}:
            return []
        with self._lock, self._conn() as c:
            rows = c.execute(f"SELECT * FROM {table} ORDER BY id DESC LIMIT ?", (int(limit),)).fetchall()
        out = [dict(r) for r in rows]
        for r in out:
            for key in ("payload", "features", "weights", "metrics"):
                if key in r and isinstance(r[key], str):
                    try:
                        r[key] = json.loads(r[key])
                    except Exception:
                        pass
        return out

    def stats(self) -> dict[str, Any]:
        with self._lock, self._conn() as c:
            closed = c.execute("SELECT COUNT(*) AS n FROM trades WHERE status='closed'").fetchone()["n"]
            wins = c.execute("SELECT COUNT(*) AS n FROM trades WHERE status='closed' AND pnl_usdt > 0").fetchone()["n"]
            pnl = c.execute("SELECT COALESCE(SUM(pnl_usdt),0) AS p FROM trades WHERE status='closed'").fetchone()["p"]
            pf_num = c.execute("SELECT COALESCE(SUM(pnl_usdt),0) AS p FROM trades WHERE status='closed' AND pnl_usdt > 0").fetchone()["p"]
            pf_den = c.execute("SELECT ABS(COALESCE(SUM(pnl_usdt),0)) AS p FROM trades WHERE status='closed' AND pnl_usdt < 0").fetchone()["p"]
            open_positions = c.execute("SELECT COUNT(*) AS n FROM trades WHERE status='open'").fetchone()["n"]

        profit_factor = float(pf_num / pf_den) if pf_den and pf_den > 0 else (float('inf') if pf_num > 0 else 0.0)
        return {
            "closed_trades": int(closed),
            "open_positions": int(open_positions),
            "win_rate": float((wins / closed) if closed else 0.0),
            "realized_pnl_usdt": float(pnl),
            "profit_factor": profit_factor,
        }

    def get_open_trades(self) -> list[dict[str, Any]]:
        with self._lock, self._conn() as c:
            rows = c.execute(
                "SELECT id, open_ts, symbol, entry_price, size, archetype, features, regime_at_entry FROM trades WHERE status='open' ORDER BY open_ts ASC"
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["features"] = json.loads(d.get("features") or "{}")
            out.append(d)
        return out

    def close_orphaned_trades(self, keep_ids: set[int]) -> int:
        """Close any open trades NOT in keep_ids (orphaned from prior runs)."""
        with self._lock, self._conn() as c:
            all_open = c.execute("SELECT id, symbol FROM trades WHERE status='open'").fetchall()
            closed = 0
            for row in all_open:
                if row["id"] not in keep_ids:
                    c.execute(
                        "UPDATE trades SET close_ts=?, exit_price=entry_price, pnl_usdt=0, r_multiple=0, label_hit_2r_before_stop=0, status='closed' WHERE id=?",
                        (int(time.time() * 1000), row["id"]),
                    )
                    closed += 1
            return closed

    def get_symbol_stats(self, symbol: str) -> Optional[dict[str, Any]]:
        with self._lock, self._conn() as c:
            row = c.execute("SELECT * FROM symbol_stats WHERE symbol=?", (symbol,)).fetchone()
        if not row:
            return None
        out = dict(row)
        out["recent_results"] = json.loads(out.get("recent_results") or "[]")
        return out

    def update_symbol_stats(self, symbol: str, pnl: float, r_multiple: float,
                            max_recent: int = 5, cooldown_ts: int = 0) -> None:
        with self._lock, self._conn() as c:
            row = c.execute("SELECT * FROM symbol_stats WHERE symbol=?", (symbol,)).fetchone()
            if row:
                d = dict(row)
                recent = json.loads(d.get("recent_results") or "[]")
                recent.append(r_multiple)
                recent = recent[-max_recent:]
                total = d["total_trades"] + 1
                wins = d["wins"] + (1 if pnl > 0 else 0)
                losses = d["losses"] + (1 if pnl < 0 else 0)
                all_r = json.loads(d.get("recent_results") or "[]") + [r_multiple]
                avg_r = sum(all_r[-20:]) / max(1, len(all_r[-20:]))
                last_loss_ts = int(time.time() * 1000) if pnl < 0 else d["last_loss_ts"]
                c.execute(
                    """UPDATE symbol_stats SET total_trades=?, wins=?, losses=?,
                       avg_r=?, recent_results=?, last_loss_ts=?, cooldown_until_ts=?
                       WHERE symbol=?""",
                    (total, wins, losses, avg_r, json.dumps(recent),
                     last_loss_ts, cooldown_ts, symbol),
                )
            else:
                recent = [r_multiple]
                c.execute(
                    """INSERT INTO symbol_stats(symbol, total_trades, wins, losses,
                       avg_r, recent_results, last_loss_ts, cooldown_until_ts)
                       VALUES(?, 1, ?, ?, ?, ?, ?, ?)""",
                    (symbol, 1 if pnl > 0 else 0, 1 if pnl < 0 else 0,
                     r_multiple, json.dumps(recent),
                     int(time.time() * 1000) if pnl < 0 else 0, cooldown_ts),
                )

    def all_symbol_stats(self) -> dict[str, dict[str, Any]]:
        with self._lock, self._conn() as c:
            rows = c.execute("SELECT * FROM symbol_stats").fetchall()
        out = {}
        for r in rows:
            d = dict(r)
            d["recent_results"] = json.loads(d.get("recent_results") or "[]")
            out[d["symbol"]] = d
        return out

    def training_rows(self, limit: int = 5000) -> list[dict[str, Any]]:
        with self._lock, self._conn() as c:
            rows = c.execute(
                """
                SELECT id, label_hit_2r_before_stop, features, r_multiple, pnl_usdt
                FROM trades
                WHERE status='closed' AND label_hit_2r_before_stop IS NOT NULL
                ORDER BY id DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
        out = [dict(r) for r in rows]
        for r in out:
            r["features"] = json.loads(r.get("features") or "{}")
        return out
