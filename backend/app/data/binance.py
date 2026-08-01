"""Binance public market-data client — REST kline backfill + WebSocket kline stream.

This module ONLY touches public market data endpoints. There is no order
routing, no private API usage, and no credentials anywhere in this project.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Callable

import httpx
import websockets

from app.core import config
from app.core.models import Candle

log = logging.getLogger("binance")

_TIMEOUT = httpx.Timeout(10.0)


def _interval_to_ms(interval: str) -> int:
    unit = interval[-1]
    value = int(interval[:-1])
    mult = {"m": 60_000, "h": 3_600_000, "d": 86_400_000, "w": 604_800_000}.get(unit)
    if mult is None:
        raise ValueError(f"Unsupported interval: {interval}")
    return value * mult


async def _request(client: httpx.AsyncClient, path: str, params: dict) -> list:
    resp = await client.get(f"{config.BINANCE_REST_BASE}{path}", params=params)
    resp.raise_for_status()
    return resp.json()


async def fetch_klines(
    limit: int = 1000,
    start_ms: int | None = None,
    end_ms: int | None = None,
) -> list[Candle]:
    """Fetch 15m klines. Binance caps a single request at 1000 candles."""
    params: dict = {"symbol": config.SYMBOL, "interval": config.INTERVAL, "limit": min(limit, 1000)}
    if start_ms is not None:
        params["startTime"] = start_ms
    if end_ms is not None:
        params["endTime"] = end_ms
    async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
        rows = await _request(client, "/api/v3/klines", params)
    candles = []
    for r in rows:
        candles.append(
            Candle(
                open_time=int(r[0]),
                open=float(r[1]),
                high=float(r[2]),
                low=float(r[3]),
                close=float(r[4]),
                volume=float(r[5]),
                close_time=int(r[6]),
                closed=True,
            )
        )
    return candles


async def fetch_recent(limit: int = 1000) -> list[Candle]:
    """Fetch the most recent candles up to the last closed 15m bar."""
    now = int(time.time() * 1000)
    interval_ms = _interval_to_ms(config.INTERVAL)
    end = now - (now % interval_ms) - interval_ms  # last fully closed candle's close_time
    start = end - (limit - 1) * interval_ms
    return await fetch_klines(limit=limit, start_ms=start, end_ms=end)


async def stream_klines(on_kline: Callable[[Candle], None]) -> None:
    """Subscribe to the realtime kline stream for the current in-progress 15m bar.

    Reconnects with exponential backoff on drops. Updates the in-progress
    candle; closes it when the K-line closes; then waits for the next candle.
    """
    stream = f"{config.SYMBOL.lower()}@kline_{config.INTERVAL}"
    url = f"{config.BINANCE_WS_BASE}/{stream}"
    backoff = 1.0
    while True:
        try:
            async with websockets.connect(url, ping_interval=20, ping_timeout=20) as ws:
                backoff = 1.0
                log.info("WS connected: %s", stream)
                while True:
                    raw = await ws.recv()
                    msg = json.loads(raw)
                    if msg.get("e") != "kline":
                        continue
                    k = msg["k"]
                    on_kline(
                        Candle(
                            open_time=int(k["t"]),
                            open=float(k["o"]),
                            high=float(k["h"]),
                            low=float(k["l"]),
                            close=float(k["c"]),
                            volume=float(k["v"]),
                            close_time=int(k["T"]),
                            closed=bool(k["x"]),
                        )
                    )
        except (websockets.ConnectionClosed, OSError, asyncio.TimeoutError) as exc:
            log.warning("WS dropped (%s); reconnecting in %.1fs", exc, backoff)
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2.0, 30.0)
