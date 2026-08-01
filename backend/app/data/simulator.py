"""Seeded BTC 15m simulator with regime shifts, used for offline development.

Generates realistic OHLCV candles: GBM drift with a sinusoidal macro cycle,
alternating high/low volatility regimes, volume clustering, and fat tails.
Completely independent of Binance — no network needed.
"""
from __future__ import annotations

import asyncio
import math
import random
import time
from typing import Callable

from app.core import config
from app.core.models import Candle

INTERVAL_MS = 15 * 60 * 1000
TICK_SECONDS = 1.0


def _candle_open_time() -> int:
    now = int(time.time() * 1000)
    return now - (now % INTERVAL_MS)


def generate_candles(count: int, start_price: float = 95000.0, seed: int | None = None) -> list[Candle]:
    rng = random.Random(seed if seed is not None else config.SEED)
    candles: list[Candle] = []
    price = start_price
    now = _candle_open_time()
    start_time = now - count * INTERVAL_MS

    for i in range(count):
        t = i / count
        macro_drift = 0.00006 * (1.0 + 0.6 * math.sin(t * 40.0))  # slow macro cycle
        regime = 1 if rng.random() < 0.35 else 0  # 35% волатильный режим
        sigma = 0.0035 if regime == 0 else 0.0075
        shock = rng.gauss(0, sigma)
        drift = macro_drift + shock

        # intra-candle path for OHLC realism
        steps = 12
        path = [price]
        for _ in range(steps):
            s = sigma / (steps ** 0.5)
            path.append(path[-1] * (1.0 + drift / steps + rng.gauss(0, s)))
        open_ = path[0]
        close = path[-1]
        high = max(path) * (1.0 + rng.random() * 0.0006)
        low = min(path) * (1.0 - rng.random() * 0.0006)
        volume = rng.lognormvariate(0, 0.8) * (1000 if regime == 1 else 600)
        base_vol = 420.0
        volume = abs(volume) + base_vol

        candles.append(
            Candle(
                open_time=start_time + i * INTERVAL_MS,
                open=round(open_, 2),
                high=round(high, 2),
                low=round(low, 2),
                close=round(close, 2),
                volume=round(volume, 4),
                close_time=start_time + (i + 1) * INTERVAL_MS - 1,
                closed=True,
            )
        )
        price = close
    return candles


async def stream_candles(on_candle: Callable[[Candle], None]) -> None:
    """Emit realistic realtime klines ~1/sec, one 15m candle per 900 ticks.

    Emits the live in-progress candle every tick, closes it at candle end,
    then starts the next one. Makes the engine behave exactly as it would on
    a live feed.
    """
    rng = random.Random(config.SEED + 1)
    now = _candle_open_time()
    open_time = now
    open_price = 95000.0
    close = open_price
    high = open_price
    low = open_price
    volume = 0.0
    sigma = 0.0035

    def next_open_time(ot: int) -> int:
        return ot + INTERVAL_MS

    while True:
        start_wall = time.time()
        sigma = 0.0075 if rng.random() < 0.35 else 0.0035
        drift = 0.00002 + rng.gauss(0, sigma)
        # generate a path for the current tick
        step = close * (1.0 + drift + rng.gauss(0, sigma))
        ts = int(time.time() * 1000)
        high = max(high, step)
        low = min(low, step)
        volume += rng.lognormvariate(0, 0.8) * 1.0

        candle = Candle(
            open_time=open_time,
            open=round(open_price, 2),
            high=round(high, 2),
            low=round(low, 2),
            close=round(step, 2),
            volume=round(volume, 4),
            close_time=ts,
            closed=False,
        )
        on_candle(candle)
        close = step

        elapsed = time.time() - start_wall
        await asyncio.sleep(max(0.0, TICK_SECONDS - elapsed))

        if int(time.time() * 1000) >= open_time + INTERVAL_MS:
            final = Candle(
                open_time=open_time,
                open=round(open_price, 2),
                high=round(high, 2),
                low=round(low, 2),
                close=round(close, 2),
                volume=round(volume, 4),
                close_time=open_time + INTERVAL_MS - 1,
                closed=True,
            )
            on_candle(final)
            open_time = next_open_time(open_time)
            open_price = close
            high = close
            low = close
            volume = 0.0
