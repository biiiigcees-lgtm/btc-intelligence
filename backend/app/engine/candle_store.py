"""Holds the candle window: closed history + the live in-progress candle."""
from __future__ import annotations

import threading

from app.core.models import Candle

CLOSED_LIMIT = 1000


class CandleStore:
    def __init__(self, candles: list[Candle] | None = None) -> None:
        self._lock = threading.Lock()
        self._closed: list[Candle] = []
        self._live: Candle | None = None
        if candles:
            self._closed = list(candles)

    # ----- mutation -----

    def apply_kline(self, candle: Candle) -> bool:
        """Upsert the current kline.

        Returns True when a candle just closed (a boundary event the engine
        uses to recompute full indicators).
        """
        with self._lock:
            if candle.closed:
                event = False
                if self._live is not None and self._live.open_time == candle.open_time:
                    self._live = None
                    event = True
                self._closed.append(candle)
                if len(self._closed) > CLOSED_LIMIT:
                    self._closed = self._closed[-CLOSED_LIMIT:]
                return event
            # live (in-progress) candle: upsert by open_time
            if self._live is not None and self._live.open_time == candle.open_time:
                self._live = candle
            elif self._live is None or candle.open_time >= self._live.open_time:
                self._live = candle
            return False

    def close_live_candle(self) -> None:
        """Forces the live candle closed (used by the simulator at candle end)."""
        with self._lock:
            if self._live is None:
                return
            self._closed.append(self._live)
            if len(self._closed) > CLOSED_LIMIT:
                self._closed = self._closed[-CLOSED_LIMIT:]
            self._live = None

    # ----- reads -----

    @property
    def live_candle(self) -> Candle | None:
        with self._lock:
            return self._live

    def snapshot(self) -> list[Candle]:
        """All candles for analysis: closed history + live candle if present."""
        with self._lock:
            out = list(self._closed)
            if self._live is not None:
                out.append(self._live)
            return out

    def closed_snapshots(self) -> list[Candle]:
        with self._lock:
            return list(self._closed)

    def last_closed(self) -> Candle | None:
        with self._lock:
            if self._closed:
                return self._closed[-1]
            return None

    def last_price(self) -> float:
        with self._lock:
            if self._live is not None:
                return self._live.close
            if self._closed:
                return self._closed[-1].close
            return 0.0

    def recent(self, n: int) -> list[Candle]:
        with self._lock:
            out = list(self._closed)
            if self._live is not None:
                out.append(self._live)
            return out[-n:]
