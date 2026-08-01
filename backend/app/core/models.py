"""Pydantic schemas shared between the engine and the API."""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class Candle(BaseModel):
    open_time: int
    open: float
    high: float
    low: float
    close: float
    volume: float
    close_time: int
    closed: bool = True


class Tick(BaseModel):
    price: float
    ts: int  # milliseconds
    side: str = "neutral"  # "buy" | "sell" | "neutral"
    size: float = 0.0


class IndicatorSnapshot(BaseModel):
    ts: int  # candle close_time (ms)
    ema_fast: float | None = None
    ema_slow: float | None = None
    vwap: float | None = None
    avwap: float | None = None
    rsi: float | None = None
    macd: float | None = None
    macd_signal: float | None = None
    macd_hist: float | None = None
    stoch_rsi: float | None = None
    cci: float | None = None
    mfi: float | None = None
    atr: float | None = None
    adx: float | None = None
    supertrend: float | None = None
    supertrend_dir: int = 0
    bb_upper: float | None = None
    bb_lower: float | None = None
    kc_upper: float | None = None
    kc_lower: float | None = None
    hma: float | None = None
    chop: float | None = None
    entropy: float | None = None
    atr_percentile: float | None = None
    rel_vol: float | None = None
    obv: float | None = None
    cmf: float | None = None


class RegimeSnapshot(BaseModel):
    name: str = "Unknown"
    trend: float = 0.0  # signed trend bias in [-1, 1]
    momentum: float = 0.0
    volatility: float = 0.0  # 0..1
    confidence: float = 0.0  # 0..1
    details: dict[str, Any] = Field(default_factory=dict)


class ModelOutput(BaseModel):
    name: str
    p_up: float  # calibrated probability of bullish 15m close in [0,1]
    weight: float = 0.0  # contribution to the fusion


class Prediction(BaseModel):
    ts: int
    label: str = "NO_TRADE"
    p_up: float = 0.5
    p_down: float = 0.5
    confidence: float = 0.0
    models: list[ModelOutput] = Field(default_factory=list)
    regime: RegimeSnapshot = Field(default_factory=RegimeSnapshot)
    explanation: str = ""
    reasons: list[str] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)
    invalidation: float | None = None
    features_digest: dict[str, float] = Field(default_factory=dict)


# ------------------- Target Session -------------------


class TargetSession(BaseModel):
    session_id: str
    target: float
    candle_open_time: int
    candle_close_time: int
    created_at: int
    current_price: float
    creation_price: float | None = None
    creation_p_above: float | None = None
    creation_atr: float | None = None
    distance: float = 0.0
    p_above: float = 0.5
    p_below: float = 0.5
    p_hit: float = 0.5  # calibrated probability the candle closes on/above target
    confidence: float = 0.0
    signal: str = "NO_TRADE"
    countdown_ms: int = 0
    reasons: list[str] = Field(default_factory=list)
    below_reasons: list[str] = Field(default_factory=list)
    status: str = "running"  # "running" | "completed"
    outcome: str | None = None  # "hit" | "miss" | None
    candle_open: float = 0.0
    candle_high: float = 0.0
    candle_low: float = 0.0
    worst_path_prob: float = 0.5  # p(touch target or higher) — for exploration
    terminals: list[float] = Field(default_factory=lambda: [])  # 5/25/50/75/95 percentiles
    cone: list[dict] = Field(default_factory=list)  # probability cone points for the chart


# ------------------- Live State -------------------


class LiveState(BaseModel):
    last_price: float = 0.0
    last_ts: int = 0
    source: str = "idle"  # "binance" | "simulator" | "idle"
    candle: Candle | None = None
    candles: list[Candle] = Field(default_factory=list)
    indicators: IndicatorSnapshot | None = None
    regime: RegimeSnapshot = Field(default_factory=RegimeSnapshot)
    prediction: Prediction = Field(default_factory=Prediction)
    target_session: TargetSession | None = None
    engine_running: bool = False
    uptime_s: float = 0.0
    session_updates: int = 0
