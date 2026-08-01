"""Feature extraction for ML models.

`extract_rows` returns one scale-free feature row per candle (aligned to the
candle list). `last_row` returns just the final row. Mirrors the Pine system's
adaptive feature engineering: RSI spread, MACD, volume, VWAP distance,
structure, volatility, candle pattern.
"""
from __future__ import annotations

import numpy as np

from app.core.models import Candle
from app.engine import indicators as ind

FEATURE_NAMES = [
    "ema_spread", "rsi", "macd", "volume", "vwap",
    "cmf", "atr_percentile", "candle", "trend",
    "momentum", "volatility", "structure", "super_dmi", "reg_slope",
]


def _session_anchors(candles: list[Candle]) -> np.ndarray:
    n = len(candles)
    session = np.zeros(n, dtype=int)
    prev_day = None
    for i in range(n):
        day = candles[i].open_time // 86400000
        if day != prev_day:
            session[i] = 1
            prev_day = day
    return np.cumsum(session) - 1


def extract_rows(candles: list[Candle]) -> np.ndarray:
    """Returns an (n, len(FEATURE_NAMES)) float array of features per bar.

    Only historical entries (the last bar is intentionally excluded) are used
    as a training/search cohort by the Lorentzian classifier.
    """
    n = len(candles)
    if n == 0:
        return np.zeros((0, len(FEATURE_NAMES)))

    opens = np.array([c.open for c in candles], dtype=float)
    highs = np.array([c.high for c in candles], dtype=float)
    lows = np.array([c.low for c in candles], dtype=float)
    closes = np.array([c.close for c in candles], dtype=float)
    volumes = np.array([c.volume for c in candles], dtype=float)

    atr_v = ind.atr(highs, lows, closes, 14)
    ema_fast = ind.ema(closes, 7)
    ema_slow = ind.ema(closes, 25)
    rsi_v = ind.rsi(closes, 9)
    _, _, macd_hist = ind.macd(closes, 6, 13, 4)
    rel_vol = volumes / np.where(ind.sma(volumes, 12) < ind.EPS, ind.EPS, ind.sma(volumes, 12))
    vol_fast = ind.ema(volumes, 8)
    vol_slow = ind.ema(volumes, 16)
    vol_osc = (vol_fast - vol_slow) / np.where(vol_slow < ind.EPS, ind.EPS, vol_slow)
    cmf_v = ind.cmf(highs, lows, closes, volumes, 14)
    plus_di, minus_di, adx_v = ind.adx(highs, lows, closes, 9)

    # rolling linear regression slope (Pine ta.linreg slope equivalent), per bar
    def _linreg_slope(series: np.ndarray, length: int = 25) -> np.ndarray:
        out = np.zeros_like(series, dtype=float)
        x = np.arange(length, dtype=float)
        x_mean = x.mean()
        denom = float(np.sum((x - x_mean) ** 2))
        for i in range(length - 1, len(series)):
            y = series[i - length + 1:i + 1]
            y_mean = y.mean()
            out[i] = float(np.sum((x - x_mean) * (y - y_mean)) / denom)
        return out

    reg_slope = _linreg_slope(closes)

    atr_vals = atr_v[~np.isnan(atr_v)]
    atr_min = float(np.min(atr_vals)) if len(atr_vals) else 0.0
    atr_max = float(np.max(atr_vals)) if len(atr_vals) else 1.0
    atr_pct = np.clip((atr_v - atr_min) / (atr_max - atr_min), 0.0, 1.0)
    atr_safe = np.where(atr_v < ind.EPS, 1.0, atr_v)

    vwap_all = ind.vwap(highs, lows, closes, volumes)
    anchors = _session_anchors(candles)
    avwap_all = ind.anchored_vwap(highs, lows, closes, volumes, anchors)

    rows = np.full((n, len(FEATURE_NAMES)), 0.0, dtype=float)
    for i in range(n):
        atr_i = float(atr_safe[i])
        rows[i, 0] = ind.norm_signed(ema_fast[i] - ema_slow[i], atr_i * 1.5)
        rows[i, 1] = ind.norm_signed(rsi_v[i] - 50.0, 20.0)
        rows[i, 2] = ind.norm_signed(macd_hist[i], atr_i * 1.2)
        rows[i, 3] = ind.norm_signed((rel_vol[i] - 1.0) * 1.2 + vol_osc[i] * 1.2, 0.8)
        rows[i, 4] = ind.norm_signed(closes[i] - avwap_all[i], atr_i * 2.0)
        rows[i, 5] = ind.norm_signed(cmf_v[i], 0.2)
        rows[i, 6] = atr_pct[i]
        rows[i, 7] = ind.candle_score(opens[i], highs[i], lows[i], closes[i])
        rows[i, 8] = ind.norm_signed(plus_di[i] - minus_di[i], 20.0)
        rows[i, 9] = ind.norm_signed(adx_v[i] / 35.0, 1.0)
        rows[i, 10] = ind.norm_signed((rows[i, 3] - 0.5) * 2.0 + (rows[i, 6] - 0.5) * 2.0, 1.0)
        rows[i, 11] = 0.0  # structure: populated by the engine per-bar (BOS/sweep)
        rows[i, 12] = ind.norm_signed(plus_di[i] - minus_di[i], 25.0)
        rows[i, 13] = ind.norm_signed(reg_slope[i], atr_i * 0.8)
    return rows


def last_row(candles: list[Candle]) -> np.ndarray:
    rows = extract_rows(candles)
    if rows.shape[0] == 0:
        return np.zeros(len(FEATURE_NAMES))
    return rows[-1]


def label_for(candles: list[Candle], idx: int, horizon: int = 1) -> int:
    """Bullish label for bar idx: 1 if close[idx+horizon] > close[idx], else -1."""
    n = len(candles)
    if idx + horizon >= n:
        return 0
    return 1 if candles[idx + horizon].close > candles[idx].close else -1
