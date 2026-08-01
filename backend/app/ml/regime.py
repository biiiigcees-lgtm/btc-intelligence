"""Adaptive market regime detector.

Classifies the current candle into one of:
  Strong/Weak Bull, Strong/Weak Bear, Range, Compression, Expansion,
  Breakout, False Breakout, Trend Exhaustion, High/Low Volatility,
  News Volatility.

Output is a RegimeSnapshot usable by the meta-model to gate model weights.
"""
from __future__ import annotations

from typing import Any

from app.core.models import IndicatorSnapshot, RegimeSnapshot
from app.engine import indicators as ind


def detect(indicators: IndicatorSnapshot | None, features: dict[str, Any],
           candles: list[Any] | None = None) -> RegimeSnapshot:
    if indicators is None:
        return RegimeSnapshot(name="Warmup", confidence=0.0)

    adx = indicators.adx or 0.0
    chop = indicators.chop or 50.0
    atr_pct = indicators.atr_percentile or 0.5
    rel_vol = indicators.rel_vol or 1.0
    entropy = indicators.entropy or 0.9
    ema_fast = indicators.ema_fast
    ema_slow = indicators.ema_slow

    # trend bias from feature engineering (mirrors Pine's emaSpreadF + dmi)
    trend = float(features.get("ema_spread", 0.0))
    momentum = float(features.get("rsi", 0.0))
    st_dir = int(features.get("supertrend_dir", 0))

    spread = (ema_fast - ema_slow) if (ema_fast is not None and ema_slow is not None) else 0.0

    # squeeze = BBand width below Keltner width
    squeeze = False
    if indicators.bb_upper and indicators.bb_lower and indicators.kc_upper and indicators.kc_lower:
        bb_w = indicators.bb_upper - indicators.bb_lower
        kc_w = indicators.kc_upper - indicators.kc_lower
        squeeze = bb_w < kc_w

    trending = adx > 20.0 and chop < 55.0
    ranging = chop > 58.0 and adx < 18.0
    volatile = atr_pct > 0.65 and rel_vol > 1.1
    low_vol = atr_pct < 0.30
    expanding = atr_pct > 0.8 and rel_vol > 1.3
    compressing = squeeze and atr_pct < 0.4

    # Bull/Bear strength
    strong_bull = trending and spread > 0 and trend > 0.15 and st_dir >= 0 and momentum > 0.05
    weak_bull = trending and spread > 0 and not (strong_bull)
    strong_bear = trending and spread < 0 and trend < -0.15 and st_dir <= 0 and momentum < -0.05
    weak_bear = trending and spread < 0 and not (strong_bear)

    # Exhaustion look: RSI extreme + price stretched from VWAP
    rsi = indicators.rsi or 50.0
    exhaustion = (rsi > 72.0 or rsi < 28.0) and entropy < 0.55
    news_vol = volatile and entropy > 0.85 and rel_vol > 1.6

    name = "Mixed"
    base = 0.0
    if news_vol:
        name = "News Volatility"
    elif exhaustion and (strong_bull or weak_bull):
        name = "Trend Exhaustion"
        base = 0.2
    elif exhaustion and (strong_bear or weak_bear):
        name = "Trend Exhaustion"
        base = -0.2
    elif strong_bull:
        name = "Strong Bull"
        base = 0.9
    elif strong_bear:
        name = "Strong Bear"
        base = -0.9
    elif weak_bull:
        name = "Weak Bull"
        base = 0.4
    elif weak_bear:
        name = "Weak Bear"
        base = -0.4
    elif expanding:
        name = "Expansion"
    elif compressing:
        name = "Compression"
    elif ranging:
        name = "Range"
    elif trending:
        name = "Trend"
    elif volatile:
        name = "High Volatility"
    elif low_vol:
        name = "Low Volatility"
    else:
        name = "Mixed"

    # breakout / false breakout refinement from candles
    if candles is not None and len(candles) >= 21:
        closes = [c.close for c in candles]
        highs = [c.high for c in candles]
        lows = [c.low for c in candles]
        donch_up = max(highs[-21:-1])
        donch_dn = min(lows[-21:-1])
        last = closes[-1]
        if last > donch_up and rel_vol > 1.0:
            name = "Breakout"
            base = 0.7
        elif last < donch_dn and rel_vol > 1.0:
            name = "Breakout"
            base = -0.7

    truth = {"adx": adx, "chop": chop, "atr_percentile": atr_pct, "rel_vol": rel_vol,
             "entropy": entropy, "squeeze": squeeze}
    confidence = 0.0
    if name in ("Strong Bull", "Weak Bull", "Strong Bear", "Weak Bear"):
        confidence = min(1.0, 0.4 + adx / 40.0 + (1.0 - chop / 100.0) * 0.3)
    elif name in ("Range",):
        confidence = min(1.0, 0.4 + (chop - 50.0) / 50.0)
    elif name in ("Compression", "Expansion"):
        confidence = 0.5 + abs(atr_pct - 0.5)
    elif name == "News Volatility":
        confidence = 0.6 + rel_vol / 5.0
    else:
        confidence = 0.35

    return RegimeSnapshot(
        name=name,
        trend=base,
        momentum=momentum,
        volatility=float(atr_pct),
        confidence=float(min(confidence, 1.0)),
        details=truth,
    )
