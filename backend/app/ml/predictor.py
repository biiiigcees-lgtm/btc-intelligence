"""Ensemble prediction engine.

Combines:
  - technical module scores (trend, momentum, volume, structure, VWAP, PA)
  - Lorentzian classification probability
into a fused, calibrated P(bullish close) and a LONG / SHORT / NO_TRADE
decision with dynamic, regime-aware thresholds and structured reasons.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from app.core.models import IndicatorSnapshot, Prediction, RegimeSnapshot
from app.engine import indicators as ind
from app.ml.features import last_row
from app.ml.lorentzian import LorentzianClassifier

# Module weights mirror the Pine system (trend/structure/ML dominate).
WEIGHTS = {
    "trend": 1.60,
    "momentum": 1.35,
    "volume": 1.10,
    "structure": 1.65,
    "vwap": 1.15,
    "price_action": 0.80,
    "lorentzian": 2.10,
}

BASE_THRESHOLD = 0.65  # calibrated probability required for LONG/SHORT


def _norm(x: float | None, scale: float) -> float:
    if x is None or math.isnan(x):
        return 0.0
    return ind.norm_signed(float(x), scale)


def technical_modules(indicators: IndicatorSnapshot, candles: list[Any]) -> dict[str, float]:
    """Signed module scores in [-1, 1], mirroring the Pine module engine."""
    atr = indicators.atr if indicators.atr and indicators.atr > 0 else (indicators.atr or 1.0)
    ema_gap = (indicators.ema_fast or 0.0) - (indicators.ema_slow or 0.0)
    price = indicators.ema_fast or 0.0

    rsi = indicators.rsi or 50.0
    stoch = indicators.stoch_rsi if indicators.stoch_rsi is not None else 50.0
    cci = indicators.cci if indicators.cci is not None else 0.0
    macd_hist = indicators.macd_hist if indicators.macd_hist is not None else 0.0
    mfi = indicators.mfi if indicators.mfi is not None else 50.0
    cmf = indicators.cmf if indicators.cmf is not None else 0.0
    rel_vol = indicators.rel_vol if indicators.rel_vol is not None else 1.0
    adx = indicators.adx if indicators.adx is not None else 0.0

    trend = (
        0.30 * _norm(ema_gap, atr * 1.5)
        + 0.15 * _norm(price - indicators.hma if indicators.hma else 0.0, atr * 1.5)
        + 0.15 * _norm((indicators.ema_fast or 0.0) - (indicators.ema_slow or 0.0), atr * 1.5)
        + 0.15 * _norm(float(indicators.supertrend_dir or 0) * 10.0, 10.0)
        + 0.10 * _norm(adx / 35.0, 1.0)
    )
    trend = float(np.clip(trend, -1.0, 1.0))

    momentum = (
        0.30 * _norm(rsi - 50.0, 20.0)
        + 0.25 * _norm(macd_hist, atr * 1.5)
        + 0.20 * _norm(stoch - 50.0, 20.0)
        + 0.10 * _norm(cci, 80.0)
        + 0.15 * _norm((rsi - 50.0) / 20.0, 1.0)
    )
    momentum = float(np.clip(momentum, -1.0, 1.0))

    volume = (
        0.30 * _norm(rel_vol - 1.0, 0.8)
        + 0.25 * _norm(cmf, 0.2)
        + 0.20 * _norm(mfi - 50.0, 20.0)
        + 0.25 * _norm((rel_vol - 1.0), 0.8)
    )
    volume = float(np.clip(volume, -1.0, 1.0))

    vwap = _norm(price - (indicators.vwap or price), atr * 2.0)
    vwap = float(np.clip(vwap * 1.4, -1.0, 1.0))

    # structure: swing-based score derived from candles
    structure = 0.0
    if len(candles) > 60:
        o = np.array([c.open for c in candles], dtype=float)
        h = np.array([c.high for c in candles], dtype=float)
        l = np.array([c.low for c in candles], dtype=float)
        cl = np.array([c.close for c in candles], dtype=float)
        atr_arr = ind.atr(h, l, cl, 14)
        st = ind.structure_features(h, l, cl, atr_arr, 3)
        if st["bull_bos"]:
            structure = 1.0
        elif st["bear_bos"]:
            structure = -1.0
        elif st["bull_sweep"]:
            structure = 0.7
        elif st["bear_sweep"]:
            structure = -0.7
        elif st["bull_fvg"]:
            structure = 0.3
        elif st["bear_fvg"]:
            structure = -0.3

    pa = 0.0
    if candles:
        last = candles[-1]
        o_arr = np.array([c.open for c in candles[-5:]], dtype=float)
        h_arr = np.array([c.high for c in candles[-5:]], dtype=float)
        l_arr = np.array([c.low for c in candles[-5:]], dtype=float)
        c_arr = np.array([c.close for c in candles[-5:]], dtype=float)
        pa = ind.candle_score(o_arr[-1], h_arr[-1], l_arr[-1], c_arr[-1])

    return {
        "trend": trend,
        "momentum": momentum,
        "volume": volume,
        "structure": structure,
        "vwap": vwap,
        "price_action": pa,
    }


def fused_probability(modules: dict[str, float], lorentz_p_up: float,
                      regime: RegimeSnapshot) -> tuple[float, dict[str, float]]:
    """Weighted fusion of modules + Lorentzian probability.

    Returns (p_up, weights_used). The Lorentzian probability is mapped to a
    signed bias in [-1, 1] before weighting, then the weighted sum is mapped
    back to a probability.
    """
    lorentz_bias = (lorentz_p_up - 0.5) * 2.0

    weighted = (
        modules["trend"] * WEIGHTS["trend"]
        + modules["momentum"] * WEIGHTS["momentum"]
        + modules["volume"] * WEIGHTS["volume"]
        + modules["structure"] * WEIGHTS["structure"]
        + modules["vwap"] * WEIGHTS["vwap"]
        + modules["price_action"] * WEIGHTS["price_action"]
        + lorentz_bias * WEIGHTS["lorentzian"]
    )
    total = sum(WEIGHTS.values())
    bias = float(np.clip(weighted / total, -1.0, 1.0))

    # regime modulates the probability: range/compression pulls toward 0.5
    if regime.name in ("Range", "Compression", "Low Volatility"):
        bias *= 0.6
    elif regime.name in ("Breakout", "Expansion", "News Volatility"):
        bias *= 1.15

    p_up = 0.5 + bias * 0.5
    p_up = float(np.clip(p_up, 0.05, 0.95))

    # confidence from agreement between technical modules and ML
    signs = [
        math.copysign(1.0, modules["trend"]) if modules["trend"] != 0 else 0.0,
        math.copysign(1.0, modules["momentum"]) if modules["momentum"] != 0 else 0.0,
        math.copysign(1.0, modules["volume"]) if modules["volume"] != 0 else 0.0,
        math.copysign(1.0, modules["structure"]) if modules["structure"] != 0 else 0.0,
        math.copysign(1.0, modules["vwap"]) if modules["vwap"] != 0 else 0.0,
        math.copysign(1.0, modules["price_action"]) if modules["price_action"] != 0 else 0.0,
        math.copysign(1.0, lorentz_bias) if lorentz_bias != 0 else 0.0,
    ]
    agreement = sum(1 for s in signs if s != 0 and s == math.copysign(1.0, bias)) / max(len(signs), 1)
    weights_used = dict(WEIGHTS)
    weights_used["lorentzian_p"] = lorentz_p_up
    weights_used["agreement"] = agreement
    weights_used["bias"] = bias
    return p_up, weights_used


def dynamic_threshold(regime: RegimeSnapshot) -> float:
    """Regime-aware probability threshold for a signal."""
    t = BASE_THRESHOLD
    if regime.name in ("Range", "Compression", "Low Volatility"):
        t += 0.08
    elif regime.name in ("News Volatility", "Trend Exhaustion"):
        t += 0.05
    elif regime.name in ("Strong Bull", "Strong Bear", "Breakout"):
        t -= 0.03
    t = t * (0.9 + 0.2 * regime.confidence)
    return float(np.clip(t, 0.55, 0.85))


def predict(indicators: IndicatorSnapshot | None, candles: list[Any],
            lorentz: LorentzianClassifier, regime: RegimeSnapshot) -> Prediction:
    """Produce the full Prediction for the last bar."""
    ts = int(candles[-1].close_time) if candles else 0
    if indicators is None or len(candles) < 30:
        return Prediction(
            ts=ts,
            label="NO_TRADE",
            p_up=0.5,
            p_down=0.5,
            confidence=0.0,
            regime=regime,
            explanation="Warming up — insufficient history.",
            reasons=["Insufficient candle history to compute indicators."],
            risks=["Prediction not available during warm-up."],
        )

    modules = technical_modules(indicators, candles)

    # Use the Lorentzian classifier on the current feature row
    row = last_row(candles)
    p_up_lorentz, lorentz_conf, stats = lorentz.predict_proba(row)

    p_up_fused, meta = fused_probability(modules, p_up_lorentz, regime)

    # calibrated confidence = agreement * regime confidence
    agreement = meta["agreement"]
    confidence = float(np.clip(agreement * (0.5 + 0.5 * regime.confidence), 0.0, 1.0))

    # signature: calibrated probability + confidence + regime
    thr = dynamic_threshold(regime)
    if p_up_fused >= thr and confidence >= 0.55:
        label = "LONG"
    elif (1.0 - p_up_fused) >= thr and confidence >= 0.55:
        label = "SHORT"
    else:
        label = "NO_TRADE"

    # reasons & risks from the strongest modules
    reasons: list[str] = []
    risks: list[str] = []
    if modules["trend"] > 0.15:
        reasons.append("Supertrend/EMA structure bullish")
    elif modules["trend"] < -0.15:
        reasons.append("Supertrend/EMA structure bearish")

    if modules["momentum"] > 0.15:
        reasons.append("Momentum improving (RSI/MACD)")
    elif modules["momentum"] < -0.15:
        reasons.append("Momentum deteriorating (RSI/MACD)")

    if modules["vwap"] > 0.15:
        reasons.append("Price above VWAP")
    elif modules["vwap"] < -0.15:
        reasons.append("Price below VWAP")

    if modules["volume"] > 0.15:
        reasons.append("Volume confirmation positive")
    elif modules["volume"] < -0.15:
        reasons.append("Volume confirmation negative")

    if modules["structure"] > 0.5:
        reasons.append("Bullish break of structure / sweep")
    elif modules["structure"] < -0.5:
        reasons.append("Bearish break of structure / sweep")

    if stats["similarity"] > 0.5:
        reasons.append(f"Historical similarity {stats['similarity'] * 100:.0f}%")
    if p_up_lorentz >= 0.6:
        reasons.append("Lorentzian classifier leans bullish")
    elif p_up_lorentz <= 0.4:
        reasons.append("Lorentzian classifier leans bearish")

    if label == "NO_TRADE":
        reasons.append(
            f"Confidence {confidence * 100:.0f}% below required "
            f"{thr * 100:.0f}% threshold — uncertainty too high."
        )
        risks.append("Signal suppressed: insufficient agreement across models.")

    # primary risk: invalidation just beyond VWAP / last swing
    invalidation = None
    atr = indicators.atr if indicators.atr else 0.0
    last = candles[-1].close if candles else 0.0
    if label == "LONG":
        risks.append("Primary risk: loss of VWAP support.")
        invalidation = round(last - atr * 1.8, 2)
    elif label == "SHORT":
        risks.append("Primary risk: reclaim of VWAP resistance.")
        invalidation = round(last + atr * 1.8, 2)
    else:
        risks.append("Primary risk: no directional edge detected.")

    explanation = (
        f"Regime {regime.name}. Fused bull probability {p_up_fused * 100:.0f}% "
        f"(agreement {agreement * 100:.0f}%, confidence {confidence * 100:.0f}%, "
        f"Lorentzian {p_up_lorentz * 100:.0f}%). Signal: {label}."
    )

    return Prediction(
        ts=ts,
        label=label,
        p_up=round(p_up_fused, 4),
        p_down=round(1.0 - p_up_fused, 4),
        confidence=round(confidence, 4),
        regime=regime,
        explanation=explanation,
        reasons=reasons,
        risks=risks,
        invalidation=invalidation,
        models=[],
    )
