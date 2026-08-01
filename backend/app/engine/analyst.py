"""Turns candle history into the full indicator snapshot for the last bar."""
from __future__ import annotations

from typing import Any

import numpy as np

from app.core.models import Candle, IndicatorSnapshot
from app.engine import indicators as ind


def _arrays(candles: list[Candle]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    opens = np.array([c.open for c in candles], dtype=float)
    highs = np.array([c.high for c in candles], dtype=float)
    lows = np.array([c.low for c in candles], dtype=float)
    closes = np.array([c.close for c in candles], dtype=float)
    volumes = np.array([c.volume for c in candles], dtype=float)
    return opens, highs, lows, closes, volumes


def build_features(candles: list[Candle]) -> dict[str, Any]:
    """Feature vector for the last bar, used by the ML models.

    Mirrors the Pine system's adaptive feature engineering (scale-free,
    normalized to [-1, 1] or [0, 1]).
    """
    n = len(candles)
    if n == 0:
        return {}
    _, highs, lows, closes, volumes = _arrays(candles)

    atr_v = ind.atr(highs, lows, closes, 14)
    atr_last = float(atr_v[-1]) if not np.isnan(atr_v[-1]) else 0.0

    ema_fast = ind.ema(closes, 7)
    ema_slow = ind.ema(closes, 25)
    kama_v = ind.kama(closes, 14)
    hma_v = ind.hma(closes, 21)

    _, _, adx_v = ind.adx(highs, lows, closes, 9)
    _, supertrend_dir = ind.supertrend(highs, lows, closes, 2.5, 14)

    rsi_v = ind.rsi(closes, 9)
    _, _, macd_hist = ind.macd(closes, 6, 13, 4)
    stoch = ind.stoch_rsi(closes, 9, 9, 3)
    cci_v = ind.cci(highs, lows, closes, 14)
    roc_v = np.full(n, 0.0)
    for i in range(6, n):
        roc_v[i] = (closes[i] / closes[i - 6] - 1.0) * 100.0 if closes[i - 6] > 0 else 0.0

    rel_vol = volumes / np.where(ind.sma(volumes, 12) < ind.EPS, ind.EPS, ind.sma(volumes, 12))
    vol_fast = ind.ema(volumes, 8)
    vol_slow = ind.ema(volumes, 16)
    vol_osc = (vol_fast - vol_slow) / np.where(vol_slow < ind.EPS, ind.EPS, vol_slow)

    vwap_all = ind.vwap(highs, lows, closes, volumes)
    session = np.zeros(n, dtype=int)
    prev_day = None
    for i in range(n):
        day = candles[i].open_time // 86400000
        if day != prev_day:
            session[i] = 1
            prev_day = day
    anchors = np.cumsum(session) - 1
    avwap_all = ind.anchored_vwap(highs, lows, closes, volumes, anchors)

    reg_slope = ind.wma(closes, 25) - ind.ema(closes, 25)

    atr_low = np.min(atr_v[atr_v == atr_v]) if np.any(atr_v == atr_v) else 0.0
    atr_high = np.max(atr_v[atr_v == atr_v]) if np.any(atr_v == atr_v) else 1.0

    def f(idx: int) -> float:
        def g(v, scale):
            if v != v:
                return 0.0
            return ind.norm_signed(float(v), scale)
        features = {
            1: g(ema_fast[-1] - ema_slow[-1], atr_last * 1.5 or 1.0),
            2: g(rsi_v[-1] - 50.0, 20.0),
            3: g(macd_hist[-1], atr_last * 1.2 or 1.0),
            4: g((rel_vol[-1] - 1.0) * 1.2 + vol_osc[-1] * 1.2, 0.8),
            5: g(avwap_all[-1] and (closes[-1] - avwap_all[-1]) or 0.0, atr_last * 2.0 or 1.0),
            6: 0.0,  # structure feature filled in by the caller (needs structure_fn)
            7: 0.0,
            8: 0.0,
        }
        return features.get(idx, 0.0)

    features = {
        "ema_spread": f(1),
        "rsi": f(2),
        "macd": f(3),
        "volume": f(4),
        "vwap": f(5),
        "atr": atr_last,
        "adx": float(adx_v[-1]) if not np.isnan(adx_v[-1]) else 0.0,
        "stoch_rsi": float(stoch[-1]) if not np.isnan(stoch[-1]) else 50.0,
        "cci": float(cci_v[-1]) if not np.isnan(cci_v[-1]) else 0.0,
        "roc": float(roc_v[-1]),
        "rel_vol": float(rel_vol[-1]),
        "kama": float(kama_v[-1]) if not np.isnan(kama_v[-1]) else closes[-1],
        "hma": float(hma_v[-1]) if not np.isnan(hma_v[-1]) else closes[-1],
        "supertrend_dir": int(supertrend_dir[-1]),
        "ema_fast": float(ema_fast[-1]),
        "ema_slow": float(ema_slow[-1]),
        "vswap": float(vwap_all[-1]),
        "avwap": float(avwap_all[-1]),
        "reg_slope": float(reg_slope[-1]) if not np.isnan(reg_slope[-1]) else 0.0,
    }
    return features


def build_snapshot(candles: list[Candle]) -> IndicatorSnapshot | None:
    """Compute the full indicator snapshot for the last closed candle."""
    n = len(candles)
    if n < 30:
        return None
    _, highs, lows, closes, volumes = _arrays(candles)

    ema_fast = ind.ema(closes, 7)
    ema_slow = ind.ema(closes, 25)
    hma_v = ind.hma(closes, 21)
    rsi_v = ind.rsi(closes, 9)
    macd_line, macd_sig, macd_hist = ind.macd(closes, 6, 13, 4)
    stoch = ind.stoch_rsi(closes, 9, 9, 3)
    cci_v = ind.cci(highs, lows, closes, 14)
    mfi_v = ind.mfi(highs, lows, closes, volumes, 9)
    atr_v = ind.atr(highs, lows, closes, 14)
    plus_di, minus_di, adx_v = ind.adx(highs, lows, closes, 9)
    st_v, st_dir = ind.supertrend(highs, lows, closes, 2.5, 14)
    bb_u, bb_b, bb_l = ind.bollinger(closes, 12, 2.0)
    kc_u, kc_b, kc_l = ind.keltner(highs, lows, closes, 12, 1.5)
    chop = ind.choppiness(highs, lows, closes, 10)
    ent = ind.entropy(closes, 10)
    obv_v = ind.obv(closes, volumes)
    cmf_v = ind.cmf(highs, lows, closes, volumes, 14)
    vwap_all = ind.vwap(highs, lows, closes, volumes)

    atr_vals = atr_v[~np.isnan(atr_v)]
    atr_low = float(np.min(atr_vals)) if len(atr_vals) else 0.0
    atr_high = float(np.max(atr_vals)) if len(atr_vals) else atr_low + 1.0
    atr_pct = ind.norm_range(float(atr_v[-1]), atr_low, atr_high)

    rel_vol = float(volumes[-1] / (ind.sma(volumes, 12)[-1] or 1.0))

    return IndicatorSnapshot(
        ts=candles[-1].close_time,
        ema_fast=float(ema_fast[-1]),
        ema_slow=float(ema_slow[-1]),
        vwap=float(vwap_all[-1]),
        rsi=float(rsi_v[-1]),
        macd=float(macd_line[-1]),
        macd_signal=float(macd_sig[-1]),
        macd_hist=float(macd_hist[-1]),
        stoch_rsi=float(stoch[-1]),
        cci=float(cci_v[-1]),
        mfi=float(mfi_v[-1]),
        atr=float(atr_v[-1]),
        adx=float(adx_v[-1]),
        supertrend=float(st_v[-1]),
        supertrend_dir=int(st_dir[-1]),
        bb_upper=float(bb_u[-1]),
        bb_lower=float(bb_l[-1]),
        kc_upper=float(kc_u[-1]),
        kc_lower=float(kc_l[-1]),
        hma=float(hma_v[-1]),
        chop=float(chop[-1]),
        entropy=float(ent[-1]),
        atr_percentile=atr_pct,
        rel_vol=rel_vol,
        obv=float(obv_v[-1]),
        cmf=float(cmf_v[-1]),
    )
