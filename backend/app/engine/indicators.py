"""Indicator engine — pure NumPy, Pine-parity implementations.

All functions are causal (no future leakage). Each takes numpy arrays and
returns arrays aligned with the inputs. NaN guards mirror Pine's behaviour
(leading NaN while the window warms up).
"""
from __future__ import annotations

import numpy as np

EPS = 1e-10


def ema(values: np.ndarray, length: int) -> np.ndarray:
    if length <= 0:
        return values.copy()
    alpha = 2.0 / (length + 1.0)
    out = np.empty_like(values, dtype=float)
    out[:] = np.nan
    if len(values) == 0:
        return out
    seed = values[0]
    prev = seed
    out[0] = seed
    for i in range(1, len(values)):
        v = values[i]
        if np.isnan(v):
            prev = prev
        else:
            prev = alpha * v + (1.0 - alpha) * prev
        out[i] = prev
    return out


def sma(values: np.ndarray, length: int) -> np.ndarray:
    if length <= 0:
        return values.copy()
    out = np.full_like(values, np.nan, dtype=float)
    if len(values) < length:
        return out
    cum = np.cumsum(np.nan_to_num(values))
    out[length - 1:] = (cum[length - 1:] - np.concatenate(([0.0], cum[:-length]))) / length
    return out


def rma(values: np.ndarray, length: int) -> np.ndarray:
    """Pine's rma: Wilder smoothing seeded with SMA of the first `length` values."""
    if length <= 0:
        return values.copy()
    out = np.full_like(values, np.nan, dtype=float)
    n = len(values)
    if n < length:
        return out
    seed = float(np.nanmean(values[:length]))
    out[length - 1] = seed
    alpha = 1.0 / length
    for i in range(length, n):
        v = values[i]
        out[i] = alpha * v + (1.0 - alpha) * out[i - 1]
    return out


def wma(values: np.ndarray, length: int) -> np.ndarray:
    out = np.full_like(values, np.nan, dtype=float)
    n = len(values)
    if n < length:
        return out
    weights = np.arange(1, length + 1, dtype=float)
    denom = weights.sum()
    for i in range(length - 1, n):
        out[i] = np.dot(values[i - length + 1:i + 1], weights) / denom
    return out


def hma(values: np.ndarray, length: int) -> np.ndarray:
    half = max(2, length // 2)
    sqrt_len = max(2, int(np.sqrt(length)))
    first = 2.0 * wma(values, half) - wma(values, length)
    return wma(first, sqrt_len)


def kama(values: np.ndarray, length: int, fast: int = 2, slow: int = 30) -> np.ndarray:
    n = len(values)
    out = np.full(n, np.nan, dtype=float)
    if n <= length:
        return out
    alpha_fast = 2.0 / (fast + 1.0)
    alpha_slow = 2.0 / (slow + 1.0)
    out[length - 1] = float(values[length - 1])
    for i in range(length, n):
        change = abs(float(values[i]) - float(values[i - length]))
        volatility = float(np.sum(np.abs(np.diff(values[i - length:i + 1]))))
        er = change / volatility if volatility > EPS else 0.0
        sc = (er * (alpha_fast - alpha_slow) + alpha_slow) ** 2
        out[i] = out[i - 1] + sc * (float(values[i]) - out[i - 1])
    return out


def true_range(high: np.ndarray, low: np.ndarray, close: np.ndarray) -> np.ndarray:
    prev_close = np.roll(close, 1)
    prev_close[0] = close[0]
    return np.maximum(high - low, np.maximum(np.abs(high - prev_close), np.abs(low - prev_close)))


def atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, length: int) -> np.ndarray:
    return rma(true_range(high, low, close), length)


def rsi(values: np.ndarray, length: int) -> np.ndarray:
    n = len(values)
    out = np.full(n, np.nan, dtype=float)
    if n < length + 1:
        return out
    delta = np.diff(values)
    gain = np.where(delta > 0, delta, 0.0).astype(float)
    loss = np.where(delta < 0, -delta, 0.0).astype(float)
    avg_gain = rma(gain, length)
    avg_loss = rma(loss, length)
    for i in range(length, n):
        g = avg_gain[i - 1]
        l = avg_loss[i - 1]
        out[i] = 100.0 if l < EPS else 100.0 - 100.0 / (1.0 + g / l)
    return out


def macd(values: np.ndarray, fast: int, slow: int, signal: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    line = ema(values, fast) - ema(values, slow)
    sig = ema(line, signal)
    hist = line - sig
    return line, sig, hist


def stoch_rsi(values: np.ndarray, rsi_length: int, stoch_length: int, smooth: int = 3) -> np.ndarray:
    r = rsi(values, rsi_length)
    out = np.full(len(values), np.nan, dtype=float)
    for i in range(rsi_length + stoch_length - 1, len(values)):
        window = r[i - stoch_length + 1:i + 1]
        lo, hi = np.nanmin(window), np.nanmax(window)
        raw = 0.5 if hi - lo < EPS else (r[i] - lo) / (hi - lo)
        out[i] = raw
    return sma(out * 100.0, smooth)


def cci(high: np.ndarray, low: np.ndarray, close: np.ndarray, length: int) -> np.ndarray:
    tp = (high + low + close) / 3.0
    ma = sma(tp, length)
    out = np.full(len(tp), np.nan, dtype=float)
    for i in range(length - 1, len(tp)):
        window = tp[i - length + 1:i + 1]
        md = float(np.mean(np.abs(window - np.mean(window))))
        out[i] = (tp[i] - ma[i]) / (0.015 * md) if md > EPS else 0.0
    return out


def mfi(high: np.ndarray, low: np.ndarray, close: np.ndarray, volume: np.ndarray, length: int) -> np.ndarray:
    tp = (high + low + close) / 3.0
    raw = tp * volume
    pos = np.where(tp > np.roll(tp, 1), raw, 0.0)
    neg = np.where(tp < np.roll(tp, 1), raw, 0.0)
    pos[0] = neg[0] = 0.0
    return _ratio_flow(pos, neg, length)


def _ratio_flow(pos: np.ndarray, neg: np.ndarray, length: int) -> np.ndarray:
    n = len(pos)
    out = np.full(n, np.nan, dtype=float)
    for i in range(length, n):
        ps = float(np.sum(pos[i - length + 1:i + 1]))
        ns = float(np.sum(neg[i - length + 1:i + 1]))
        mr = ps / ns if ns > EPS else 1.0
        out[i] = 100.0 - 100.0 / (1.0 + mr)
    return out


def obv(close: np.ndarray, volume: np.ndarray) -> np.ndarray:
    out = np.zeros(len(close), dtype=float)
    for i in range(1, len(close)):
        if close[i] > close[i - 1]:
            out[i] = out[i - 1] + volume[i]
        elif close[i] < close[i - 1]:
            out[i] = out[i - 1] - volume[i]
        else:
            out[i] = out[i - 1]
    return out


def cmf(high: np.ndarray, low: np.ndarray, close: np.ndarray, volume: np.ndarray, length: int) -> np.ndarray:
    n = len(close)
    out = np.full(n, np.nan, dtype=float)
    for i in range(length - 1, n):
        rng = high[i] - low[i]
        mfm = ((close[i] - low[i]) - (high[i] - close[i])) / rng if rng > EPS else 0.0
        mfv = mfm * volume[i]
        vol_sum = float(np.sum(volume[i - length + 1:i + 1]))
        mfv_sum = float(np.sum(mfv))
        out[i] = mfv_sum / vol_sum if vol_sum > EPS else 0.0
    return out


def adx(high: np.ndarray, low: np.ndarray, close: np.ndarray, length: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(close)
    plus_dm = np.zeros(n)
    minus_dm = np.zeros(n)
    up = high[1:] - high[:-1]
    dn = low[:-1] - low[1:]
    plus_dm[1:] = np.where((up > dn) & (up > 0), up, 0.0)
    minus_dm[1:] = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr = true_range(high, low, close)
    atr_r = rma(tr, length)
    plus_di = 100.0 * rma(plus_dm, length) / np.where(atr_r < EPS, EPS, atr_r)
    minus_di = 100.0 * rma(minus_dm, length) / np.where(atr_r < EPS, EPS, atr_r)
    dx = 100.0 * np.abs(plus_di - minus_di) / np.where(plus_di + minus_di < EPS, EPS, plus_di + minus_di)
    adx_v = rma(dx, length)
    return plus_di, minus_di, adx_v


def bollinger(values: np.ndarray, length: int, mult: float = 2.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    basis = sma(values, length)
    std = np.full(len(values), np.nan, dtype=float)
    for i in range(length - 1, len(values)):
        std[i] = float(np.std(values[i - length + 1:i + 1]))
    return basis + mult * std, basis, basis - mult * std


def keltner(high: np.ndarray, low: np.ndarray, close: np.ndarray, length: int, mult: float = 1.5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    basis = ema(close, length)
    tr = rma(true_range(high, low, close), length)
    return basis + mult * tr, basis, basis - mult * tr


def supertrend(high: np.ndarray, low: np.ndarray, close: np.ndarray, factor: float, length: int) -> tuple[np.ndarray, np.ndarray]:
    """Returns (supertrend value, direction +/-1). Direction is re-evaluated on the close."""
    n = len(close)
    atr_v = atr(high, low, close, length)
    up = np.full(n, np.nan, dtype=float)
    dn = np.full(n, np.nan, dtype=float)
    direction = np.ones(n, dtype=int)
    st = np.full(n, np.nan, dtype=float)
    prev_close = np.roll(close, 1)
    prev_close[0] = close[0]

    for i in range(1, n):
        if np.isnan(atr_v[i]):
            continue
        basic_up = (high[i] + low[i]) / 2.0 + factor * atr_v[i]
        basic_dn = (high[i] + low[i]) / 2.0 - factor * atr_v[i]
        if prev_close[i] < up[i - 1] or i == 1:
            up[i] = basic_up
        else:
            up[i] = max(basic_up, up[i - 1])
        if prev_close[i] > dn[i - 1] or i == 1:
            dn[i] = basic_dn
        else:
            dn[i] = min(basic_dn, dn[i - 1])
        if close[i] > up[i - 1]:
            direction[i] = 1
        elif close[i] < dn[i - 1]:
            direction[i] = -1
        else:
            direction[i] = direction[i - 1]
        st[i] = dn[i] if direction[i] == 1 else up[i]
    return st, direction


def vwap(high: np.ndarray, low: np.ndarray, close: np.ndarray, volume: np.ndarray) -> np.ndarray:
    tp = (high + low + close) / 3.0
    pv = np.cumsum(tp * volume)
    v = np.cumsum(volume)
    return pv / np.where(v < EPS, EPS, v)


def anchored_vwap(high, low, close, volume, anchors: np.ndarray) -> np.ndarray:
    """VWAP recomputed from the most recent anchor index at each bar."""
    tp = (high + low + close) / 3.0
    n = len(close)
    out = np.full(n, np.nan, dtype=float)
    pv = np.cumsum(tp * volume)
    v = np.cumsum(volume)
    for i in range(n):
        a = int(anchors[i])
        pv_anchor = pv[i] - (pv[a - 1] if a > 0 else 0.0)
        v_anchor = v[i] - (v[a - 1] if a > 0 else 0.0)
        out[i] = pv_anchor / v_anchor if v_anchor > EPS else tp[i]
    return out


def choppiness(high: np.ndarray, low: np.ndarray, close: np.ndarray, length: int) -> np.ndarray:
    tr = true_range(high, low, close)
    n = len(close)
    out = np.full(n, np.nan, dtype=float)
    for i in range(length - 1, n):
        tr_sum = float(np.sum(tr[i - length + 1:i + 1]))
        hh = float(np.max(high[i - length + 1:i + 1]))
        ll = float(np.min(low[i - length + 1:i + 1]))
        rng = max(hh - ll, EPS)
        out[i] = 100.0 * np.log(tr_sum / rng) / np.log(length)
    return np.clip(out, 0.0, 100.0)


def entropy(close: np.ndarray, length: int) -> np.ndarray:
    n = len(close)
    out = np.full(n, np.nan, dtype=float)
    for i in range(length - 1, n):
        up = 0
        for j in range(i - length + 1, i + 1):
            if close[j] > close[j - 1]:
                up += 1
        p = max(min(up / length, 1.0 - 1e-6), 1e-6)
        h = -(p * np.log(p) + (1 - p) * np.log(1 - p)) / np.log(2.0)
        out[i] = float(np.clip(h, 0.0, 1.0))
    return out


def volume_profile(close: np.ndarray, volume: np.ndarray, bins: int = 24) -> tuple[np.ndarray, np.ndarray]:
    """Returns (price levels, volume per level). Used for S/R via POC/HVL/LVL."""
    lo, hi = float(np.min(close)), float(np.max(close))
    if hi - lo < EPS:
        return np.array([lo]), np.array([float(np.sum(volume))])
    edges = np.linspace(lo, hi, bins + 1)
    idx = np.clip(np.digitize(close, edges) - 1, 0, bins - 1)
    prof = np.zeros(bins)
    for i in range(len(close)):
        prof[idx[i]] += volume[i]
    levels = (edges[:-1] + edges[1:]) / 2.0
    return levels, prof


# ---------------- Market structure helpers ----------------

def pivots(high: np.ndarray, low: np.ndarray, left: int, right: int) -> tuple[list[int], list[int]]:
    """Returns indices of confirmed swing highs/lows (Pine pivothigh/pivotlow semantics)."""
    ph: list[int] = []
    pl: list[int] = []
    n = len(high)
    for i in range(left, n - right):
        window_h = high[i - left:i + right + 1]
        if high[i] == np.max(window_h):
            ph.append(i)
        window_l = low[i - left:i + right + 1]
        if low[i] == np.min(window_l):
            pl.append(i)
    return ph, pl


def structure_features(high, low, close, atr_v, swing_len: int = 3):
    """Detects BOS / CHoCH, sweeps and FVGs on the last bar.

    Returns a dict with the latest structure state. Mirrors the Pine system's
    structure engine (BOS/CHoCH/sweep/FVG/equal highs & lows).
    """
    n = len(close)
    ph, pl = pivots(high, low, swing_len, swing_len)
    last_ph = ph[-1] if ph else None
    prev_ph = ph[-2] if len(ph) > 1 else None
    last_pl = pl[-1] if pl else None
    prev_pl = pl[-2] if len(pl) > 1 else None
    atr_last = float(atr_v[-1]) if not np.isnan(atr_v[-1]) else 0.0

    bull_bos = False
    bear_bos = False
    bull_sweep = False
    bear_sweep = False
    bull_fvg = n > 2 and low[-1] > high[-3]
    bear_fvg = n > 2 and high[-1] < low[-3]

    if last_ph is not None:
        level = float(high[last_ph])
        bear_sweep = high[-1] > level + atr_last * 0.10 and close[-1] < level
        if prev_ph is not None and abs(level - float(high[prev_ph])) <= atr_last * 0.15:
            bear_bos = close[-1] < level and close[-2] >= level and abs(level - float(high[prev_ph])) > EPS
    if last_pl is not None:
        level = float(low[last_pl])
        bull_sweep = low[-1] < level - atr_last * 0.10 and close[-1] > level
        if prev_pl is not None and abs(level - float(low[prev_pl])) <= atr_last * 0.15:
            bull_bos = close[-1] > level and close[-2] <= level and abs(level - float(low[prev_pl])) > EPS

    return {
        "bull_bos": bool(bull_bos),
        "bear_bos": bool(bear_bos),
        "bull_sweep": bool(bull_sweep),
        "bear_sweep": bool(bear_sweep),
        "bull_fvg": bool(bull_fvg),
        "bear_fvg": bool(bear_fvg),
        "last_swing_high": float(high[last_ph]) if last_ph is not None else None,
        "last_swing_low": float(low[last_pl]) if last_pl is not None else None,
        "prev_swing_high": float(high[prev_ph]) if prev_ph is not None else None,
        "prev_swing_low": float(low[prev_pl]) if prev_pl is not None else None,
    }


def candle_score(open_, high, low, close) -> float:
    """Engulfing / pin bar / marubozu / doji score for the last bar in {-1, 0, 1}."""
    body = abs(close - open_)
    rng = max(high - low, EPS)
    upper_wick = high - max(open_, close)
    lower_wick = min(open_, close) - low
    bull_engulf = close > open_ and body / rng > 0.5 and lower_wick < body * 0.3
    bear_engulf = close < open_ and body / rng > 0.5 and upper_wick < body * 0.3
    bull_pin = close > open_ and lower_wick > body * 2.0 and upper_wick <= body
    bear_pin = close < open_ and upper_wick > body * 2.0 and lower_wick <= body
    bull_maru = close > open_ and body / rng > 0.75
    bear_maru = close < open_ and body / rng > 0.75
    doji = body / rng < 0.12
    if bull_engulf or bull_pin or bull_maru:
        return 1.0
    if bear_engulf or bear_pin or bear_maru:
        return -1.0
    if doji:
        return 0.0
    return 0.0


def norm_signed(x: float, scale: float) -> float:
    """Pine f_saturate: compress into [-1, 1]."""
    if scale <= EPS:
        return 0.0
    t = x / scale
    return float(np.clip(t / (1.0 + abs(t)), -1.0, 1.0))


def norm_range(x: float, lo: float, hi: float) -> float:
    if hi <= lo:
        return 0.5
    return float(np.clip((x - lo) / (hi - lo), 0.0, 1.0))
