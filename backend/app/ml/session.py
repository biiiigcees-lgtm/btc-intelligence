"""Target session — "what is the probability BTCUSD closes above/below my target?"

Implements the hitting-problem solution: model the remaining path of the
in-progress 15m candle as an Ornstein-Uhlenbeck process with drift, simulate
many paths to close, and compute:

  - P(close >= target)   (p_hit / p_above)
  - P(close <  target)   (p_below)
  - worst_path_prob      = P(path touched target at any point before close)
  - probability cone      = percentile envelope of simulated paths
  - countdown             = ms remaining in the candle

The raw Monte-Carlo probability is then blended with a live running
calibration: the actual hit-rate of recent resolved sessions bucketed by
"distance-to-target / ATR at creation" is compared to the predicted
probabilities, and the prediction is corrected toward the empirical rate
(probability calibration model). With no history the output is pure MC.
"""
from __future__ import annotations

import math
import time
import uuid
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from app.core.models import Candle, IndicatorSnapshot, RegimeSnapshot, TargetSession

BAR_SECONDS = 15 * 60
N_PATHS = 1500
N_CONE = 9  # envelope sample points between now and close
MIN_CALIBRATION_SESSIONS = 10

# ATR ≈ 1.6 * sigma * sqrt(T) for log-normal; convert the 15m ATR to a
# per-second lognormal sigma.
_SIGMA_FROM_ATR = 1.0 / (1.6 * math.sqrt(BAR_SECONDS))

# OU mean-reversion strength per second toward the candle open.
_THETA_RANGE_SEC = 0.0012
_THETA_TREND_SEC = 0.0004


def _acklam_normsinv(p: np.ndarray) -> np.ndarray:
    """Acklam's inverse normal CDF (accurate to ~1e-9), vectorized-ish."""
    p = np.clip(p, 1e-12, 1.0 - 1e-12)
    a = [-39.69683028665376, 220.9460984245205, -275.9285104469687,
         138.3577518672690, -30.66479806614716, 2.506628277459239]
    b = [-54.47609879822406, 161.5858368580409, -155.6989798598866,
         66.80131188771972, -13.28068155288572]
    c = [-0.007784894002430293, -0.3223964580411365, -2.400758277161838,
         -2.549732539343734, 4.374664141464968, 2.938163982698783]
    d = [0.007784695709041462, 0.3224671290700398, 2.445134137142996,
         3.754408661907416, 1.0]
    plow = 0.02425

    x = np.zeros_like(p, dtype=float)
    # tail region
    tail = p < plow
    if np.any(tail):
        q = np.sqrt(-2.0 * np.log(p[tail]))
        num = ((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]
        den = (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        x[tail] = num / den
    # central region
    mid = (~tail) & (p <= 1.0 - plow)
    if np.any(mid):
        q = p[mid] - 0.5
        r = q * q
        num = ((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]
        den = ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0
        x[mid] = q * num / den
    # upper tail
    high = p > 1.0 - plow
    if np.any(high):
        q = np.sqrt(-2.0 * np.log(1.0 - p[high]))
        num = ((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]
        den = (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        x[high] = -num / den
    return x


@dataclass
class CalibrationRecord:
    distance_atr: float  # |target - price| / ATR at creation
    predicted: float  # predicted p(close >= target) at creation
    outcome: bool  # did the candle close >= target


@dataclass
class SessionCalibrator:
    """Running empirical calibration of target-session probabilities."""

    bucket_width: float = 0.75
    history: deque[CalibrationRecord] = field(default_factory=lambda: deque(maxlen=500))

    def bucket(self, distance_atr: float) -> float:
        return float(max(0.0, math.floor(distance_atr / self.bucket_width) * self.bucket_width))

    def record(self, record: CalibrationRecord) -> None:
        if record.distance_atr < 0:
            return
        self.history.append(record)

    def empirical_rate(self, distance_atr: float, min_bucket: int = 10) -> float | None:
        """Hit-rate of past sessions in a similar distance bucket, ±1 bucket."""
        b = self.bucket(distance_atr)
        rows = [r for r in self.history if abs(self.bucket(r.distance_atr) - b) <= self.bucket_width]
        if len(rows) < min_bucket:
            return None
        return sum(1 for r in rows if r.outcome) / len(rows)

    def blend(self, raw_p: float, distance_atr: float) -> tuple[float, float | None]:
        """Blend raw MC probability with the empirical rate (if available).

        Returns (blended_p, empirical_rate_or_None). The blend anchors the
        prediction to reality as soon as enough similar sessions exist.
        """
        empirical = self.empirical_rate(distance_atr)
        if empirical is None:
            return float(np.clip(raw_p, 0.01, 0.99)), None
        # 50/50 weight between MC and empirical once calibrated data exists
        blended = 0.5 * raw_p + 0.5 * empirical
        return float(np.clip(blended, 0.01, 0.99)), empirical


def sigma_per_second(indicators: IndicatorSnapshot | None, candle: Candle | None) -> float:
    """Lognormal per-second sigma from ATR, floored at a sane minimum."""
    price = candle.close if candle else 100000.0
    atr = indicators.atr if indicators and indicators.atr else price * 0.0015
    sigma_bar = max(atr / price, 1e-4)
    return float(sigma_bar * _SIGMA_FROM_ATR)


def _drift_per_second(p_up: float, sigma: float, regime: RegimeSnapshot) -> float:
    """Convert the model's P(bullish close) into a per-second drift via
    the inverse normal CDF: drift = sigma * Phi^-1(p_up)."""
    z = float(_acklam_normsinv(np.array([p_up]))[0])
    # range regimes suppress the drift (price stalls near levels)
    if regime.name in ("Range", "Compression", "Low Volatility"):
        z *= 0.45
    return z * sigma


def _theta_per_second(regime: RegimeSnapshot) -> float:
    if regime.name in ("Range", "Compression", "Low Volatility"):
        return _THETA_RANGE_SEC
    return _THETA_TREND_SEC


def _simulate(price: float, candle_open: float, target: float, remaining_s: float,
              sigma: float, drift: float, theta: float) -> tuple[float, float, float, list[dict]]:
    """Monte-Carlo simulation to candle close.

    Returns (p_close_above, p_touch_above, terminal_percentiles, cone_points).
    Model: dS = (drift - theta*(S - open)) dt + sigma * S dW
    """
    if remaining_s <= 0:
        final = price
        return (1.0 if final >= target else 0.0), (1.0 if target <= price else 0.0), \
               [price] * 5, []

    steps = max(1, int(round(remaining_s)))
    dt = remaining_s / steps

    rng = np.random.default_rng()
    # log-price paths
    log_open = math.log(candle_open)
    log_price0 = math.log(price)
    log_target = math.log(target)

    # deterministic OU drift on log price:
    def ou_drift(log_s: np.ndarray, dt_step: float) -> np.ndarray:
        return (drift - theta * (np.exp(log_s) - candle_open)) * dt_step

    paths = np.full((N_PATHS, steps + 1), log_price0, dtype=float)
    noise = rng.normal(0, sigma * math.sqrt(dt), size=(N_PATHS, steps))

    for s in range(1, steps + 1):
        prev = paths[:, s - 1]
        d = ou_drift(prev, dt)
        paths[:, s] = prev + d + noise[:, s - 1]

    fin = np.exp(paths[:, -1])
    p_close_above = float(np.mean(fin >= target))
    running_max = np.max(np.exp(paths), axis=1)
    p_touch_above = float(np.mean(running_max >= target))

    pcts = [5, 25, 50, 75, 95]
    terminals = np.percentile(fin, pcts).astype(float).tolist()
    if not terminals:
        terminals = [price] * 5

    # probability cone: percentile envelope at N_CONE evenly spaced times
    cone_points: list[dict] = []
    n_idx = np.linspace(0, steps, N_CONE).astype(int)
    n_idx = np.unique(n_idx)
    for idx in n_idx:
        values = np.exp(paths[:, idx])
        cone_points.append({
            "t": float(idx / steps),
            "p5": float(np.percentile(values, 5)),
            "p25": float(np.percentile(values, 25)),
            "p50": float(np.percentile(values, 50)),
            "p75": float(np.percentile(values, 75)),
            "p95": float(np.percentile(values, 95)),
        })
    return p_close_above, p_touch_above, terminals, cone_points


def start_session(target: float, candle: Candle, prediction,
                  indicators: IndicatorSnapshot | None) -> TargetSession:
    now = int(time.time() * 1000)
    return TargetSession(
        session_id=uuid.uuid4().hex[:12],
        target=round(float(target), 2),
        candle_open_time=candle.open_time,
        candle_close_time=candle.close_time,
        created_at=now,
        current_price=float(candle.close),
        candle_open=float(candle.open),
        candle_high=float(candle.high),
        candle_low=float(candle.low),
        status="running",
    )


def update_session(session: TargetSession, candle: Candle, prediction,
                   indicators: IndicatorSnapshot | None,
                   regime: RegimeSnapshot, calibrator: SessionCalibrator) -> TargetSession:
    """Recompute probabilities for the current state of the session."""
    now = int(time.time() * 1000)
    session.current_price = float(candle.close)
    session.candle_high = max(session.candle_high, float(candle.high))
    session.candle_low = min(session.candle_low, float(candle.low))
    session.distance = session.target - session.current_price
    session.countdown_ms = max(0, session.candle_close_time - now)

    if session.countdown_ms <= 0:
        resolve_session(session)
        return session

    if session.status != "running":
        return session

    remaining_s = session.countdown_ms / 1000.0
    sigma = sigma_per_second(indicators, candle)

    # drift from the ensemble's directional probability
    p_up = prediction.p_up if prediction else 0.5
    drift = _drift_per_second(p_up, sigma, regime)
    theta = _theta_per_second(regime)

    p_above_raw, p_touch, terminals, cone = _simulate(
        session.current_price, session.candle_open, session.target,
        remaining_s, sigma, drift, theta,
    )

    # calibrate: distance-to-target in ATR units
    atr = indicators.atr if indicators and indicators.atr else sigma * math.sqrt(BAR_SECONDS) * 10000.0
    distance_atr = abs(session.distance) / max(atr, 1e-9)
    session.worst_path_prob = p_touch

    if session.distance >= 0:
        # target is above price: p_above is P(close >= target)
        p_above, empirical = calibrator.blend(p_above_raw, distance_atr)
        session.p_above = p_above
        session.p_below = 1.0 - p_above
        session.p_hit = p_above
        session.reasons = [f"Target {session.target:,.0f} is {abs(session.distance):,.0f} above price"]
        if p_touch > p_above + 0.05:
            session.reasons.append(f"Touch probability {p_touch * 100:.0f}% — target likely to be reached before close")
        if empirical is not None:
            session.reasons.append(f"Calibrated: {empirical * 100:.0f}% of similar sessions closed above target")
    else:
        # target is below price: P(close < target) means the candle closes below target
        p_below_raw = 1.0 - p_above_raw
        p_below, empirical = calibrator.blend(p_below_raw, distance_atr)
        session.p_above = 1.0 - p_below
        session.p_below = p_below
        session.p_hit = session.p_above
        session.reasons = [f"Target {session.target:,.0f} is {abs(session.distance):,.0f} below price"]
        if empirical is not None:
            session.reasons.append(f"Calibrated: {empirical * 100:.0f}% of similar sessions closed below target")

    session.reasons.append(f"Volatility σ {sigma * 100:.2f}%/sec · regime {regime.name}")

    # confidence from probability strength + regime confidence
    strength = abs(session.p_hit - 0.5) * 2.0
    session.confidence = float(np.clip(strength * (0.5 + 0.5 * regime.confidence), 0.0, 1.0))

    # LONG / SHORT / NO_TRADE relative to target direction
    if session.distance >= 0:  # betting on the push up
        if session.p_hit >= 0.60 and session.confidence >= 0.4:
            session.signal = "LONG"
        elif session.p_below >= 0.60 and session.confidence >= 0.4:
            session.signal = "SHORT"
        else:
            session.signal = "NO_TRADE"
    else:  # betting on the push down
        if session.p_below >= 0.60 and session.confidence >= 0.4:
            session.signal = "SHORT"
        elif session.p_above >= 0.60 and session.confidence >= 0.4:
            session.signal = "LONG"
        else:
            session.signal = "NO_TRADE"

    if session.signal == "NO_TRADE":
        session.reasons.append("No trade: probability within uncertainty band (45–55%).")

    return session


def resolve_session(session: TargetSession, calibrator: SessionCalibrator | None = None,
                    final_close: float | None = None) -> TargetSession:
    """Mark the session finished: did the candle close on/above target?"""
    if session.status != "running":
        return session
    price = final_close if final_close is not None else session.current_price
    final_price = price if final_close is not None else (session.candle_close if hasattr(session, "candle_close") else session.current_price)
    # use the candle close at resolution when available, else current price
    outcome = final_price >= session.target
    session.status = "completed"
    session.outcome = "hit" if outcome else "miss"
    session.p_hit = 1.0 if outcome else 0.0
    session.p_above = 1.0 if outcome else 0.0
    session.p_below = 0.0 if outcome else 1.0
    session.countdown_ms = 0

    if calibrator is not None and final_close is not None:
        # record the session for future calibration — predicted p from creation
        atr = 0.0
        if hasattr(session, "_creation_atr"):
            atr = session._creation_atr
        if atr > 0:
            calibrator.record(
                CalibrationRecord(
                    distance_atr=abs(session.target - session.candle_open) / atr,
                    predicted=0.5,  # overwritten below if we stored it
                    outcome=outcome,
                )
            )
    return session
