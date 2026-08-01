"""Lorentzian classification — "when has BTC looked like this before?"

Compares the current market state to thousands of historical states using
Lorentzian distance (log(1 + |Δx|)), weighted-kNN voting, and an optional
chronological uniformity filter that spaces accepted neighbors >= `stride`
bars apart (the same idea as jdehorty's LDC ANN search).

Only confirmed historical bars are used. No future data ever touches the
cohort — labels are realized closes strictly after each cohort bar.
"""
from __future__ import annotations

import numpy as np

from app.core import config
from app.ml import features as feats


def lorentzian_distances(query: np.ndarray, cohort: np.ndarray) -> np.ndarray:
    """Vectorized Lorentzian distance row-wise: sum log(1 + |q - c|)."""
    diff = np.abs(cohort - query)
    return np.sum(np.log1p(diff), axis=1)


class LorentzianClassifier:
    """Weighted-kNN with Lorentzian distance.

    Attributes:
        cohort: (m, d) feature rows for historical bars
        labels: (m,) int labels in {-1, 1}
        bar_indices: (m,) bar index of each cohort row (for uniformity filter)
        k: number of neighbors to consider
        stride: minimum bar spacing between accepted neighbors (0 = off)
    """

    def __init__(self, k: int | None = None, stride: int = 0) -> None:
        self.k = k or config.LORENTZ_NEIGHBORS
        self.stride = stride
        self.cohort: np.ndarray = np.zeros((0, len(feats.FEATURE_NAMES)))
        self.labels: np.ndarray = np.zeros(0, dtype=int)
        self.bar_indices: np.ndarray = np.zeros(0, dtype=int)

    def predict_proba(self, query: np.ndarray):
        """Returns (p_up, confidence, stats) where p_up = P(bullish next close).

        confidence = 1 - dispersion of neighbor weights (0..1).
        stats = dict(similarity, bull_share, bear_share, neighbors, top_labels).
        """
        m = self.cohort.shape[0]
        if m < max(5, self.k):
            return 0.5, 0.0, {"similarity": 0.0, "bull_share": 0.0,
                              "bear_share": 0.0, "neighbors": 0, "top_labels": []}

        dist = lorentzian_distances(query, self.cohort)

        if self.stride > 0:
            order = np.argsort(dist)
            chosen: list[int] = []
            chosen_bars: list[int] = []
            for idx in order:
                bar = int(self.bar_indices[idx])
                if all(abs(bar - b) >= self.stride for b in chosen_bars):
                    chosen.append(int(idx))
                    chosen_bars.append(bar)
                    if len(chosen) >= self.k:
                        break
            chosen = np.asarray(chosen, dtype=int)
        else:
            chosen = np.argsort(dist)[: self.k]

        if len(chosen) == 0:
            return 0.5, 0.0, {"similarity": 0.0, "bull_share": 0.0,
                              "bear_share": 0.0, "neighbors": 0, "top_labels": []}

        d = dist[chosen]
        w = 1.0 / (1.0 + d)
        w = w / w.sum()
        lbl = self.labels[chosen]

        bull_w = float(w[lbl > 0].sum())
        bear_w = float(w[lbl < 0].sum())
        p_up = bull_w / (bull_w + bear_w) if (bull_w + bear_w) > 1e-12 else 0.5

        dispersion = float(np.std(w))
        confidence = float(np.clip(1.0 - dispersion * 2.0, 0.0, 1.0))

        stats = {
            "similarity": float(np.mean(1.0 / (1.0 + d))),
            "bull_share": bull_w,
            "bear_share": bear_w,
            "neighbors": int(len(chosen)),
            "top_labels": [int(x) for x in lbl],
        }
        return p_up, confidence, stats


def build_classifier(candles: list, k: int | None = None, stride: int = 4,
                     horizon: int = 1) -> LorentzianClassifier:
    """Build a classifier from historical candles.

    Labels are realized forward returns: label[i] = sign(close[i+h] - close[i])
    using only bars that have a completed future (no leakage).
    """
    n = len(candles)
    rows = feats.extract_rows(candles)
    if n < 30:
        return LorentzianClassifier(k=k, stride=stride)

    labels: list[int] = []
    used_rows: list[np.ndarray] = []
    for i in range(n - horizon):
        lbl = feats.label_for(candles, i, horizon)
        if lbl == 0:
            continue
        used_rows.append(rows[i])
        labels.append(lbl)

    if not used_rows:
        return LorentzianClassifier(k=k, stride=stride)

    cohort = np.vstack(used_rows)
    clf = LorentzianClassifier(k=k, stride=stride)
    # bar index base = number of rows dropped from the front of `rows`
    base = n - len(labels)
    clf.cohort = cohort
    clf.labels = np.asarray(labels, dtype=int)
    clf.bar_indices = np.arange(base, base + len(labels), dtype=int)
    return clf
