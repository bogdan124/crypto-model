from __future__ import annotations

import math
from typing import Any


def _feature(features: dict[str, Any], *names: str, default: float = 0.0) -> float:
    for name in names:
        value = features.get(name)
        if value is not None:
            return float(value)
    return default


def mean_reversion(signal: dict[str, Any]) -> dict[str, Any]:
    features = signal.get("features_snapshot", {})
    confidence = float(signal.get("confidence", 0.0))

    ret_1 = _feature(features, "kf_ret_1", "ret_1")
    ret_5 = _feature(features, "kf_ret_5", "ret_5")
    dist_ema_50 = _feature(features, "dist_ema_50")
    bb_percent_b = _feature(features, "bb_percent_b", default=0.5)
    bb_centered = 0.5 - bb_percent_b

    raw_score = (
        -0.40 * ret_1
        - 0.25 * ret_5
        - 0.20 * dist_ema_50
        + 0.35 * bb_centered
    )
    confidence_dampener = max(0.25, 1.0 - confidence)
    alpha_signal = max(-1.0, min(1.0, math.tanh(5.0 * raw_score) * confidence_dampener))

    return {
        **signal,
        "strategy": "mean_reversion",
        "strategy_action": "wait_for_retest",
        "position_bias": "balanced",
        "risk_profile": "reduced",
        "alpha_signal": float(alpha_signal),
        "strategy_components": {
            "ret_1": ret_1,
            "ret_5": ret_5,
            "dist_ema_50": dist_ema_50,
            "bb_percent_b": bb_percent_b,
            "bb_centered": bb_centered,
            "raw_score": raw_score,
            "confidence_dampener": confidence_dampener,
        },
    }
