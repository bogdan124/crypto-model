from __future__ import annotations

import math
from typing import Any


def _feature(features: dict[str, Any], *names: str, default: float = 0.0) -> float:
    for name in names:
        value = features.get(name)
        if value is not None:
            return float(value)
    return default


def momentum(signal: dict[str, Any]) -> dict[str, Any]:
    regime = str(signal.get("signal", signal.get("regime", "unknown")))
    features = signal.get("features_snapshot", {})
    confidence = float(signal.get("confidence", 0.0))

    ret_1 = _feature(features, "kf_ret_1", "ret_1")
    ret_5 = _feature(features, "kf_ret_5", "ret_5")
    ret_20 = _feature(features, "kf_ret_20", "ret_20")
    dist_ema_50 = _feature(features, "dist_ema_50")
    bb_bias = _feature(features, "bb_percent_b", default=0.5) - 0.5
    adx_norm = max(0.0, _feature(features, "adx_14")) / 100.0
    atr_penalty = abs(_feature(features, "atr_norm_14"))

    raw_score = (
        0.35 * ret_1
        + 0.30 * ret_5
        + 0.20 * ret_20
        + 0.10 * dist_ema_50
        + 0.05 * bb_bias
        + 0.10 * adx_norm
        - 0.10 * atr_penalty
    )
    regime_multiplier = 1.15 if regime == "strong_bull" else 0.85
    alpha_signal = max(0.0, min(1.0, math.tanh(6.0 * raw_score) * confidence * regime_multiplier))

    return {
        **signal,
        "strategy": "momentum",
        "strategy_action": "enter_long" if regime == "strong_bull" else "hold_long",
        "position_bias": "long",
        "risk_profile": "aggressive" if regime == "strong_bull" else "standard",
        "alpha_signal": float(alpha_signal),
        "strategy_components": {
            "ret_1": ret_1,
            "ret_5": ret_5,
            "ret_20": ret_20,
            "dist_ema_50": dist_ema_50,
            "bb_bias": bb_bias,
            "adx_norm": adx_norm,
            "atr_penalty": atr_penalty,
            "raw_score": raw_score,
            "regime_multiplier": regime_multiplier,
        },
    }
