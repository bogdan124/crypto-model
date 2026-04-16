from __future__ import annotations

import math
from typing import Any


def _feature(features: dict[str, Any], *names: str, default: float = 0.0) -> float:
    for name in names:
        value = features.get(name)
        if value is not None:
            return float(value)
    return default


def defensive(signal: dict[str, Any]) -> dict[str, Any]:
    regime = str(signal.get("signal", signal.get("regime", "unknown")))
    features = signal.get("features_snapshot", {})
    confidence = float(signal.get("confidence", 0.0))

    drawdown = min(0.0, _feature(features, "kf_rolling_dd_20", "rolling_dd_20"))
    vol_10 = abs(_feature(features, "vol_10"))
    atr_norm_14 = abs(_feature(features, "atr_norm_14"))
    ret_1 = _feature(features, "kf_ret_1", "ret_1")
    ret_5 = _feature(features, "kf_ret_5", "ret_5")

    raw_risk = (
        0.45 * abs(drawdown)
        + 0.20 * vol_10
        + 0.20 * atr_norm_14
        + 0.10 * max(-ret_1, 0.0)
        + 0.05 * max(-ret_5, 0.0)
    )
    regime_multiplier = 1.20 if regime == "strong_bear" else 0.85
    alpha_signal = -max(
        0.0,
        min(1.0, math.tanh(4.0 * raw_risk) * max(confidence, 0.35) * regime_multiplier),
    )

    return {
        **signal,
        "strategy": "defensive",
        "strategy_action": "exit_to_cash" if regime == "strong_bear" else "reduce_exposure",
        "position_bias": "defensive",
        "risk_profile": "capital_preservation",
        "alpha_signal": float(alpha_signal),
        "strategy_components": {
            "drawdown": drawdown,
            "vol_10": vol_10,
            "atr_norm_14": atr_norm_14,
            "ret_1": ret_1,
            "ret_5": ret_5,
            "raw_risk": raw_risk,
            "regime_multiplier": regime_multiplier,
        },
    }
