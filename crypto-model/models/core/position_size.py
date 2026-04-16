from __future__ import annotations

import numpy as np


def alpha_to_size(
    alpha: float,
    vol: float,
    risk_budget: float = 1.0,
    max_leverage: float = 1.0,
) -> float:
    alpha = float(alpha)
    vol = float(vol)
    risk_budget = float(risk_budget)
    max_leverage = float(max_leverage)

    if vol <= 1e-8:
        return 0.0

    size = alpha / vol * risk_budget
    return float(np.clip(size, -max_leverage, max_leverage))
