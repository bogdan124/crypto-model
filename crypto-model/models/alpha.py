from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from models.core.defensive import defensive
from models.core.mean_reversion import mean_reversion
from models.core.momentum import momentum
from models.core.position_size import alpha_to_size
from models.model import Model, ModelSettings
from utils.config_parser import ModelConfigPlan, load_model_config


@dataclass
class AlphaSettings:
    config_path: str | Path = "config.json"
    data_root: str | Path = "data"
    predict_at: datetime | str | None = None
    years_back: float = 2
    retrain_interval_days: int = 3
    timeframe: str = "4h"
    live_lookback_bars: int = 600
    min_confidence: float = 0.0
    risk_budget: float = 1.0
    max_leverage: float = 1.0


class Alpha:
    def __init__(self, settings: AlphaSettings | None = None) -> None:
        self.settings = settings or AlphaSettings()
        self.plan: ModelConfigPlan = load_model_config(self.settings.config_path)

    def run(self, token: str = "BTC") -> float:
        strategy_result = self._predict_with_strategy(token)
        return float(strategy_result["alpha_signal"])

    def run_details(self, token: str = "BTC") -> dict[str, Any]:
        return self._predict_with_strategy(token)

    def run_size(self, token: str = "BTC") -> float:
        strategy_result = self._predict_with_strategy(token)
        return float(strategy_result["position_size"])
    
    def calculate_capital_to_invest(self, token: str = "BTC"):
        strategy_result = self._predict_with_strategy(token)
        return float(strategy_result["position_size"])

    def _predict_with_strategy(self, token: str) -> dict[str, Any]:
        model = self.build_model(token)
        signal = model.predict()

        if signal["signal"] in {"strong_bull", "bull"}:
            strategy_result = momentum(signal)
        elif signal["signal"] == "neutral":
            strategy_result = mean_reversion(signal)
        else:
            strategy_result = defensive(signal)

        return self._apply_position_sizing(strategy_result)

    def _apply_position_sizing(self, strategy_result: dict[str, Any]) -> dict[str, Any]:
        estimated_vol = self._estimate_volatility(strategy_result)
        position_size = alpha_to_size(
            alpha=float(strategy_result["alpha_signal"]),
            vol=estimated_vol,
            risk_budget=self.settings.risk_budget,
            max_leverage=self.settings.max_leverage,
        )
        return {
            **strategy_result,
            "estimated_vol": estimated_vol,
            "risk_budget": float(self.settings.risk_budget),
            "max_leverage": float(self.settings.max_leverage),
            "position_size": position_size,
        }

    def _estimate_volatility(self, strategy_result: dict[str, Any]) -> float:
        features = strategy_result.get("features_snapshot", {})
        for name in ("vol_10", "atr_norm_14"):
            value = features.get(name)
            if value is not None:
                return abs(float(value))
        return 0.0

    def build_model(self, token: str) -> Model:
        spec = self.plan.get(token)
        covariance_type = spec.covariances[0]
        token_slug = spec.token.lower()
        model_path = Path(self.settings.data_root) / token_slug / f"{token_slug}_hmm.pkl"

        return Model(
            ModelSettings(
                token=spec.token,
                features=spec.features,
                model_name=token_slug,
                timeframe=self.settings.timeframe,
                predict_at=self.settings.predict_at,
                years_back=self.settings.years_back,
                retrain_interval_days=self.settings.retrain_interval_days,
                live_lookback_bars=self.settings.live_lookback_bars,
                min_confidence=self.settings.min_confidence,
                covariance_type=covariance_type,
                model_path=str(model_path),
            )
        )

    def instantiate_models(
        self,
        save: bool = True,
        now: datetime | str | None = None,
    ) -> dict[str, Model]:
        models: dict[str, Model] = {}

        for token in self.plan.tokens:
            model = self.build_model(token)
            models[token] = model
            if save:
                model.train(now=now, save=True)

        return models
