from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class TokenModelSpec:
    token: str
    feature_set: str
    features: list[str]
    covariances: list[str]


@dataclass(frozen=True)
class ModelConfigPlan:
    defaults: dict[str, Any]
    token_models: dict[str, TokenModelSpec]
    feature_set_order: list[str]

    def get(self, token: str) -> TokenModelSpec:
        return self.token_models[token.upper()]

    @property
    def tokens(self) -> list[str]:
        return list(self.token_models.keys())


def load_model_config(config_path: str | Path) -> ModelConfigPlan:
    path = Path(config_path)
    raw_config = json.loads(path.read_text(encoding="utf-8"))
    return parse_model_config(raw_config)


def parse_model_config(raw_config: dict[str, Any]) -> ModelConfigPlan:
    if not isinstance(raw_config, dict):
        raise ValueError("config.json must contain a JSON object.")

    defaults = raw_config.get("DEFAULT", {})
    if defaults and not isinstance(defaults, dict):
        raise ValueError("DEFAULT config must be a JSON object.")

    token_models: dict[str, TokenModelSpec] = {}
    feature_set_order: list[str] = []
    feature_lookup: dict[str, tuple[str, ...]] = {}

    for token_name, token_config in raw_config.items():
        if token_name == "DEFAULT":
            continue

        if not isinstance(token_config, dict):
            raise ValueError(f"Config for {token_name} must be a JSON object.")

        merged = {**defaults, **token_config}
        feature_set = merged.get("features_set")
        features = merged.get("features")
        covariances = merged.get("covariance")

        if not isinstance(feature_set, str) or not feature_set:
            raise ValueError(
                f"{token_name}: features_set must be a non-empty string."
            )
        if (
            not isinstance(features, list)
            or not features
            or not all(isinstance(x, str) for x in features)
        ):
            raise ValueError(
                f"{token_name}: features must be a non-empty list of strings."
            )
        if (
            not isinstance(covariances, list)
            or not covariances
            or not all(isinstance(x, str) for x in covariances)
        ):
            raise ValueError(
                f"{token_name}: covariance must be a non-empty list of strings."
            )

        unique_covariances = list(dict.fromkeys(covariances))
        feature_tuple = tuple(features)
        existing = feature_lookup.get(feature_set)
        if existing is not None and existing != feature_tuple:
            raise ValueError(
                f"Feature set '{feature_set}' is defined with different feature lists in config.json."
            )
        feature_lookup[feature_set] = feature_tuple

        if feature_set not in feature_set_order:
            feature_set_order.append(feature_set)

        token_models[token_name.upper()] = TokenModelSpec(
            token=token_name.upper(),
            feature_set=feature_set,
            features=list(features),
            covariances=unique_covariances,
        )

    if not token_models:
        raise ValueError("config.json does not contain any token entries.")

    return ModelConfigPlan(
        defaults=dict(defaults),
        token_models=token_models,
        feature_set_order=feature_set_order,
    )
