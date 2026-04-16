from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional, List, Dict, Any
import pickle

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from hmmlearn.hmm import GaussianHMM

from fetcher.get_tokens import GetTokens
from models.core.featureset.featureset import build_features
from utils.time_utils import ensure_utc_datetime, timeframe_to_timedelta


@dataclass
class HMMConfig:
    # model structure
    n_states: int = 5
    covariance_type: str = "diag"   # "full", "diag", "spherical", "tied"

    # training
    n_iter: int = 200
    tol: float = 1e-3
    random_state: int = 42
    n_restarts: int = 5
    verbose: bool = False

    # preprocessing
    scale: bool = True
    fillna_method: str = "drop"     # "drop", "ffill", "bfill", "zero"

    # hmmlearn params
    init_params: str = "stmc"
    params: str = "stmc"

    # safety
    min_rows: int = 100


@dataclass
class HMMTrainingResult:
    training_rows: int
    ranked_states: List[int]
    position_map: Dict[int, float]
    regime_map: Dict[int, str]
    horizon: int


@dataclass
class ManagedHMMSettings:
    token: str
    features: List[str]
    model_name: str | None = None
    timeframe: str = "4h"
    predict_at: datetime | str | None = None
    years_back: float | None = None
    training_lookback_days: int = 730
    retrain_interval_days: int = 7
    live_lookback_bars: int = 600
    min_confidence: float = 0.0
    horizon: int = 1
    covariance_type: str | None = None
    model_path: str | None = None
    hmm_config: HMMConfig = field(default_factory=HMMConfig)

    def __post_init__(self) -> None:
        if self.covariance_type is not None:
            self.hmm_config.covariance_type = self.covariance_type
        else:
            self.covariance_type = self.hmm_config.covariance_type
        if self.years_back is not None:
            self.training_lookback_days = max(1, int(self.years_back * 365))
        else:
            self.years_back = round(self.training_lookback_days / 365, 4)


class HMMModel:
    """
    A minimal, modular HMM wrapper.

    Responsibilities:
    - fit on a feature matrix
    - predict hidden states
    - predict state probabilities
    - expose transition matrix / means / covariances
    - save / load model

    It does NOT:
    - fetch market data

    Convenience helpers can:
    - build features from OHLCV
    - rank states using forward returns
    - map states into simple long-only target positions
    """

    def __init__(self, config: HMMConfig):
        self.config = config

        self.model: Optional[GaussianHMM] = None
        self.scaler: Optional[StandardScaler] = None

        self.feature_names_: List[str] = []
        self.best_score_: Optional[float] = None
        self.is_fitted_: bool = False
        self.ranked_states_: List[int] = []
        self.position_map_: Dict[int, float] = {}
        self.regime_map_: Dict[int, str] = {}
        self.training_rows_: Optional[int] = None
        self.metadata_: Dict[str, Any] = {}

    # =========================
    # Public API
    # =========================
    def fit(self, df: pd.DataFrame, feature_columns: List[str]) -> "HMMModel":
        """
        Train the HMM on the given feature columns.
        """
        df_clean = self._prepare_dataframe(df, feature_columns)
        X = self._to_matrix(df_clean, feature_columns, fit_scaler=True)

        if len(X) < self.config.min_rows:
            raise ValueError(
                f"Need at least {self.config.min_rows} rows after cleaning, got {len(X)}."
            )

        best_model = None
        best_score = -np.inf

        for i in range(self.config.n_restarts):
            seed = self.config.random_state + i

            candidate = GaussianHMM(
                n_components=self.config.n_states,
                covariance_type=self.config.covariance_type,
                n_iter=self.config.n_iter,
                tol=self.config.tol,
                random_state=seed,
                verbose=self.config.verbose,
                init_params=self.config.init_params,
                params=self.config.params,
            )

            try:
                candidate.fit(X)
                score = candidate.score(X)

                if score > best_score:
                    best_score = score
                    best_model = candidate
            except Exception as e:
                if self.config.verbose:
                    print(f"[WARN] restart={i} failed: {e}")

        if best_model is None:
            raise RuntimeError("All HMM restarts failed.")

        self.model = best_model
        self.best_score_ = float(best_score)
        self.feature_names_ = list(feature_columns)
        self.is_fitted_ = True

        return self

    def train(
        self,
        raw_df: pd.DataFrame,
        feature_columns: List[str],
        horizon: int = 1,
    ) -> HMMTrainingResult:
        """
        Convenience training flow for OHLCV data:
        - build features
        - add forward return
        - fit the HMM
        - rank states by forward return
        - build a simple long-only position map
        """
        feature_df = build_features(raw_df)
        feature_df = self._add_forward_return(feature_df, horizon=horizon)
        prepared = feature_df.dropna(
            subset=feature_columns + [f"fwd_ret_{horizon}"]
        ).copy()

        if len(prepared) < self.config.min_rows:
            raise ValueError(
                f"Need at least {self.config.min_rows} rows after preparation, got {len(prepared)}."
            )

        self.fit(prepared, feature_columns)
        states = self.predict_states(prepared)
        ranked_states, _ = self._rank_states_by_forward_return(
            prepared,
            states,
            horizon=horizon,
        )
        position_map = self._build_position_map(ranked_states)
        regime_map = self._build_regime_map(ranked_states)

        self.ranked_states_ = list(ranked_states)
        self.position_map_ = dict(position_map)
        self.regime_map_ = dict(regime_map)
        self.training_rows_ = len(prepared)

        return HMMTrainingResult(
            training_rows=len(prepared),
            ranked_states=list(ranked_states),
            position_map=dict(position_map),
            regime_map=dict(regime_map),
            horizon=horizon,
        )

    def predict_states(self, df: pd.DataFrame) -> pd.Series:
        """
        Predict hidden state for each row.
        """
        self._check_fitted()
        df_clean = self._prepare_dataframe(df, self.feature_names_)
        X = self._to_matrix(df_clean, self.feature_names_, fit_scaler=False)
        states = self.model.predict(X)
        return pd.Series(states, index=df_clean.index, name="state")

    def predict_proba(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Predict posterior probability for each hidden state.
        """
        self._check_fitted()
        df_clean = self._prepare_dataframe(df, self.feature_names_)
        X = self._to_matrix(df_clean, self.feature_names_, fit_scaler=False)
        probs = self.model.predict_proba(X)

        columns = [f"state_{i}_prob" for i in range(self.config.n_states)]
        return pd.DataFrame(probs, index=df_clean.index, columns=columns)

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Return cleaned dataframe + predicted state + posterior probabilities.
        """
        self._check_fitted()
        df_clean = self._prepare_dataframe(df, self.feature_names_)

        states = self.predict_states(df_clean)
        probs = self.predict_proba(df_clean)

        out = df_clean.copy()
        out["state"] = states
        out["regime"] = states.map(self.regime_map_).fillna("unknown")
        out = out.join(probs)
        return out

    def predict_latest_state(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Predict the latest state and confidence.
        """
        self._check_fitted()
        df_clean = self._prepare_dataframe(df, self.feature_names_)
        X = self._to_matrix(df_clean, self.feature_names_, fit_scaler=False)

        if len(X) == 0:
            raise ValueError("No usable rows after preprocessing.")

        last_x = X[-1:].copy()
        probs = self.model.predict_proba(last_x)[0]
        state = int(np.argmax(probs))
        confidence = float(probs[state])

        return {
            "state": state,
            "regime": self.regime_map_.get(state, "unknown"),
            "signal": self.regime_map_.get(state, "unknown"),
            "confidence": confidence,
            "probabilities": {f"state_{i}": float(probs[i]) for i in range(len(probs))}
        }

    def predict_latest_signal(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Predict the latest state and map it to a target position.
        Requires `train()` to have been called, or `position_map_` to be set.
        """
        if not self.position_map_:
            raise RuntimeError("Position map is not available. Call train() first.")

        latest = self.predict_latest_state(df)
        state = int(latest["state"])
        latest["target_position"] = float(self.position_map_.get(state, 0.0))
        return latest

    def score(self, df: pd.DataFrame) -> float:
        """
        Log-likelihood score on a dataset.
        Higher is better for the fitted HMM.
        """
        self._check_fitted()
        df_clean = self._prepare_dataframe(df, self.feature_names_)
        X = self._to_matrix(df_clean, self.feature_names_, fit_scaler=False)
        return float(self.model.score(X))

    def bic(self, df: pd.DataFrame) -> float:
        """
        Bayesian Information Criterion.
        Lower is usually better.
        """
        self._check_fitted()
        df_clean = self._prepare_dataframe(df, self.feature_names_)
        X = self._to_matrix(df_clean, self.feature_names_, fit_scaler=False)

        log_likelihood = self.model.score(X)
        n_samples, n_features = X.shape
        n_params = self._estimate_num_params(n_features)

        return float(-2 * log_likelihood + n_params * np.log(n_samples))

    def aic(self, df: pd.DataFrame) -> float:
        """
        Akaike Information Criterion.
        Lower is usually better.
        """
        self._check_fitted()
        df_clean = self._prepare_dataframe(df, self.feature_names_)
        X = self._to_matrix(df_clean, self.feature_names_, fit_scaler=False)

        log_likelihood = self.model.score(X)
        _, n_features = X.shape
        n_params = self._estimate_num_params(n_features)

        return float(-2 * log_likelihood + 2 * n_params)

    def transition_matrix(self) -> pd.DataFrame:
        self._check_fitted()
        idx = [f"state_{i}" for i in range(self.config.n_states)]
        cols = [f"state_{i}" for i in range(self.config.n_states)]
        return pd.DataFrame(self.model.transmat_, index=idx, columns=cols)

    def means(self) -> pd.DataFrame:
        self._check_fitted()
        return pd.DataFrame(
            self.model.means_,
            index=[f"state_{i}" for i in range(self.config.n_states)],
            columns=self.feature_names_,
        )

    def covariances(self):
        self._check_fitted()
        return self.model.covars_

    def summary(self) -> Dict[str, Any]:
        self._check_fitted()
        return {
            "config": asdict(self.config),
            "feature_names": self.feature_names_,
            "best_score": self.best_score_,
            "n_states": self.config.n_states,
            "covariance_type": self.config.covariance_type,
            "ranked_states": self.ranked_states_,
            "position_map": self.position_map_,
            "regime_map": self.regime_map_,
            "training_rows": self.training_rows_,
            "metadata": self.metadata_,
        }

    def save(self, path: str) -> None:
        self._check_fitted()
        payload = {
            "config": self.config,
            "model": self.model,
            "scaler": self.scaler,
            "feature_names": self.feature_names_,
            "best_score": self.best_score_,
            "is_fitted": self.is_fitted_,
            "ranked_states": self.ranked_states_,
            "position_map": self.position_map_,
            "regime_map": self.regime_map_,
            "training_rows": self.training_rows_,
            "metadata": self.metadata_,
        }
        with open(path, "wb") as f:
            pickle.dump(payload, f)

    @classmethod
    def load(cls, path: str) -> "HMMModel":
        with open(path, "rb") as f:
            payload = pickle.load(f)

        obj = cls(payload["config"])
        obj.model = payload["model"]
        obj.scaler = payload["scaler"]
        obj.feature_names_ = payload["feature_names"]
        obj.best_score_ = payload["best_score"]
        obj.is_fitted_ = payload["is_fitted"]
        obj.ranked_states_ = payload.get("ranked_states", [])
        obj.position_map_ = payload.get("position_map", {})
        obj.regime_map_ = payload.get("regime_map", {})
        obj.training_rows_ = payload.get("training_rows")
        obj.metadata_ = payload.get("metadata", {})
        return obj

    # =========================
    # Internal helpers
    # =========================
    def _prepare_dataframe(self, df: pd.DataFrame, feature_columns: List[str]) -> pd.DataFrame:
        if not isinstance(df, pd.DataFrame):
            raise TypeError("df must be a pandas DataFrame")

        if not feature_columns:
            raise ValueError("feature_columns cannot be empty")

        missing = [col for col in feature_columns if col not in df.columns]
        if missing:
            raise ValueError(f"Missing feature columns: {missing}")

        out = df.copy()

        if self.config.fillna_method == "drop":
            out = out.dropna(subset=feature_columns)
        elif self.config.fillna_method == "ffill":
            out[feature_columns] = out[feature_columns].ffill()
            out = out.dropna(subset=feature_columns)
        elif self.config.fillna_method == "bfill":
            out[feature_columns] = out[feature_columns].bfill()
            out = out.dropna(subset=feature_columns)
        elif self.config.fillna_method == "zero":
            out[feature_columns] = out[feature_columns].fillna(0.0)
        else:
            raise ValueError(
                "fillna_method must be one of: 'drop', 'ffill', 'bfill', 'zero'"
            )

        return out

    def _to_matrix(
        self,
        df: pd.DataFrame,
        feature_columns: List[str],
        fit_scaler: bool
    ) -> np.ndarray:
        X = df[feature_columns].astype(float).values

        if self.config.scale:
            if fit_scaler:
                self.scaler = StandardScaler()
                X = self.scaler.fit_transform(X)
            else:
                if self.scaler is None:
                    raise RuntimeError("Scaler has not been fitted.")
                X = self.scaler.transform(X)

        return X

    def _estimate_num_params(self, n_features: int) -> int:
        """
        Rough parameter count for AIC/BIC.
        """
        n_states = self.config.n_states

        # start probabilities
        startprob_params = n_states - 1

        # transition probabilities
        transmat_params = n_states * (n_states - 1)

        # means
        mean_params = n_states * n_features

        # covariances
        if self.config.covariance_type == "diag":
            cov_params = n_states * n_features
        elif self.config.covariance_type == "full":
            cov_params = n_states * (n_features * (n_features + 1) // 2)
        elif self.config.covariance_type == "spherical":
            cov_params = n_states
        elif self.config.covariance_type == "tied":
            cov_params = n_features * (n_features + 1) // 2
        else:
            raise ValueError(f"Unsupported covariance_type: {self.config.covariance_type}")

        return startprob_params + transmat_params + mean_params + cov_params

    def _add_forward_return(self, df: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
        out = df.copy()
        out[f"fwd_ret_{horizon}"] = out["close"].shift(-horizon) / out["close"] - 1.0
        return out

    def _rank_states_by_forward_return(
        self,
        df: pd.DataFrame,
        states: pd.Series,
        horizon: int = 1,
    ) -> tuple[List[int], Dict[int, float]]:
        col = f"fwd_ret_{horizon}"
        tmp = df.copy()
        tmp["state"] = states
        tmp = tmp.dropna(subset=[col])

        state_mean_returns = tmp.groupby("state")[col].mean().sort_values()
        ranked_states = list(state_mean_returns.index)
        return ranked_states, state_mean_returns.to_dict()

    def _build_position_map(self, ranked_states: List[int]) -> Dict[int, float]:
        n = len(ranked_states)

        if n == 5:
            weights = [0.0, 0.0, 0.5, 1.0, 1.0]
        elif n == 3:
            weights = [0.0, 0.5, 1.0]
        else:
            weights = np.linspace(0.0, 1.0, n).tolist()

        return {state: weight for state, weight in zip(ranked_states, weights)}

    def _build_regime_map(self, ranked_states: List[int]) -> Dict[int, str]:
        n = len(ranked_states)

        if n == 5:
            labels = ["strong_bear", "bear", "neutral", "bull", "strong_bull"]
        elif n == 3:
            labels = ["bear", "neutral", "bull"]
        else:
            labels = [f"regime_{idx + 1}" for idx in range(n)]

        return {state: label for state, label in zip(ranked_states, labels)}

    def _check_fitted(self) -> None:
        if not self.is_fitted_ or self.model is None:
            raise RuntimeError("Model is not fitted yet.")


class ManagedHMM:
    def __init__(
        self,
        settings: ManagedHMMSettings,
        fetcher: GetTokens | None = None,
    ):
        self.settings = settings
        self.fetcher = fetcher or GetTokens(default_timeframe=settings.timeframe)
        self.model = HMMModel(settings.hmm_config)
        self.last_trained_at: Optional[datetime] = None

    def train(self, now: datetime | str | None = None) -> HMMTrainingResult:
        now = self._resolve_now(now)
        training_start = now - timedelta(days=self.settings.training_lookback_days)

        raw_df = self.fetcher.fetch_ohlcv_range(
            self.settings.token,
            self.settings.timeframe,
            training_start.strftime("%Y-%m-%dT%H:%M:%S"),
            now.strftime("%Y-%m-%dT%H:%M:%S"),
        )
        result = self.model.train(
            raw_df,
            feature_columns=self.settings.features,
            horizon=self.settings.horizon,
        )
        self.last_trained_at = now
        self.model.metadata_ = {
            "token": self.settings.token,
            "model_name": self.settings.model_name,
            "timeframe": self.settings.timeframe,
            "trained_at": now.isoformat(),
            "predict_at": self.settings.predict_at,
            "years_back": self.settings.years_back,
        }
        return result

    def retrained(
        self,
        now: datetime | str | None = None,
        save: bool = False,
        model_path: str | Path | None = None,
    ) -> Dict[str, Any]:
        result = self.train(now)
        saved_to = None
        if save:
            saved_to = str(self.save(model_path))
        return {
            "token": self.settings.token,
            "trained_at": self.last_trained_at.isoformat() if self.last_trained_at else None,
            "training_rows": result.training_rows,
            "position_map": dict(result.position_map),
            "regime_map": dict(result.regime_map),
            "saved_to": saved_to,
        }

    def retrain(
        self,
        now: datetime | str | None = None,
        save: bool = False,
        model_path: str | Path | None = None,
    ) -> Dict[str, Any]:
        return self.retrained(now=now, save=save, model_path=model_path)

    def needs_retrain(self, now: datetime | str | None = None) -> bool:
        now = self._resolve_now(now)
        if self.last_trained_at is None or not self.model.is_fitted_:
            return True
        return now - self.last_trained_at >= timedelta(
            days=self.settings.retrain_interval_days
        )

    def save(self, model_path: str | Path | None = None) -> Path:
        resolved_path = self._resolve_model_path(model_path)
        resolved_path.parent.mkdir(parents=True, exist_ok=True)
        trained_at = self.last_trained_at or self._resolve_now(None)
        self.model.metadata_.update(
            {
                "token": self.settings.token,
                "model_name": self.settings.model_name,
                "timeframe": self.settings.timeframe,
                "trained_at": trained_at.isoformat(),
                "predict_at": self.settings.predict_at,
                "years_back": self.settings.years_back,
            }
        )
        self.model.save(str(resolved_path))
        return resolved_path

    def run(
        self,
        now: datetime | str | None = None,
        retrained: bool = False,
        save: bool = False,
        model_path: str | Path | None = None,
    ) -> Dict[str, Any]:
        now = self._resolve_now(now)
        self._load_local_model_if_needed(model_path)
        if retrained or self.needs_retrain(now):
            self.retrained(now=now, save=save, model_path=model_path)

        live_start = now - timeframe_to_timedelta(
            self.settings.timeframe
        ) * self.settings.live_lookback_bars
        raw_df = self.fetcher.fetch_ohlcv_range(
            self.settings.token,
            self.settings.timeframe,
            live_start.strftime("%Y-%m-%dT%H:%M:%S"),
            now.strftime("%Y-%m-%dT%H:%M:%S"),
        )
        feature_df = build_features(raw_df)
        live_df = feature_df.dropna(subset=self.settings.features).copy()
        if live_df.empty:
            raise ValueError(f"{self.settings.token}: no usable live rows.")

        signal = self.model.predict_latest_signal(live_df)
        confidence = float(signal["confidence"])
        latest_row = live_df.iloc[-1]
        features_snapshot = {
            feature: float(latest_row[feature])
            for feature in self.settings.features
            if feature in latest_row and pd.notna(latest_row[feature])
        }

        return {
            "token": self.settings.token,
            "timestamp": now.isoformat(),
            "candle_timestamp": pd.Timestamp(live_df["timestamp"].iloc[-1]).isoformat(),
            "price": float(live_df["close"].iloc[-1]),
            "state": int(signal["state"]),
            "regime": signal["regime"],
            "signal": signal["signal"],
            "confidence": confidence,
            "probabilities": dict(signal["probabilities"]),
            "target_position": float(signal["target_position"]),
            "signal_allowed": confidence >= self.settings.min_confidence,
            "trained_at": self.last_trained_at.isoformat() if self.last_trained_at else None,
            "features_snapshot": features_snapshot,
        }

    def get_state(self) -> Dict[str, Any]:
        return {
            "token": self.settings.token,
            "trained": self.model.is_fitted_,
            "last_trained_at": self.last_trained_at.isoformat() if self.last_trained_at else None,
            "training_rows": self.model.training_rows_,
            "position_map": dict(self.model.position_map_),
            "regime_map": dict(self.model.regime_map_),
            "model_name": self.settings.model_name,
            "covariance_type": self.settings.hmm_config.covariance_type,
            "model_path": self.settings.model_path,
        }

    def load(self, model_path: str | Path | None = None) -> Path:
        resolved_path = self._resolve_model_path(model_path)
        if not resolved_path.exists():
            raise FileNotFoundError(f"Model file not found: {resolved_path}")

        self.model = HMMModel.load(str(resolved_path))
        trained_at = self.model.metadata_.get("trained_at")
        self.last_trained_at = ensure_utc_datetime(trained_at) if trained_at else None
        return resolved_path

    def _load_local_model_if_needed(self, model_path: str | Path | None = None) -> bool:
        if self.model.is_fitted_:
            return False

        resolved_path = self._resolve_model_path(model_path)
        if not resolved_path.exists():
            return False

        self.load(resolved_path)
        return True

    def _resolve_model_path(self, model_path: str | Path | None = None) -> Path:
        default_name = self.settings.model_name or self.settings.token.lower()
        candidate = Path(model_path or self.settings.model_path or Path("data") / default_name / "model.pkl")
        if candidate.suffix:
            return candidate
        return candidate / "model.pkl"

    def _resolve_now(self, now: datetime | str | None) -> datetime:
        if now is not None:
            return ensure_utc_datetime(now)
        return ensure_utc_datetime(self.settings.predict_at)
