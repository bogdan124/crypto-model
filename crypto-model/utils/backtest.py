
from models.core.hmm import HMMConfig, HMMModel
from fetcher.get_tokens import GetTokens
from fetcher.get_sentiment import GetSentimentAndTokens
from charts.histograms import Charting
from models.core.featureset.featureset import build_features
import pandas as pd
import numpy as np


def time_split(df: pd.DataFrame, train_ratio: float = 0.8):
    if not 0 < train_ratio < 1:
        raise ValueError("train_ratio must be between 0 and 1")

    split_idx = int(len(df) * train_ratio)
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()
    return train_df, test_df


def regime_metrics(states: pd.Series) -> dict:
    if len(states) <= 1:
        return {
            "n_switches": 0,
            "switch_rate": 0.0,
            "avg_state_duration": 0.0,
        }

    switches = int((states != states.shift(1)).sum())
    switch_rate = switches / len(states)

    durations = []
    current_len = 1
    arr = states.to_numpy()

    for i in range(1, len(arr)):
        if arr[i] == arr[i - 1]:
            current_len += 1
        else:
            durations.append(current_len)
            current_len = 1
    durations.append(current_len)

    avg_state_duration = float(np.mean(durations)) if durations else 0.0

    return {
        "n_switches": switches,
        "switch_rate": switch_rate,
        "avg_state_duration": avg_state_duration,
    }


def add_forward_return(df: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
    out = df.copy()
    out[f"fwd_ret_{horizon}"] = out["close"].shift(-horizon) / out["close"] - 1.0
    return out


def rank_states_by_forward_return(
    df: pd.DataFrame,
    states: pd.Series,
    horizon: int = 1
):
    """
    Rank states from worst to best using forward returns on TRAIN only.
    """
    col = f"fwd_ret_{horizon}"
    tmp = df.copy()
    tmp["state"] = states
    tmp = tmp.dropna(subset=[col])

    state_mean_returns = tmp.groupby("state")[col].mean().sort_values()
    ranked_states = list(state_mean_returns.index)  # worst -> best

    return ranked_states, state_mean_returns.to_dict()


def build_position_map(ranked_states: list[int]) -> dict:
    """
    Convert ranked states (worst -> best) into positions.
    Simple long-only default.

    For 5 states:
        worst         -> 0.0
        bear          -> 0.0
        neutral       -> 0.5
        bull          -> 1.0
        best          -> 1.0

    For 3 states:
        worst         -> 0.0
        middle        -> 0.5
        best          -> 1.0
    """
    n = len(ranked_states)

    if n == 5:
        weights = [0.0, 0.0, 0.5, 1.0, 1.0]
    elif n == 3:
        weights = [0.0, 0.5, 1.0]
    else:
        # generic fallback: linearly spread 0 -> 1
        weights = np.linspace(0.0, 1.0, n).tolist()

    return {state: weight for state, weight in zip(ranked_states, weights)}


def backtest_from_states(
    df: pd.DataFrame,
    states: pd.Series,
    position_map: dict,
    initial_capital: float = 1000.0,
    bars_per_year: int = 6 * 365,
    cost_per_trade: float = 0.0,
):
    """
    Backtest with optional transaction costs.
    - map state -> position
    - shift position by 1 bar to avoid lookahead
    - deduct cost_per_trade on every position change (slippage + fees)
    """
    tmp = df.copy()
    tmp["state"] = states
    tmp["asset_ret"] = tmp["close"].pct_change().fillna(0.0)
    tmp["position"] = tmp["state"].map(position_map).fillna(0.0)

    # Trade next bar using current state's signal
    tmp["position_lag"] = tmp["position"].shift(1).fillna(0.0)
    tmp["strategy_ret"] = tmp["position_lag"] * tmp["asset_ret"]

    # Transaction costs: deduct on every position change
    if cost_per_trade > 0:
        pos_delta = tmp["position_lag"].diff().abs().fillna(0.0)
        tmp["strategy_ret"] = tmp["strategy_ret"] - pos_delta * cost_per_trade

    tmp["equity"] = initial_capital * (1.0 + tmp["strategy_ret"]).cumprod()

    # Buy-and-hold baseline for the same period
    bh_equity = initial_capital * (1.0 + tmp["asset_ret"]).cumprod()
    bh_total = bh_equity.iloc[-1] / initial_capital - 1.0

    # Count trades
    n_trades = int((tmp["position_lag"].diff().abs() > 0).sum())

    # Metrics
    total_return = tmp["equity"].iloc[-1] / initial_capital - 1.0

    n_bars = len(tmp)
    years = n_bars / bars_per_year if bars_per_year > 0 else 0.0
    cagr = (tmp["equity"].iloc[-1] / initial_capital) ** (1.0 / years) - 1.0 if years > 0 else 0.0

    bh_cagr = (bh_equity.iloc[-1] / initial_capital) ** (1.0 / years) - 1.0 if years > 0 else 0.0

    running_max = tmp["equity"].cummax()
    drawdown = tmp["equity"] / running_max - 1.0
    max_drawdown = float(drawdown.min())

    ret_mean = tmp["strategy_ret"].mean()
    ret_std = tmp["strategy_ret"].std()
    sharpe = float((ret_mean / ret_std) * np.sqrt(bars_per_year)) if ret_std > 0 else 0.0

    return {
        "df": tmp,
        "equity_final": float(tmp["equity"].iloc[-1]),
        "total_return": float(total_return),
        "cagr": float(cagr),
        "max_drawdown": max_drawdown,
        "sharpe": sharpe,
        "n_trades": n_trades,
        "bh_return": float(bh_total),
        "bh_cagr": float(bh_cagr),
        "excess_return": float(total_return - bh_total),
    }


def normalize_series(s: pd.Series, higher_is_better: bool = True) -> pd.Series:
    s = s.astype(float)
    if s.nunique() <= 1:
        return pd.Series(0.5, index=s.index)

    norm = (s - s.min()) / (s.max() - s.min())
    return norm if higher_is_better else 1.0 - norm
