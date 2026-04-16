from __future__ import annotations

import numpy as np
import pandas as pd
from filterpy.kalman import KalmanFilter as _KF


def _kalman_smooth(series: pd.Series, R: float = 1.0, Q: float = 0.01) -> pd.Series:
    """
    Apply 1D Kalman filter to denoise a time series.

    Parameters
    ----------
    R : measurement noise — higher = more smoothing (trust model over data)
    Q : process noise   — higher = less smoothing (trust data over model)
    """
    vals = series.values.astype(float)

    kf = _KF(dim_x=1, dim_z=1)
    kf.F = np.array([[1.0]])        # state transition: random walk
    kf.H = np.array([[1.0]])        # measurement: direct observation
    kf.R = np.array([[R]])          # measurement noise
    kf.Q = np.array([[Q]])          # process noise
    kf.P = np.array([[1.0]])        # initial covariance

    first_valid = np.where(~np.isnan(vals))[0]
    if len(first_valid) == 0:
        return series.copy()
    kf.x = np.array([[vals[first_valid[0]]]])

    out = np.full(len(vals), np.nan)
    for i in range(first_valid[0], len(vals)):
        kf.predict()
        if np.isnan(vals[i]):
            out[i] = kf.x[0, 0]
        else:
            kf.update(np.array([[vals[i]]]))
            out[i] = kf.x[0, 0]

    return pd.Series(out, index=series.index)


def _wilder_smooth(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(alpha=1 / period, adjust=False).mean()


def _true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)

    avg_gain = _wilder_smooth(gain, period)
    avg_loss = _wilder_smooth(loss, period)

    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))


def _cci(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 20) -> pd.Series:
    tp = (high + low + close) / 3.0
    tp_ma = tp.rolling(period).mean()
    mad = (tp - tp_ma).abs().rolling(period).mean()
    return (tp - tp_ma) / (0.015 * mad)


def _adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = pd.Series(
        np.where((up_move > down_move) & (up_move > 0), up_move, 0.0),
        index=high.index,
    )
    minus_dm = pd.Series(
        np.where((down_move > up_move) & (down_move > 0), down_move, 0.0),
        index=high.index,
    )

    tr = _true_range(high, low, close)

    atr = _wilder_smooth(tr, period)
    plus_di = 100.0 * _wilder_smooth(plus_dm, period) / atr
    minus_di = 100.0 * _wilder_smooth(minus_dm, period) / atr

    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di)
    adx = _wilder_smooth(dx, period)
    return adx


def _aroon_up(high: pd.Series, period: int = 25) -> pd.Series:
    def calc(x: np.ndarray) -> float:
        idx = int(np.argmax(x))
        periods_since_high = len(x) - 1 - idx
        return 100.0 * (period - periods_since_high) / period

    return high.rolling(period).apply(calc, raw=True)


def _aroon_down(low: pd.Series, period: int = 25) -> pd.Series:
    def calc(x: np.ndarray) -> float:
        idx = int(np.argmin(x))
        periods_since_low = len(x) - 1 - idx
        return 100.0 * (period - periods_since_low) / period

    return low.rolling(period).apply(calc, raw=True)


def _obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    direction = np.sign(close.diff()).fillna(0.0)
    return (direction * volume).cumsum()


def _ad_line(high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series) -> pd.Series:
    hl_range = (high - low).replace(0.0, np.nan)
    mfm = ((close - low) - (high - close)) / hl_range
    mfm = mfm.fillna(0.0)
    mfv = mfm * volume
    return mfv.cumsum()


def _chaikin_money_flow(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    volume: pd.Series,
    period: int = 20,
) -> pd.Series:
    hl_range = (high - low).replace(0.0, np.nan)
    mfm = ((close - low) - (high - close)) / hl_range
    mfm = mfm.fillna(0.0)
    mfv = mfm * volume
    return mfv.rolling(period).sum() / volume.rolling(period).sum()


def _twiggs_money_flow(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    volume: pd.Series,
    period: int = 21,
) -> pd.Series:
    # Practical approximation using smoothed money flow
    prev_close = close.shift(1)
    true_high = pd.concat([high, prev_close], axis=1).max(axis=1)
    true_low = pd.concat([low, prev_close], axis=1).min(axis=1)
    trh_trl = (true_high - true_low).replace(0.0, np.nan)

    range_pos = ((close - true_low) - (true_high - close)) / trh_trl
    range_pos = range_pos.fillna(0.0)

    mfv = range_pos * volume
    num = _wilder_smooth(mfv, period)
    den = _wilder_smooth(volume, period)
    return num / den


def _choppiness_index(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 14,
) -> pd.Series:
    tr = _true_range(high, low, close)
    tr_sum = tr.rolling(period).sum()
    hh = high.rolling(period).max()
    ll = low.rolling(period).min()
    denom = (hh - ll).replace(0.0, np.nan)
    chop = 100.0 * np.log10(tr_sum / denom) / np.log10(period)
    return chop


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build all supported features for your HMM experiments.

    Required columns:
        open, high, low, close, volume
    """
    out = df.copy()

    required_cols = ["open", "high", "low", "close", "volume"]
    missing = [c for c in required_cols if c not in out.columns]
    if missing:
        raise ValueError(f"Missing OHLCV columns: {missing}")

    out = out.sort_index().copy()

    open_ = out["open"].astype(float)
    high = out["high"].astype(float)
    low = out["low"].astype(float)
    close = out["close"].astype(float)
    volume = out["volume"].astype(float)

    # Returns
    out["ret_1"] = close.pct_change(1)
    out["ret_3"] = close.pct_change(3)
    out["ret_5"] = close.pct_change(5)
    out["ret_10"] = close.pct_change(10)
    out["ret_20"] = close.pct_change(20)

    # Volatility
    out["vol_5"] = out["ret_1"].rolling(5).std()
    out["vol_10"] = out["ret_1"].rolling(10).std()
    out["vol_20"] = out["ret_1"].rolling(20).std()
    out["vol_ratio_5_20"] = out["vol_5"] / out["vol_20"]

    neg_ret = out["ret_1"].where(out["ret_1"] < 0.0, 0.0)
    out["downside_vol_10"] = neg_ret.rolling(10).std()
    out["downside_vol_20"] = neg_ret.rolling(20).std()

    # EMA / trend
    out["ema_12"] = close.ewm(span=12, adjust=False).mean()
    out["ema_20"] = close.ewm(span=20, adjust=False).mean()
    out["ema_26"] = close.ewm(span=26, adjust=False).mean()
    out["ema_50"] = close.ewm(span=50, adjust=False).mean()
    out["ema_100"] = close.ewm(span=100, adjust=False).mean()
    out["ema_200"] = close.ewm(span=200, adjust=False).mean()

    out["dist_ema_50"] = close / out["ema_50"] - 1.0
    out["dist_ema_100"] = close / out["ema_100"] - 1.0
    out["dist_ema_200"] = close / out["ema_200"] - 1.0

    out["ema_20_slope"] = out["ema_20"].pct_change(1)
    out["ema_50_slope"] = out["ema_50"].pct_change(1)
    out["ema_50_200_spread"] = out["ema_50"] / out["ema_200"] - 1.0

    # Drawdown
    roll_max_20 = close.rolling(20).max()
    roll_max_50 = close.rolling(50).max()
    out["rolling_dd_20"] = close / roll_max_20 - 1.0
    out["rolling_dd_50"] = close / roll_max_50 - 1.0

    # Bollinger / z-score
    ma20 = close.rolling(20).mean()
    std20 = close.rolling(20).std()

    upper = ma20 + 2.0 * std20
    lower = ma20 - 2.0 * std20
    band_width = upper - lower

    out["bb_percent_b"] = (close - lower) / band_width
    out["bb_bandwidth_20"] = band_width / ma20
    out["price_z_20"] = (close - ma20) / std20

    # ATR normalized
    tr = _true_range(high, low, close)
    atr_14 = tr.rolling(14).mean()
    out["atr_norm_14"] = atr_14 / close

    # Momentum / oscillators
    out["rsi_14"] = _rsi(close, 14)
    out["cci_20"] = _cci(high, low, close, 20)

    # ADX / Aroon
    out["adx_14"] = _adx(high, low, close, 14)
    out["aroon_up_25"] = _aroon_up(high, 25)
    out["aroon_down_25"] = _aroon_down(low, 25)
    out["aroon_osc_25"] = out["aroon_up_25"] - out["aroon_down_25"]

    # Volume-based
    vol_mean_20 = volume.rolling(20).mean()
    vol_std_20 = volume.rolling(20).std()
    out["volume_z_20"] = (volume - vol_mean_20) / vol_std_20

    out["obv"] = _obv(close, volume)
    out["obv_slope_20"] = out["obv"].pct_change(20)

    out["ad_line"] = _ad_line(high, low, close, volume)
    out["ad_line_slope_20"] = out["ad_line"].pct_change(20)

    out["chaikin_money_flow_20"] = _chaikin_money_flow(high, low, close, volume, 20)
    out["twiggs_money_flow_21"] = _twiggs_money_flow(high, low, close, volume, 21)

    # MACD
    out["macd_line"] = out["ema_12"] - out["ema_26"]
    out["macd_signal"] = out["macd_line"].ewm(span=9, adjust=False).mean()
    out["macd_hist"] = out["macd_line"] - out["macd_signal"]

    # Choppiness
    out["choppiness_14"] = _choppiness_index(high, low, close, 14)

    # ── Additional indicators for FS4 variant testing ────────

    # Stochastic %K slow (14, smoothed over 3)
    lowest_14 = low.rolling(14).min()
    highest_14 = high.rolling(14).max()
    hl_range_14 = (highest_14 - lowest_14).replace(0.0, np.nan)
    out["stoch_k_14"] = ((close - lowest_14) / hl_range_14 * 100.0).rolling(3).mean()

    # Williams %R (14)
    out["williams_r_14"] = (highest_14 - close) / hl_range_14 * -100.0

    # Money Flow Index (14)
    tp_mfi = (high + low + close) / 3.0
    mf_raw = tp_mfi * volume
    tp_delta = tp_mfi.diff()
    pos_mf = mf_raw.where(tp_delta > 0, 0.0).rolling(14).sum()
    neg_mf = mf_raw.where(tp_delta <= 0, 0.0).rolling(14).sum()
    mf_ratio = pos_mf / neg_mf.replace(0.0, np.nan)
    out["mfi_14"] = 100.0 - (100.0 / (1.0 + mf_ratio))

    # TRIX (15) — triple-smoothed EMA rate of change
    e1 = close.ewm(span=15, adjust=False).mean()
    e2 = e1.ewm(span=15, adjust=False).mean()
    e3 = e2.ewm(span=15, adjust=False).mean()
    out["trix_15"] = e3.pct_change() * 100.0

    # Force Index (13-period EMA, normalized by rolling abs mean)
    fi_raw = close.diff() * volume
    fi_smooth = fi_raw.ewm(span=13, adjust=False).mean()
    fi_scale = fi_smooth.abs().ewm(span=50, adjust=False).mean().replace(0.0, np.nan)
    out["force_index_13"] = fi_smooth / fi_scale

    # Ease of Movement (14, normalized)
    mid_pt = (high + low) / 2.0
    dm_eom = mid_pt.diff()
    box_eom = volume / (high - low).replace(0.0, np.nan)
    emv_raw = dm_eom / box_eom
    emv_smooth = emv_raw.rolling(14).mean()
    emv_scale = emv_smooth.abs().ewm(span=50, adjust=False).mean().replace(0.0, np.nan)
    out["eom_14"] = emv_smooth / emv_scale

    # ── Kalman-filtered variants ─────────────────────────────
    out["kf_ret_1"] = _kalman_smooth(out["ret_1"], R=1.0, Q=0.01)
    out["kf_ret_5"] = _kalman_smooth(out["ret_5"], R=1.0, Q=0.01)
    out["kf_ret_20"] = _kalman_smooth(out["ret_20"], R=1.0, Q=0.01)
    out["kf_dist_ema_50"] = _kalman_smooth(out["dist_ema_50"], R=1.0, Q=0.01)
    out["kf_rolling_dd_20"] = _kalman_smooth(out["rolling_dd_20"], R=1.0, Q=0.01)
    out["kf_volume_z_20"] = _kalman_smooth(out["volume_z_20"], R=1.0, Q=0.01)
    out["kf_vol_10"] = _kalman_smooth(out["vol_10"], R=1.0, Q=0.01)

    # Cleanup
    out.replace([np.inf, -np.inf], np.nan, inplace=True)

    return out