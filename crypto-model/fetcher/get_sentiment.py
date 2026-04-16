from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import time
import requests
import ccxt
import pandas as pd


@dataclass
class GetSentimentAndTokens:
    exchange_id: str = "binance"
    quote: str = "USDT"
    default_timeframe: str = "1d"
    timeout: int = 15
    enable_rate_limit: bool = True
    exchange: Any = field(init=False)

    FEAR_GREED_URL: str = "https://api.alternative.me/fng/"

    def __post_init__(self) -> None:
        exchange_class = getattr(ccxt, self.exchange_id)
        self.exchange = exchange_class({
            "enableRateLimit": self.enable_rate_limit,
            "timeout": self.timeout * 1000,
        })
        self.exchange.load_markets()

    def build_symbol(self, base_token: str) -> str:
        return f"{base_token.upper()}/{self.quote.upper()}"

    def get_symbols(self, tokens: List[str]) -> List[str]:
        return [self.build_symbol(token) for token in tokens]

    def fetch_ohlcv(
        self,
        token: str,
        timeframe: Optional[str] = None,
        limit: int = 200,
    ) -> pd.DataFrame:
        symbol = self.build_symbol(token)
        tf = timeframe or self.default_timeframe

        rows = self.exchange.fetch_ohlcv(symbol, timeframe=tf, limit=limit)
        df = pd.DataFrame(
            rows,
            columns=["timestamp", "open", "high", "low", "close", "volume"],
        )
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        df["symbol"] = symbol
        return df

    def fetch_many_ohlcv(
        self,
        tokens: List[str],
        timeframe: Optional[str] = None,
        limit: int = 200,
        sleep_seconds: float = 0.2,
    ) -> Dict[str, pd.DataFrame]:
        result: Dict[str, pd.DataFrame] = {}

        for token in tokens:
            symbol = self.build_symbol(token)
            try:
                result[symbol] = self.fetch_ohlcv(token, timeframe=timeframe, limit=limit)
            except Exception as exc:
                print(f"Failed to fetch OHLCV for {symbol}: {exc}")
                result[symbol] = pd.DataFrame()

            time.sleep(sleep_seconds)

        return result

    def fetch_fear_greed(self, limit: int = 30) -> pd.DataFrame:
        params = {
            "limit": str(limit),
            "format": "json",
        }

        response = requests.get(self.FEAR_GREED_URL, params=params, timeout=self.timeout)
        response.raise_for_status()

        payload = response.json()
        data = payload.get("data", [])

        df = pd.DataFrame(data)
        if df.empty:
            return df

        df["value"] = pd.to_numeric(df["value"], errors="coerce")
        df["timestamp"] = pd.to_datetime(
            pd.to_numeric(df["timestamp"], errors="coerce"),
            unit="s",
            utc=True,
        )
        df = df.rename(columns={"value_classification": "classification"})
        df = df.sort_values("timestamp").reset_index(drop=True)
        return df

    @staticmethod
    def map_score_to_regime(score: float) -> str:
        if score <= 20:
            return "panic_bear"
        if score <= 40:
            return "bearish"
        if score <= 60:
            return "neutral"
        if score <= 80:
            return "bullish"
        return "euphoric_bull"

    def latest_sentiment(self) -> Dict[str, Any]:
        df = self.fetch_fear_greed(limit=1)
        if df.empty:
            raise ValueError("No sentiment data returned from Fear & Greed API.")

        row = df.iloc[0]
        score = float(row["value"])

        return {
            "timestamp": row["timestamp"],
            "score": score,
            "classification": row.get("classification"),
            "regime": self.map_score_to_regime(score),
        }

    def sentiment_with_trend(self, lookback: int = 7) -> Dict[str, Any]:
        df = self.fetch_fear_greed(limit=max(lookback, 2))
        if df.empty:
            raise ValueError("No sentiment history returned from Fear & Greed API.")

        latest = df.iloc[-1]
        latest_score = float(latest["value"])

        recent = df.tail(lookback)
        avg_score = float(recent["value"].mean())
        delta = latest_score - float(recent.iloc[0]["value"])

        if delta > 8:
            trend = "improving_fast"
        elif delta > 2:
            trend = "improving"
        elif delta < -8:
            trend = "deteriorating_fast"
        elif delta < -2:
            trend = "deteriorating"
        else:
            trend = "flat"

        return {
            "timestamp": latest["timestamp"],
            "score": latest_score,
            "classification": latest.get("classification"),
            "regime": self.map_score_to_regime(latest_score),
            "lookback_avg": round(avg_score, 2),
            "delta_vs_start": round(delta, 2),
            "trend": trend,
        }

    def token_snapshot_with_market_sentiment(
        self,
        tokens: List[str],
        timeframe: Optional[str] = None,
        limit: int = 50,
    ) -> Dict[str, Any]:
        sentiment = self.sentiment_with_trend()
        market_data = self.fetch_many_ohlcv(tokens, timeframe=timeframe, limit=limit)

        snapshots: Dict[str, Any] = {}
        for symbol, df in market_data.items():
            if df.empty:
                snapshots[symbol] = {
                    "error": "No market data",
                    "market_sentiment_regime": sentiment["regime"],
                    "market_sentiment_score": sentiment["score"],
                }
                continue

            last_close = float(df["close"].iloc[-1])
            ret_1 = (
                float(df["close"].iloc[-1] / df["close"].iloc[-2] - 1.0)
                if len(df) >= 2
                else None
            )
            ret_7 = (
                float(df["close"].iloc[-1] / df["close"].iloc[-8] - 1.0)
                if len(df) >= 8
                else None
            )

            snapshots[symbol] = {
                "last_close": last_close,
                "ret_1_bar": ret_1,
                "ret_7_bar": ret_7,
                "market_sentiment_regime": sentiment["regime"],
                "market_sentiment_score": sentiment["score"],
                "market_sentiment_trend": sentiment["trend"],
            }

        return {
            "sentiment": sentiment,
            "tokens": snapshots,
        }