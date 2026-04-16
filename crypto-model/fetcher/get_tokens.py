from __future__ import annotations

from dataclasses import dataclass, field
import datetime
from time import timezone
from typing import Any, Dict, List, Optional
import pandas as pd
import time
from datetime import datetime, timezone

import ccxt


@dataclass
class GetTokens:
    exchange_id: str = "binance"
    quote: str = "USDT"
    default_timeframe: str = "1d"
    enable_rate_limit: bool = True
    exchange: Any = field(init=False)

    def __post_init__(self) -> None:
        exchange_class = getattr(ccxt, self.exchange_id)
        self.exchange = exchange_class({
            "enableRateLimit": self.enable_rate_limit,
        })
        self.exchange.load_markets()

    def build_symbol(self, base_token: str) -> str:
        return f"{base_token.upper()}/{self.quote.upper()}"

    def get_symbols(self, tokens: List[str]) -> List[str]:
        return [self.build_symbol(token) for token in tokens]

    def fetch_ohlcv_for_symbol(
        self,
        symbol: str,
        timeframe: Optional[str] = None,
        limit: int = 100,
    ) -> List[List[Any]]:
        tf = timeframe or self.default_timeframe
        return self.exchange.fetch_ohlcv(symbol, timeframe=tf, limit=limit)

    def fetch_ohlcv_for_tokens(
        self,
        tokens: List[str],
        timeframe: Optional[str] = None,
        limit: int = 100,
    ) -> Dict[str, List[List[Any]]]:
        results: Dict[str, List[List[Any]]] = {}

        for token in tokens:
            symbol = self.build_symbol(token)
            try:
                results[symbol] = self.fetch_ohlcv_for_symbol(
                    symbol=symbol,
                    timeframe=timeframe,
                    limit=limit,
                )
            except Exception as exc:
                print(f"Failed to fetch {symbol}: {exc}")
                results[symbol] = []

        return results

    def fetch_tickers_for_tokens(self, tokens: List[str]) -> Dict[str, Dict[str, Any]]:
        results: Dict[str, Dict[str, Any]] = {}

        for token in tokens:
            symbol = self.build_symbol(token)
            try:
                results[symbol] = self.exchange.fetch_ticker(symbol)
            except Exception as exc:
                print(f"Failed to fetch ticker for {symbol}: {exc}")
                results[symbol] = {}

        return results
    
    def build_symbol(self, token: str) -> str:
        return f"{token.upper()}/{self.quote}"

    def to_milliseconds(self, date_str: str) -> int:
        dt = datetime.fromisoformat(date_str).replace(tzinfo=timezone.utc)
        return int(dt.timestamp() * 1000)

    def fetch_ohlcv_range(
        self,
        token: str,
        timeframe: str,
        start_date: str,
        end_date: str,
        limit_per_call: int = 1000,
    ) -> pd.DataFrame:

        symbol = self.build_symbol(token)

        since = self.to_milliseconds(start_date)
        end_ts = self.to_milliseconds(end_date)

        all_data = []

        while since < end_ts:
            try:
                candles = self.exchange.fetch_ohlcv(
                    symbol,
                    timeframe=timeframe,
                    since=since,
                    limit=limit_per_call,
                )
            except Exception as e:
                print(f"Error fetching {symbol}: {e}")
                break

            if not candles:
                break

            all_data.extend(candles)

            # move forward
            last_ts = candles[-1][0]
            since = last_ts + 1

            # avoid rate limits
            time.sleep(self.exchange.rateLimit / 1000)

            # safety stop
            if last_ts >= end_ts:
                break

        df = pd.DataFrame(
            all_data,
            columns=["timestamp", "open", "high", "low", "close", "volume"],
        )

        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)

        # filter exact range
        df = df[(df["timestamp"] >= start_date) & (df["timestamp"] <= end_date)]

        df["symbol"] = symbol

        return df