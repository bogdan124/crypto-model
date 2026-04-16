from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ChartType = Literal["line", "histogram"]
MetricType = Literal[
    "price",
    "normalized",
    "returns_pct",
    "log_price",
    "drawdown",
    "equity",
]


@dataclass
class ChartItem:
    df: pd.DataFrame
    label: str
    chart_type: ChartType
    column: str = "close"
    time_column: str = "timestamp"
    metric: MetricType = "price"
    initial_capital: float = 1000.0
    price_min: Optional[float] = None
    price_max: Optional[float] = None
    bins: int = 50
    weight_by_volume: bool = False


class Charting:
    def __init__(self) -> None:
        self.items: List[ChartItem] = []

    def add(
        self,
        df: pd.DataFrame,
        label: str,
        chart_type: ChartType = "line",
        column: str = "close",
        time_column: str = "timestamp",
        metric: MetricType = "price",
        initial_capital: float = 1000.0,
        price_min: Optional[float] = None,
        price_max: Optional[float] = None,
        bins: int = 50,
        weight_by_volume: bool = False,
    ) -> None:
        """
        Add a dataset to the internal chart queue.

        Parameters
        ----------
        df : pd.DataFrame
            Input dataframe.
        label : str
            Label used in legend.
        chart_type : "line" | "histogram"
            Type of chart to generate.
        column : str
            Price/value column to use.
        time_column : str
            Time column used for line charts.
        metric : str
            One of:
            - "price": raw values
            - "normalized": start at 100
            - "returns_pct": percentage return from first point
            - "log_price": log(price)
            - "drawdown": drawdown from running max, in %
            - "equity": equity curve based on initial_capital
        initial_capital : float
            Used only when metric="equity".
        price_min / price_max : float | None
            Optional filter on raw column values before transformation.
        bins : int
            Histogram bin count.
        weight_by_volume : bool
            If True, histogram bars are weighted by volume column.
        """
        if not isinstance(df, pd.DataFrame):
            raise TypeError("df must be a pandas DataFrame")

        if column not in df.columns:
            raise ValueError(f"Column '{column}' not found in DataFrame")

        if chart_type == "line" and time_column not in df.columns:
            raise ValueError(f"Time column '{time_column}' not found in DataFrame")

        if bins <= 0:
            raise ValueError("bins must be > 0")

        if initial_capital <= 0:
            raise ValueError("initial_capital must be > 0")

        filtered = df.copy()

        if price_min is not None:
            filtered = filtered[filtered[column] >= price_min]

        if price_max is not None:
            filtered = filtered[filtered[column] <= price_max]

        self.items.append(
            ChartItem(
                df=filtered,
                label=label,
                chart_type=chart_type,
                column=column,
                time_column=time_column,
                metric=metric,
                initial_capital=initial_capital,
                price_min=price_min,
                price_max=price_max,
                bins=bins,
                weight_by_volume=weight_by_volume,
            )
        )

    def clear(self) -> None:
        """Remove all queued chart items."""
        self.items = []

    def _transform_series(
        self,
        series: pd.Series,
        metric: MetricType,
        initial_capital: float,
    ) -> pd.Series:
        """
        Transform a price/value series into the requested metric.
        """
        s = pd.to_numeric(series, errors="coerce").dropna()

        if s.empty:
            return s

        if metric == "price":
            return s

        first = float(s.iloc[0])

        if metric == "normalized":
            if first == 0:
                raise ValueError("Cannot normalize a series starting at 0")
            return (s / first) * 100.0

        if metric == "returns_pct":
            if first == 0:
                raise ValueError("Cannot compute returns from a series starting at 0")
            return ((s / first) - 1.0) * 100.0

        if metric == "log_price":
            if (s <= 0).any():
                raise ValueError("log_price requires all values to be > 0")
            return np.log(s)

        if metric == "drawdown":
            running_max = s.cummax()
            return ((s / running_max) - 1.0) * 100.0

        if metric == "equity":
            if first == 0:
                raise ValueError("Cannot compute equity from a series starting at 0")
            return initial_capital * (s / first)

        raise ValueError(f"Unsupported metric: {metric}")

    def _metric_ylabel(self, metric: MetricType) -> str:
        if metric == "price":
            return "Price"
        if metric == "normalized":
            return "Normalized (start=100)"
        if metric == "returns_pct":
            return "Return %"
        if metric == "log_price":
            return "Log Price"
        if metric == "drawdown":
            return "Drawdown %"
        if metric == "equity":
            return "Equity"
        return "Value"

    def generate(
        self,
        title: str = "Chart",
        overlay: bool = True,
        alpha: float = 0.5,
        figsize: tuple[int, int] = (12, 6),
    ) -> None:
        """
        Generate a chart from all added datasets.

        Notes
        -----
        - All added items must have the same chart_type in one generate() call.
        - For line charts, multiple datasets are plotted together over time.
        - For histograms, multiple transformed datasets are plotted together.
        """
        if not self.items:
            print("No chart items added")
            return

        chart_types = {item.chart_type for item in self.items}
        if len(chart_types) > 1:
            raise ValueError(
                "All added items must have the same chart_type in one generate() call"
            )

        chart_type = next(iter(chart_types))
        plt.figure(figsize=figsize)

        if chart_type == "line":
            ylabel = "Value"

            for item in self.items:
                if item.df.empty:
                    print(f"Skipping '{item.label}' because it has no data")
                    continue

                df_sorted = item.df.sort_values(item.time_column).copy()

                transformed = self._transform_series(
                    df_sorted[item.column],
                    item.metric,
                    item.initial_capital,
                )

                if transformed.empty:
                    print(f"Skipping '{item.label}' because transformed series is empty")
                    continue

                # Align timestamps with transformed series index
                df_sorted = df_sorted.loc[transformed.index]

                plt.plot(
                    df_sorted[item.time_column],
                    transformed,
                    label=item.label,
                )

                ylabel = self._metric_ylabel(item.metric)

            plt.title(title)
            plt.xlabel("Time")
            plt.ylabel(ylabel)
            plt.legend()
            plt.grid(True)
            plt.tight_layout()
            plt.show()
            return

        if chart_type == "histogram":
            xlabel = "Value"

            for item in self.items:
                if item.df.empty:
                    print(f"Skipping '{item.label}' because it has no data")
                    continue

                transformed = self._transform_series(
                    item.df[item.column],
                    item.metric,
                    item.initial_capital,
                )

                if transformed.empty:
                    print(f"Skipping '{item.label}' because transformed series is empty")
                    continue

                weights = None
                if item.weight_by_volume:
                    if "volume" not in item.df.columns:
                        raise ValueError(
                            f"Dataset '{item.label}' requested volume weighting but has no 'volume' column"
                        )
                    weights = pd.to_numeric(
                        item.df.loc[transformed.index, "volume"],
                        errors="coerce",
                    ).fillna(0.0)

                plt.hist(
                    transformed,
                    bins=item.bins,
                    alpha=alpha if overlay else 1.0,
                    label=item.label,
                    weights=weights,
                )

                xlabel = self._metric_ylabel(item.metric)

            plt.title(title)
            plt.xlabel(xlabel)
            plt.ylabel("Frequency")
            plt.legend()
            plt.grid(True)
            plt.tight_layout()
            plt.show()
            return
