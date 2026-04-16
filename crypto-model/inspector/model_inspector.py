from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from fetcher.get_tokens import GetTokens
from models.core.featureset.featureset import build_features
from models.core.hmm import HMMConfig, HMMModel
from utils.backtest import (
    add_forward_return,
    backtest_from_states,
    build_position_map,
    rank_states_by_forward_return,
    regime_metrics,
    time_split,
)
from utils.config_parser import TokenModelSpec, load_model_config


@dataclass
class InspectorSettings:
    timeframe: str = "4h"
    start_date: str = "2023-01-01"
    end_date: str = "2026-01-01"
    cost_per_trade: float = 0.001
    holdout_train_end: str = "2025-07-01"
    holdout_test_start: str = "2025-07-01"
    holdout_test_end: str = "2026-01-01"
    n_permutations: int = 50
    hmm_n_states: int = 5
    hmm_n_iter: int = 300
    hmm_n_restarts: int = 10
    initial_capital: float = 1000.0
    bars_per_year: int = 6 * 365
    output_prefix: str = "fs4_variants"
    date_windows: dict[str, tuple[str, str]] = field(
        default_factory=lambda: {
            "full_3yr": ("2023-01-01", "2026-01-01"),
            "early_half": ("2023-01-01", "2024-07-01"),
            "late_half": ("2024-07-01", "2026-01-01"),
            "2024_only": ("2024-01-01", "2025-01-01"),
        }
    )
    split_ratios: dict[str, float] = field(
        default_factory=lambda: {"60_40": 0.6, "70_30": 0.7, "80_20": 0.8}
    )
    n_wf_folds: int = 4
    expanding_anchors: list[int] = field(default_factory=lambda: [40, 50, 60, 70])


@dataclass
class InspectionArtifacts:
    results_df: pd.DataFrame
    holdout_df: pd.DataFrame
    perm_df: pd.DataFrame
    scorecard_df: pd.DataFrame
    output_file: str | None = None


class ModelInspector:
    def __init__(
        self,
        token_models: dict[str, TokenModelSpec],
        feature_set_order: list[str],
        settings: InspectorSettings | None = None,
        fetcher: GetTokens | None = None,
        config_path: Path | None = None,
    ):
        self.token_models = token_models
        self.feature_set_order = feature_set_order
        self.settings = settings or InspectorSettings()
        self.fetcher = fetcher or GetTokens()
        self.config_path = config_path
        self.total_tests = 0
        self.test_counter = 0

    @classmethod
    def from_config(
        cls,
        config_path: str | Path,
        settings: InspectorSettings | None = None,
        fetcher: GetTokens | None = None,
    ) -> "ModelInspector":
        path = Path(config_path)
        token_models, feature_set_order = cls._load_model_plan(path)
        return cls(
            token_models=token_models,
            feature_set_order=feature_set_order,
            settings=settings,
            fetcher=fetcher,
            config_path=path,
        )

    @staticmethod
    def _load_model_plan(
        config_path: Path,
    ) -> tuple[dict[str, TokenModelSpec], list[str]]:
        plan = load_model_config(config_path)
        return plan.token_models, plan.feature_set_order

    def run(self) -> InspectionArtifacts:
        self.total_tests = self._compute_total_tests()
        self.test_counter = 0
        self._print_loaded_config()

        results: list[dict] = []
        holdout_results: list[dict] = []
        permutation_results: list[dict] = []

        for spec in self.token_models.values():
            self._run_token(spec, results, holdout_results, permutation_results)

        results_df = pd.DataFrame(results)
        holdout_df = pd.DataFrame(holdout_results)
        perm_df = pd.DataFrame(permutation_results)

        if results_df.empty:
            print("\nNo results.")
            return InspectionArtifacts(
                results_df=results_df,
                holdout_df=holdout_df,
                perm_df=perm_df,
                scorecard_df=pd.DataFrame(),
                output_file=None,
            )

        scorecard_df = self._build_scorecard(results_df)
        self._print_holdout(holdout_df)
        self._print_permutation(perm_df)
        self._print_trade_stats(results_df)
        self._print_final_ranking(scorecard_df, holdout_df, perm_df)
        self._print_overfit_verdict(results_df, holdout_df, perm_df)
        output_file = self._export_results(
            results_df=results_df,
            holdout_df=holdout_df,
            perm_df=perm_df,
            scorecard_df=scorecard_df,
        )

        return InspectionArtifacts(
            results_df=results_df,
            holdout_df=holdout_df,
            perm_df=perm_df,
            scorecard_df=scorecard_df,
            output_file=output_file,
        )

    def _compute_total_tests(self) -> int:
        tests_per_combo = (
            len(self.settings.date_windows) * len(self.settings.split_ratios)
            + (self.settings.n_wf_folds - 1)
            + len(self.settings.expanding_anchors)
            + 1
        )
        n_combos = sum(len(spec.covariances) for spec in self.token_models.values())
        return n_combos * tests_per_combo

    def _print_loaded_config(self) -> None:
        config_name = self.config_path.name if self.config_path else "<memory>"
        n_combos = sum(len(spec.covariances) for spec in self.token_models.values())
        tests_per_combo = (
            len(self.settings.date_windows) * len(self.settings.split_ratios)
            + (self.settings.n_wf_folds - 1)
            + len(self.settings.expanding_anchors)
            + 1
        )

        print(f"\n>>> Loaded config: {config_name}")
        for token_name, spec in self.token_models.items():
            covariances = ", ".join(spec.covariances)
            print(f"    {token_name}: {spec.feature_set} [{covariances}]")

        print(f"\n>>> TOTAL EXPECTED TESTS: {self.total_tests}")
        print(
            f"    ({len(self.token_models)} tokens x {n_combos} configured token/covariance combos x {tests_per_combo} tests)\n"
        )

    def _make_hmm_config(self, covariance_type: str) -> HMMConfig:
        return HMMConfig(
            n_states=self.settings.hmm_n_states,
            covariance_type=covariance_type,
            n_iter=self.settings.hmm_n_iter,
            n_restarts=self.settings.hmm_n_restarts,
        )

    def _run_token(
        self,
        spec: TokenModelSpec,
        results: list[dict],
        holdout_results: list[dict],
        permutation_results: list[dict],
    ) -> None:
        print(f"\n{'=' * 60}")
        print(f"  {spec.token}")
        print(f"{'=' * 60}")

        raw = self.fetcher.fetch_ohlcv_range(
            spec.token,
            self.settings.timeframe,
            self.settings.start_date,
            self.settings.end_date,
        )
        df_all = build_features(raw)
        df_all = add_forward_return(df_all, horizon=1)

        for covariance_type in spec.covariances:
            cfg = self._make_hmm_config(covariance_type)
            self._run_token_covariance(
                spec=spec,
                cfg=cfg,
                df_all=df_all,
                results=results,
                holdout_results=holdout_results,
                permutation_results=permutation_results,
            )

    def _run_token_covariance(
        self,
        spec: TokenModelSpec,
        cfg: HMMConfig,
        df_all: pd.DataFrame,
        results: list[dict],
        holdout_results: list[dict],
        permutation_results: list[dict],
    ) -> None:
        cfg_label = f"s{cfg.n_states}_{cfg.covariance_type}"

        for window_name, (window_start, window_end) in self.settings.date_windows.items():
            df_window = df_all[
                (df_all["timestamp"] >= window_start)
                & (df_all["timestamp"] < window_end)
            ].copy()
            df_window = df_window.dropna(subset=spec.features + ["fwd_ret_1"])

            for split_name, split_ratio in self.settings.split_ratios.items():
                if len(df_window) < max(cfg.min_rows * 2, 300):
                    continue
                train_df, test_df = time_split(df_window, train_ratio=split_ratio)
                out = self._run_case(
                    spec=spec,
                    cfg=cfg,
                    cfg_label=cfg_label,
                    train_df=train_df,
                    test_df=test_df,
                    test_type="window_split",
                    test_detail=f"{window_name}_{split_name}",
                )
                if out:
                    results.append(out[0])

        df_clean = df_all.dropna(subset=spec.features + ["fwd_ret_1"]).copy()
        fold_size = len(df_clean) // self.settings.n_wf_folds

        if fold_size >= cfg.min_rows:
            for fold_idx in range(1, self.settings.n_wf_folds):
                train_end = fold_idx * fold_size
                valid_end = min((fold_idx + 1) * fold_size, len(df_clean))
                out = self._run_case(
                    spec=spec,
                    cfg=cfg,
                    cfg_label=cfg_label,
                    train_df=df_clean.iloc[:train_end],
                    test_df=df_clean.iloc[train_end:valid_end],
                    test_type="walk_forward",
                    test_detail=f"fold_{fold_idx}_of_{self.settings.n_wf_folds}",
                )
                if out:
                    results.append(out[0])

        for anchor in self.settings.expanding_anchors:
            train_end = int(len(df_clean) * anchor / 100)
            valid_end = min(train_end + int(len(df_clean) * 0.20), len(df_clean))
            out = self._run_case(
                spec=spec,
                cfg=cfg,
                cfg_label=cfg_label,
                train_df=df_clean.iloc[:train_end],
                test_df=df_clean.iloc[train_end:valid_end],
                test_type="expanding",
                test_detail=f"train_{anchor}pct",
            )
            if out:
                results.append(out[0])

        holdout_train = df_all[
            df_all["timestamp"] < self.settings.holdout_train_end
        ].copy()
        holdout_test = df_all[
            (df_all["timestamp"] >= self.settings.holdout_test_start)
            & (df_all["timestamp"] < self.settings.holdout_test_end)
        ].copy()
        holdout_train = holdout_train.dropna(subset=spec.features + ["fwd_ret_1"])
        holdout_test = holdout_test.dropna(subset=spec.features + ["fwd_ret_1"])

        out = self._run_case(
            spec=spec,
            cfg=cfg,
            cfg_label=cfg_label,
            train_df=holdout_train,
            test_df=holdout_test,
            test_type="HOLDOUT",
            test_detail="2025H2_unseen",
        )
        if not out:
            return

        holdout_results.append(out[0])
        results.append(out[0])
        permutation_results.append(
            self._run_permutation_test(
                spec=spec,
                cfg=cfg,
                cfg_label=cfg_label,
                holdout_test=holdout_test,
                real_pmap=out[1],
                real_states=out[2],
                real_sharpe=out[0]["sharpe"],
            )
        )

    def _run_case(
        self,
        spec: TokenModelSpec,
        cfg: HMMConfig,
        cfg_label: str,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        test_type: str,
        test_detail: str,
    ) -> tuple[dict, dict, pd.Series] | None:
        self.test_counter += 1
        tag = f"[{self.test_counter:>4d}/{self.total_tests}]"

        try:
            if len(train_df) < cfg.min_rows or len(test_df) < 50:
                print(
                    f"  {tag} SKIP  | {test_type} | {test_detail} | {spec.feature_set} | too few rows"
                )
                return None

            model = HMMModel(cfg)
            model.fit(train_df, feature_columns=spec.features)

            train_score = model.score(train_df)
            test_score = model.score(test_df)
            train_states = model.predict_states(train_df)
            test_states = model.predict_states(test_df)
            train_metrics = regime_metrics(train_states)
            test_metrics = regime_metrics(test_states)

            ranked_states, _ = rank_states_by_forward_return(train_df, train_states, 1)
            position_map = build_position_map(ranked_states)

            backtest = backtest_from_states(
                test_df,
                test_states,
                position_map=position_map,
                initial_capital=self.settings.initial_capital,
                bars_per_year=self.settings.bars_per_year,
                cost_per_trade=self.settings.cost_per_trade,
            )

            row = {
                "token": spec.token,
                "feature_set": spec.feature_set,
                "features": ",".join(spec.features),
                "feature_count": len(spec.features),
                "n_states": cfg.n_states,
                "covariance_type": cfg.covariance_type,
                "test_type": test_type,
                "test_detail": test_detail,
                "train_rows": len(train_df),
                "test_rows": len(test_df),
                "train_score": train_score,
                "test_score": test_score,
                "score_gap": train_score - test_score,
                "train_switch_rate": train_metrics["switch_rate"],
                "test_switch_rate": test_metrics["switch_rate"],
                "equity_final": backtest["equity_final"],
                "total_return": backtest["total_return"],
                "cagr": backtest["cagr"],
                "max_drawdown": backtest["max_drawdown"],
                "sharpe": backtest["sharpe"],
                "n_trades": backtest["n_trades"],
                "bh_return": backtest["bh_return"],
                "bh_cagr": backtest["bh_cagr"],
                "excess_return": backtest["excess_return"],
            }

            print(
                f"  {tag} {test_type:15s} | {test_detail:22s} | {spec.feature_set:28s} | {cfg_label} "
                f"| Sharpe={backtest['sharpe']:.2f} | xsRet={backtest['excess_return']:+.2%} "
                f"| trades={backtest['n_trades']}"
            )
            return row, position_map, test_states
        except Exception as exc:
            print(
                f"  {tag} FAIL | {test_type} | {test_detail} | {spec.feature_set} | {cfg_label} | {exc}"
            )
            return None

    def _run_permutation_test(
        self,
        spec: TokenModelSpec,
        cfg: HMMConfig,
        cfg_label: str,
        holdout_test: pd.DataFrame,
        real_pmap: dict,
        real_states: pd.Series,
        real_sharpe: float,
    ) -> dict:
        rng = np.random.default_rng(42)
        random_sharpes = []

        for _ in range(self.settings.n_permutations):
            shuffled_states = real_states.copy()
            shuffled_states[:] = rng.permutation(shuffled_states.values)
            perm_bt = backtest_from_states(
                holdout_test,
                shuffled_states,
                position_map=real_pmap,
                initial_capital=self.settings.initial_capital,
                bars_per_year=self.settings.bars_per_year,
                cost_per_trade=self.settings.cost_per_trade,
            )
            random_sharpes.append(perm_bt["sharpe"])

        random_sharpes_np = np.array(random_sharpes)
        p_value = float((random_sharpes_np >= real_sharpe).mean())
        tag = f"[{self.test_counter:>4d}/{self.total_tests}]"

        print(
            f"  {tag} {'PERMUTATION':15s} | {'p-value':22s} | {spec.feature_set:28s} | {cfg_label} "
            f"| real={real_sharpe:.2f} vs random={random_sharpes_np.mean():.2f} "
            f"| p={p_value:.3f} {'***' if p_value < 0.05 else ''}"
        )

        return {
            "token": spec.token,
            "feature_set": spec.feature_set,
            "covariance_type": cfg.covariance_type,
            "real_sharpe": real_sharpe,
            "random_mean_sharpe": float(random_sharpes_np.mean()),
            "random_std_sharpe": float(random_sharpes_np.std()),
            "random_max_sharpe": float(random_sharpes_np.max()),
            "p_value": p_value,
            "significant": p_value < 0.05,
        }

    def _build_scorecard(self, results_df: pd.DataFrame) -> pd.DataFrame:
        print("\n" + "=" * 70)
        print("  SCORECARD (with 0.1% transaction costs)")
        print("=" * 70)

        rows = []
        for feature_set in self.feature_set_order:
            subset = results_df[results_df["feature_set"] == feature_set]
            if subset.empty:
                continue

            pct_sharpe_pos = (subset["sharpe"] > 0).mean() * 100
            pct_sharpe_gt_05 = (subset["sharpe"] > 0.5).mean() * 100
            pct_cagr_pos = (subset["cagr"] > 0).mean() * 100
            med_sharpe = subset["sharpe"].median()
            worst_sharpe = subset["sharpe"].min()
            best_sharpe = subset["sharpe"].max()
            std_sharpe = subset["sharpe"].std()
            med_cagr = subset["cagr"].median()
            worst_mdd = subset["max_drawdown"].min()
            med_mdd = subset["max_drawdown"].median()
            pct_beats_bh = (subset["excess_return"] > 0).mean() * 100
            med_excess = subset["excess_return"].median()

            bp = (
                0.30 * pct_sharpe_pos / 100
                + 0.20 * pct_sharpe_gt_05 / 100
                + 0.20 * max(0, med_sharpe) / 2.0
                + 0.15 * pct_cagr_pos / 100
                + 0.15 * (1 - min(std_sharpe, 2) / 2)
            )

            rows.append(
                {
                    "feature_set": feature_set,
                    "n_tests": len(subset),
                    "pct_sharpe_pos": pct_sharpe_pos,
                    "pct_sharpe_gt_05": pct_sharpe_gt_05,
                    "pct_cagr_pos": pct_cagr_pos,
                    "med_sharpe": med_sharpe,
                    "worst_sharpe": worst_sharpe,
                    "best_sharpe": best_sharpe,
                    "std_sharpe": std_sharpe,
                    "med_cagr": med_cagr,
                    "worst_mdd": worst_mdd,
                    "med_mdd": med_mdd,
                    "pct_beats_bh": pct_beats_bh,
                    "med_excess_ret": med_excess,
                    "bulletproof_score": bp,
                }
            )

            print(f"\n  {feature_set} ({len(subset)} tests) - BP: {bp:.3f}")
            print(
                f"    Sharpe : med={med_sharpe:.2f}  worst={worst_sharpe:.2f}  best={best_sharpe:.2f}  std={std_sharpe:.2f}"
            )
            print(
                f"    Sharpe>0: {pct_sharpe_pos:.0f}%  |  Sharpe>0.5: {pct_sharpe_gt_05:.0f}%"
            )
            print(f"    CAGR>0 : {pct_cagr_pos:.0f}%  |  median CAGR: {med_cagr:.2%}")
            print(f"    MDD    : median={med_mdd:.2%}  worst={worst_mdd:.2%}")
            print(
                f"    BEATS BUY-HOLD: {pct_beats_bh:.0f}% of tests  |  median excess: {med_excess:.2%}"
            )

        return pd.DataFrame(rows).sort_values("bulletproof_score", ascending=False)

    def _print_holdout(self, holdout_df: pd.DataFrame) -> None:
        print("\n" + "=" * 70)
        print("  TRUE HOLD-OUT: 2025-H2 (never seen during feature selection)")
        print("=" * 70)

        if holdout_df.empty:
            print("  No hold-out results.")
            return

        for feature_set in self.feature_set_order:
            subset = holdout_df[holdout_df["feature_set"] == feature_set]
            if subset.empty:
                continue
            for _, row in subset.iterrows():
                beats = "YES" if row["excess_return"] > 0 else "NO"
                print(
                    f"  {feature_set:28s} | {row['covariance_type']:4s} | {row['token']:4s} "
                    f"| Sharpe={row['sharpe']:.2f} | CAGR={row['cagr']:.2%} "
                    f"| MDD={row['max_drawdown']:.2%} | trades={row['n_trades']} "
                    f"| vs BH: {row['excess_return']:+.2%} ({beats})"
                )

        print("\n  --- Hold-out summary ---")
        summary = holdout_df.groupby("feature_set").agg(
            med_sharpe=("sharpe", "median"),
            pct_positive=("sharpe", lambda x: (x > 0).mean() * 100),
            med_excess=("excess_return", "median"),
            pct_beats_bh=("excess_return", lambda x: (x > 0).mean() * 100),
            worst_mdd=("max_drawdown", "min"),
        )
        summary = summary.reindex(
            [fs for fs in self.feature_set_order if fs in summary.index]
        )
        print(summary.round(3).to_string())

    def _print_permutation(self, perm_df: pd.DataFrame) -> None:
        print("\n" + "=" * 70)
        print("  PERMUTATION TEST (is signal real or random?)")
        print(
            f"  {self.settings.n_permutations} random shuffles per test. p < 0.05 = real signal."
        )
        print("=" * 70)

        if perm_df.empty:
            print("  No permutation results.")
            return

        for _, row in perm_df.iterrows():
            sig = "REAL ***" if row["significant"] else "NOT SIG"
            print(
                f"  {row['feature_set']:28s} | {row['covariance_type']:4s} | {row['token']:4s} "
                f"| real={row['real_sharpe']:.2f}  random={row['random_mean_sharpe']:.2f} "
                f"(+/-{row['random_std_sharpe']:.2f})  p={row['p_value']:.3f}  {sig}"
            )

        print("\n  --- Permutation summary ---")
        summary = perm_df.groupby("feature_set").agg(
            n_tests=("significant", "count"),
            n_significant=("significant", "sum"),
            pct_significant=("significant", "mean"),
            med_p_value=("p_value", "median"),
        )
        summary["pct_significant"] = summary["pct_significant"] * 100
        summary = summary.reindex(
            [fs for fs in self.feature_set_order if fs in summary.index]
        )
        print(summary.round(3).to_string())

    def _print_trade_stats(self, results_df: pd.DataFrame) -> None:
        print("\n" + "=" * 70)
        print("  TRADE FREQUENCY & COST IMPACT")
        print("=" * 70)

        trade_stats = results_df.groupby("feature_set").agg(
            med_trades=("n_trades", "median"),
            med_sharpe=("sharpe", "median"),
            med_excess=("excess_return", "median"),
        )
        trade_stats = trade_stats.reindex(
            [fs for fs in self.feature_set_order if fs in trade_stats.index]
        )
        print(trade_stats.round(2).to_string())

    def _print_final_ranking(
        self,
        scorecard_df: pd.DataFrame,
        holdout_df: pd.DataFrame,
        perm_df: pd.DataFrame,
    ) -> None:
        print("\n" + "=" * 70)
        print("  FINAL RANKING (with costs + hold-out + permutation)")
        print("=" * 70)

        baseline_feature_set = (
            "FS4"
            if "FS4" in scorecard_df["feature_set"].values
            else self.feature_set_order[0]
        )
        baseline_bp = scorecard_df.loc[
            scorecard_df["feature_set"] == baseline_feature_set,
            "bulletproof_score",
        ]
        baseline_bp_val = baseline_bp.values[0] if len(baseline_bp) > 0 else 0.0
        print(f"  Baseline feature set: {baseline_feature_set}")

        for _, row in scorecard_df.iterrows():
            feature_set = row["feature_set"]
            delta = row["bulletproof_score"] - baseline_bp_val
            sign = "+" if delta >= 0 else ""

            holdout_subset = holdout_df[holdout_df["feature_set"] == feature_set]
            holdout_sharpe = (
                holdout_subset["sharpe"].median()
                if not holdout_subset.empty
                else float("nan")
            )
            holdout_beats = (
                (holdout_subset["excess_return"] > 0).mean() * 100
                if not holdout_subset.empty
                else 0
            )

            perm_subset = perm_df[perm_df["feature_set"] == feature_set]
            perm_pct = (
                perm_subset["significant"].mean() * 100 if not perm_subset.empty else 0
            )

            print(
                f"  {feature_set:28s}  bp={row['bulletproof_score']:.3f} ({sign}{delta:.3f})  "
                f"med_sharpe={row['med_sharpe']:.2f}  "
                f"holdout_sharpe={holdout_sharpe:.2f}  beats_bh={holdout_beats:.0f}%  "
                f"perm_sig={perm_pct:.0f}%"
            )

    def _print_overfit_verdict(
        self,
        results_df: pd.DataFrame,
        holdout_df: pd.DataFrame,
        perm_df: pd.DataFrame,
    ) -> None:
        print("\n" + "=" * 70)
        print("  OVERFIT VERDICT")
        print("=" * 70)

        for feature_set in self.feature_set_order:
            checks = []

            holdout_subset = holdout_df[holdout_df["feature_set"] == feature_set]
            if not holdout_subset.empty:
                holdout_med = holdout_subset["sharpe"].median()
                checks.append(("holdout Sharpe>0", holdout_med > 0))
                checks.append(
                    (
                        "holdout beats BH",
                        (holdout_subset["excess_return"] > 0).mean() > 0.5,
                    )
                )

            perm_subset = perm_df[perm_df["feature_set"] == feature_set]
            if not perm_subset.empty:
                checks.append(("perm sig >50%", perm_subset["significant"].mean() > 0.5))

            result_subset = results_df[results_df["feature_set"] == feature_set]
            if not result_subset.empty:
                checks.append(
                    (
                        "Sharpe>0 in >70% tests",
                        (result_subset["sharpe"] > 0).mean() > 0.7,
                    )
                )
                checks.append(
                    (
                        "beats BH in >50% tests",
                        (result_subset["excess_return"] > 0).mean() > 0.5,
                    )
                )

            passed = sum(1 for _, value in checks if value)
            total = len(checks)
            verdict = (
                "LIKELY REAL"
                if passed >= 4
                else "MAYBE OVERFIT"
                if passed >= 2
                else "PROBABLY OVERFIT"
            )
            check_str = "  ".join(
                f"{'PASS' if value else 'FAIL'}:{name}" for name, value in checks
            )
            print(f"\n  {feature_set}: {verdict} ({passed}/{total} checks)")
            print(f"    {check_str}")

    def _export_results(
        self,
        results_df: pd.DataFrame,
        holdout_df: pd.DataFrame,
        perm_df: pd.DataFrame,
        scorecard_df: pd.DataFrame,
    ) -> str:
        output_file = (
            f"{self.settings.output_prefix}_{datetime.now():%Y%m%d_%H%M%S}.xlsx"
        )

        display_cols = [
            "token",
            "feature_set",
            "features",
            "feature_count",
            "n_states",
            "covariance_type",
            "test_type",
            "test_detail",
            "train_rows",
            "test_rows",
            "train_score",
            "test_score",
            "score_gap",
            "train_switch_rate",
            "test_switch_rate",
            "equity_final",
            "total_return",
            "cagr",
            "max_drawdown",
            "sharpe",
            "n_trades",
            "bh_return",
            "bh_cagr",
            "excess_return",
        ]

        sharpe_by_token = results_df.pivot_table(
            values="sharpe",
            index="feature_set",
            columns="token",
            aggfunc="median",
        )

        with pd.ExcelWriter(output_file, engine="xlsxwriter") as writer:
            results_df[display_cols].to_excel(
                writer,
                sheet_name="all_results",
                index=False,
            )
            scorecard_df.to_excel(writer, sheet_name="scorecard", index=False)

            if not holdout_df.empty:
                holdout_df.to_excel(writer, sheet_name="holdout", index=False)
            if not perm_df.empty:
                perm_df.to_excel(writer, sheet_name="permutation", index=False)

            sharpe_by_token.to_excel(writer, sheet_name="sharpe_by_token")

            workbook = writer.book
            header_format = workbook.add_format(
                {"bold": True, "bg_color": "#D9EAF7", "border": 1}
            )

            for sheet_name, df_sheet in [
                ("all_results", results_df[display_cols]),
                ("scorecard", scorecard_df),
            ]:
                worksheet = writer.sheets[sheet_name]
                for col_idx, column in enumerate(df_sheet.columns):
                    worksheet.write(0, col_idx, column, header_format)
                    max_len = max(
                        len(str(column)),
                        df_sheet[column].astype(str).map(len).max(),
                    )
                    worksheet.set_column(col_idx, col_idx, min(max_len + 2, 40))

        print(f"\nSaved: {output_file}")
        return output_file
