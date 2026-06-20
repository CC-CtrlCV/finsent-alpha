from __future__ import annotations

import numpy as np
import pandas as pd


def information_coefficient(
    dataset: pd.DataFrame,
    factor_cols: list[str],
    target_col: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    records: list[dict[str, object]] = []
    for date, group in dataset.groupby("date"):
        for factor in factor_cols:
            valid = group[[factor, target_col]].replace([np.inf, -np.inf], np.nan).dropna()
            if len(valid) < 5 or valid[factor].nunique() < 2 or valid[target_col].nunique() < 2:
                pearson = np.nan
                rank_ic = np.nan
            else:
                pearson = valid[factor].corr(valid[target_col], method="pearson")
                rank_ic = valid[factor].corr(valid[target_col], method="spearman")
            records.append(
                {
                    "date": date,
                    "factor": factor,
                    "ic": pearson,
                    "rank_ic": rank_ic,
                }
            )
    daily_ic = pd.DataFrame(records)
    summary_rows = []
    for factor, group in daily_ic.groupby("factor"):
        valid_ic = group["ic"].dropna()
        valid_rank = group["rank_ic"].dropna()
        summary_rows.append(
            {
                "factor": factor,
                "ic_mean": valid_ic.mean(),
                "ic_std": valid_ic.std(ddof=1),
                "icir": _safe_ratio(valid_ic.mean(), valid_ic.std(ddof=1)),
                "ic_positive_rate": (valid_ic > 0).mean() if len(valid_ic) else np.nan,
                "rank_ic_mean": valid_rank.mean(),
                "rank_ic_std": valid_rank.std(ddof=1),
                "rank_icir": _safe_ratio(valid_rank.mean(), valid_rank.std(ddof=1)),
                "rank_ic_positive_rate": (valid_rank > 0).mean() if len(valid_rank) else np.nan,
                "observations": len(valid_rank),
            }
        )
    summary = pd.DataFrame(summary_rows).sort_values("rank_ic_mean", ascending=False)
    return daily_ic, summary


def quantile_return_analysis(
    dataset: pd.DataFrame,
    factor_col: str,
    target_col: str,
    n_quantiles: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    records: list[dict[str, object]] = []
    for date, group in dataset.groupby("date"):
        valid = group[["ticker", factor_col, target_col]].replace([np.inf, -np.inf], np.nan).dropna()
        if len(valid) < n_quantiles or valid[factor_col].nunique() < n_quantiles:
            continue
        ranks = valid[factor_col].rank(method="first")
        valid = valid.assign(quantile=pd.qcut(ranks, n_quantiles, labels=False) + 1)
        daily = valid.groupby("quantile", observed=True)[target_col].mean()
        for quantile, value in daily.items():
            records.append({"date": date, "quantile": int(quantile), "return": value})

    details = pd.DataFrame(records)
    if details.empty:
        return details, pd.DataFrame()

    pivot = details.pivot(index="date", columns="quantile", values="return").sort_index()
    high = pivot[n_quantiles]
    low = pivot[1]
    long_short = high - low
    summary = pd.DataFrame(
        {
            "quantile": [*range(1, n_quantiles + 1), "Q_high_minus_Q_low"],
            "mean_return": [pivot[q].mean() for q in range(1, n_quantiles + 1)] + [long_short.mean()],
            "positive_rate": [(pivot[q] > 0).mean() for q in range(1, n_quantiles + 1)]
            + [(long_short > 0).mean()],
        }
    )
    return details, summary


def factor_decay_analysis(
    dataset: pd.DataFrame,
    factor_col: str,
    horizons: tuple[int, ...] = (1, 5),
    target_prefix: str = "future_excess_return",
) -> pd.DataFrame:
    rows = []
    for horizon in horizons:
        target = f"{target_prefix}_{horizon}d"
        if target not in dataset.columns:
            continue
        _, summary = information_coefficient(dataset, [factor_col], target)
        if summary.empty:
            continue
        row = summary.iloc[0].to_dict()
        row["horizon"] = horizon
        rows.append(row)
    return pd.DataFrame(rows)


def _safe_ratio(numerator: float, denominator: float) -> float:
    if pd.isna(denominator) or denominator == 0:
        return np.nan
    return numerator / denominator

