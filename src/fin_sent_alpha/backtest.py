from __future__ import annotations

import numpy as np
import pandas as pd


def run_long_short_backtest(
    dataset: pd.DataFrame,
    score_col: str,
    return_col: str = "future_return_1d",
    top_quantile: float = 0.2,
    transaction_cost_bps: float = 10.0,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Run a daily rebalanced equal-weight long-short quantile strategy."""
    data = dataset[["date", "ticker", score_col, return_col]].replace([np.inf, -np.inf], np.nan).dropna()
    weights_by_date: dict[pd.Timestamp, pd.Series] = {}
    returns = []
    previous_weights = pd.Series(dtype=float)
    cost_rate = transaction_cost_bps / 10_000.0

    for date, group in data.groupby("date"):
        if len(group) < 5 or group[score_col].nunique() < 2:
            continue
        n_select = max(1, int(np.floor(len(group) * top_quantile)))
        ranked = group.sort_values(score_col)
        short = ranked.head(n_select)
        long = ranked.tail(n_select)
        weights = pd.Series(0.0, index=group["ticker"].values)
        weights.loc[long["ticker"].values] = 1.0 / n_select
        weights.loc[short["ticker"].values] = -1.0 / n_select
        weights = weights.groupby(level=0).sum()

        aligned_returns = group.set_index("ticker")[return_col]
        gross_return = float((weights * aligned_returns.reindex(weights.index)).sum())
        turnover = _turnover(previous_weights, weights)
        net_return = gross_return - turnover * cost_rate
        returns.append(
            {
                "date": date,
                "gross_return": gross_return,
                "turnover": turnover,
                "cost": turnover * cost_rate,
                "net_return": net_return,
            }
        )
        weights_by_date[pd.Timestamp(date)] = weights
        previous_weights = weights

    curve = pd.DataFrame(returns).sort_values("date").reset_index(drop=True)
    if curve.empty:
        return curve, {}
    curve["equity"] = (1.0 + curve["net_return"]).cumprod()
    curve["drawdown"] = curve["equity"] / curve["equity"].cummax() - 1.0
    metrics = performance_metrics(curve["net_return"])
    metrics["avg_turnover"] = curve["turnover"].mean()
    metrics["total_cost"] = curve["cost"].sum()
    return curve, metrics


def run_long_only_top_backtest(
    dataset: pd.DataFrame,
    score_col: str,
    return_col: str = "future_return_1d",
    benchmark_col: str = "future_market_return_1d",
    top_quantile: float = 0.2,
    transaction_cost_bps: float = 10.0,
) -> tuple[pd.DataFrame, dict[str, float]]:
    data = dataset[["date", "ticker", score_col, return_col, benchmark_col]].replace([np.inf, -np.inf], np.nan).dropna()
    previous_weights = pd.Series(dtype=float)
    rows = []
    cost_rate = transaction_cost_bps / 10_000.0
    for date, group in data.groupby("date"):
        if len(group) < 5 or group[score_col].nunique() < 2:
            continue
        n_select = max(1, int(np.floor(len(group) * top_quantile)))
        long = group.sort_values(score_col).tail(n_select)
        weights = pd.Series(1.0 / n_select, index=long["ticker"].values)
        aligned_returns = long.set_index("ticker")[return_col]
        gross_return = float((weights * aligned_returns.reindex(weights.index)).sum())
        turnover = _turnover(previous_weights, weights)
        net_return = gross_return - turnover * cost_rate
        benchmark_return = float(group[benchmark_col].mean())
        rows.append(
            {
                "date": date,
                "gross_return": gross_return,
                "benchmark_return": benchmark_return,
                "excess_return": net_return - benchmark_return,
                "turnover": turnover,
                "cost": turnover * cost_rate,
                "net_return": net_return,
            }
        )
        previous_weights = weights
    curve = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    if curve.empty:
        return curve, {}
    curve["equity"] = (1.0 + curve["net_return"]).cumprod()
    curve["benchmark_equity"] = (1.0 + curve["benchmark_return"]).cumprod()
    curve["excess_equity"] = (1.0 + curve["excess_return"]).cumprod()
    curve["drawdown"] = curve["equity"] / curve["equity"].cummax() - 1.0
    metrics = performance_metrics(curve["net_return"])
    metrics["excess_annual_return"] = annualized_return(curve["excess_return"])
    metrics["information_ratio"] = annualized_return(curve["excess_return"]) / annualized_volatility(curve["excess_return"])
    metrics["avg_turnover"] = curve["turnover"].mean()
    return curve, metrics


def performance_metrics(returns: pd.Series, periods_per_year: int = 252) -> dict[str, float]:
    returns = returns.dropna()
    if returns.empty:
        return {}
    equity = (1.0 + returns).cumprod()
    drawdown = equity / equity.cummax() - 1.0
    ann_return = annualized_return(returns, periods_per_year)
    ann_vol = annualized_volatility(returns, periods_per_year)
    return {
        "total_return": equity.iloc[-1] - 1.0,
        "annual_return": ann_return,
        "annual_volatility": ann_vol,
        "sharpe": ann_return / ann_vol if ann_vol else np.nan,
        "max_drawdown": drawdown.min(),
        "win_rate": (returns > 0).mean(),
        "daily_mean": returns.mean(),
    }


def annualized_return(returns: pd.Series, periods_per_year: int = 252) -> float:
    returns = returns.dropna()
    if returns.empty:
        return np.nan
    total = (1.0 + returns).prod()
    return total ** (periods_per_year / len(returns)) - 1.0


def annualized_volatility(returns: pd.Series, periods_per_year: int = 252) -> float:
    returns = returns.dropna()
    if len(returns) < 2:
        return np.nan
    return returns.std(ddof=1) * np.sqrt(periods_per_year)


def _turnover(previous_weights: pd.Series, current_weights: pd.Series) -> float:
    combined_index = previous_weights.index.union(current_weights.index)
    prev = previous_weights.reindex(combined_index).fillna(0.0)
    curr = current_weights.reindex(combined_index).fillna(0.0)
    return float((curr - prev).abs().sum() / 2.0)

