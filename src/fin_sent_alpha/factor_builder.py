from __future__ import annotations

import numpy as np
import pandas as pd


BASE_SENTIMENT_COLUMNS = [
    "news_count",
    "sentiment_mean",
    "sentiment_sum",
    "sentiment_std",
    "sentiment_min",
    "sentiment_max",
    "positive_ratio",
    "negative_ratio",
    "neutral_ratio",
    "negative_shock",
    "positive_shock",
    "high_confidence_negative_count",
]

TECHNICAL_FACTOR_COLUMNS = [
    "ret_1d",
    "momentum_5d",
    "momentum_20d",
    "volatility_5d",
    "volatility_20d",
    "volume_zscore_20d",
    "ma_gap_5d",
    "ma_gap_20d",
    "high_low_range",
    "market_ret_1d",
]

SENTIMENT_MODEL_COLUMNS = [
    "sentiment_mean",
    "sentiment_sum",
    "sentiment_std",
    "positive_ratio",
    "negative_ratio",
    "news_count",
    "sentiment_momentum_5d",
    "negative_shock_5d",
    "attention_5d",
    "sentiment_alpha",
]


def build_sentiment_factors(news_sentiment: pd.DataFrame) -> pd.DataFrame:
    news = news_sentiment.copy()
    if news.empty:
        return pd.DataFrame(columns=["ticker", "date", *BASE_SENTIMENT_COLUMNS])
    required = {"ticker", "trade_date", "sentiment_score", "sentiment_label"}
    missing = required - set(news.columns)
    if missing:
        raise ValueError(f"Sentiment news file is missing columns: {sorted(missing)}")

    news["date"] = pd.to_datetime(news["trade_date"]).dt.normalize()
    news["negative_item"] = news["sentiment_score"] < -0.55
    news["positive_item"] = news["sentiment_score"] > 0.55
    if "negative_prob" not in news.columns:
        news["negative_prob"] = np.nan
    news["high_conf_negative_item"] = news["negative_prob"] >= 0.75

    group_cols = ["ticker", "date"]
    grouped = news.groupby(group_cols, observed=True)
    factors = grouped.agg(
        news_count=("sentiment_score", "size"),
        sentiment_mean=("sentiment_score", "mean"),
        sentiment_sum=("sentiment_score", "sum"),
        sentiment_std=("sentiment_score", "std"),
        sentiment_min=("sentiment_score", "min"),
        sentiment_max=("sentiment_score", "max"),
        negative_shock=("negative_item", "max"),
        positive_shock=("positive_item", "max"),
        high_confidence_negative_count=("high_conf_negative_item", "sum"),
    ).reset_index()

    label_ratios = (
        pd.crosstab(
            index=[news["ticker"], news["date"]],
            columns=news["sentiment_label"],
            normalize="index",
        )
        .rename_axis(index=["ticker", "date"])
        .reset_index()
    )
    for label in ["positive", "negative", "neutral"]:
        if label not in label_ratios.columns:
            label_ratios[label] = 0.0
    label_ratios = label_ratios.rename(
        columns={
            "positive": "positive_ratio",
            "negative": "negative_ratio",
            "neutral": "neutral_ratio",
        }
    )
    factors = factors.merge(
        label_ratios[["ticker", "date", "positive_ratio", "negative_ratio", "neutral_ratio"]],
        on=["ticker", "date"],
        how="left",
    )
    factors["sentiment_std"] = factors["sentiment_std"].fillna(0.0)
    factors["negative_shock"] = factors["negative_shock"].astype(float)
    factors["positive_shock"] = factors["positive_shock"].astype(float)
    return factors.sort_values(["ticker", "date"]).reset_index(drop=True)


def build_technical_factors(
    prices: pd.DataFrame,
    market_ticker: str,
    horizons: tuple[int, ...] = (1, 5),
) -> pd.DataFrame:
    frame = prices.copy()
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
    frame["ticker"] = frame["ticker"].astype(str).str.upper().str.strip()
    frame = frame.sort_values(["ticker", "date"]).reset_index(drop=True)
    grouped = frame.groupby("ticker", group_keys=False)

    frame["ret_1d"] = grouped["adj_close"].pct_change()
    frame["momentum_5d"] = grouped["adj_close"].pct_change(5)
    frame["momentum_20d"] = grouped["adj_close"].pct_change(20)
    frame["volatility_5d"] = grouped["ret_1d"].transform(lambda s: s.rolling(5, min_periods=3).std())
    frame["volatility_20d"] = grouped["ret_1d"].transform(lambda s: s.rolling(20, min_periods=10).std())
    frame["ma_gap_5d"] = grouped["adj_close"].transform(lambda s: s / s.rolling(5, min_periods=3).mean() - 1.0)
    frame["ma_gap_20d"] = grouped["adj_close"].transform(lambda s: s / s.rolling(20, min_periods=10).mean() - 1.0)
    frame["high_low_range"] = frame["high"] / frame["low"] - 1.0

    volume_mean = grouped["volume"].transform(lambda s: s.rolling(20, min_periods=10).mean())
    volume_std = grouped["volume"].transform(lambda s: s.rolling(20, min_periods=10).std())
    frame["volume_zscore_20d"] = (frame["volume"] - volume_mean) / volume_std.replace(0.0, np.nan)

    for horizon in horizons:
        frame[f"future_return_{horizon}d"] = grouped["adj_close"].transform(
            lambda s, h=horizon: s.shift(-h) / s - 1.0
        )
    frame["future_volatility_5d"] = grouped["ret_1d"].transform(
        lambda s: s.shift(-1).rolling(5, min_periods=3).std().shift(-4)
    )

    market = frame.loc[frame["ticker"].eq(market_ticker), ["date", "ret_1d"]].rename(
        columns={"ret_1d": "market_ret_1d"}
    )
    frame = frame.merge(market, on="date", how="left")

    for horizon in horizons:
        market_future = frame.loc[
            frame["ticker"].eq(market_ticker), ["date", f"future_return_{horizon}d"]
        ].rename(columns={f"future_return_{horizon}d": f"future_market_return_{horizon}d"})
        frame = frame.merge(market_future, on="date", how="left")
        frame[f"future_excess_return_{horizon}d"] = (
            frame[f"future_return_{horizon}d"] - frame[f"future_market_return_{horizon}d"]
        )

    frame = frame.loc[~frame["ticker"].eq(market_ticker)].copy()
    return frame.sort_values(["ticker", "date"]).reset_index(drop=True)


def make_model_dataset(
    prices: pd.DataFrame,
    sentiment_factors: pd.DataFrame,
    market_ticker: str,
    horizons: tuple[int, ...] = (1, 5),
) -> pd.DataFrame:
    technical = build_technical_factors(prices, market_ticker=market_ticker, horizons=horizons)
    sentiment = sentiment_factors.copy()
    if sentiment.empty:
        sentiment = pd.DataFrame(columns=["ticker", "date", *BASE_SENTIMENT_COLUMNS])
    sentiment["date"] = pd.to_datetime(sentiment["date"]).dt.normalize()

    dataset = technical.merge(sentiment, on=["ticker", "date"], how="left")
    for col in BASE_SENTIMENT_COLUMNS:
        if col not in dataset.columns:
            dataset[col] = 0.0
        dataset[col] = dataset[col].fillna(0.0)

    grouped = dataset.groupby("ticker", group_keys=False)
    dataset["sentiment_momentum_5d"] = grouped["sentiment_mean"].transform(
        lambda s: s - s.shift(1).rolling(5, min_periods=1).mean()
    )
    dataset["negative_shock_5d"] = grouped["negative_shock"].transform(lambda s: s.rolling(5, min_periods=1).sum())
    dataset["attention_5d"] = grouped["news_count"].transform(lambda s: s.rolling(5, min_periods=1).sum())

    zscore_columns = [
        "sentiment_mean",
        "sentiment_sum",
        "sentiment_std",
        "positive_ratio",
        "negative_ratio",
        "news_count",
        "sentiment_momentum_5d",
        "negative_shock_5d",
        "attention_5d",
        *TECHNICAL_FACTOR_COLUMNS,
    ]
    dataset = add_cross_sectional_zscores(dataset, zscore_columns)
    dataset["sentiment_alpha"] = (
        dataset["sentiment_mean_z"]
        - 0.40 * dataset["negative_ratio_z"]
        + 0.25 * dataset["sentiment_momentum_5d_z"]
        + 0.10 * dataset["news_count_z"]
        - 0.15 * dataset["negative_shock_5d_z"]
    )

    if 1 in horizons:
        target = dataset["future_excess_return_1d"]
        dataset["target_direction_1d"] = np.where(target.notna(), (target > 0.0).astype(int), np.nan)
    return dataset.sort_values(["date", "ticker"]).reset_index(drop=True)


def add_cross_sectional_zscores(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    out = frame.copy()
    for col in columns:
        if col not in out.columns:
            continue
        out[f"{col}_z"] = out.groupby("date")[col].transform(_zscore)
    return out


def _zscore(values: pd.Series) -> pd.Series:
    std = values.std(ddof=0)
    if pd.isna(std) or std == 0:
        return pd.Series(0.0, index=values.index)
    return (values - values.mean()) / std

