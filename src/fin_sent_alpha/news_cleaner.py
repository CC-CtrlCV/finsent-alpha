from __future__ import annotations

import re

import numpy as np
import pandas as pd


def _next_trading_day_map(
    candidate_dates: pd.Series,
    trading_dates: pd.DatetimeIndex,
) -> pd.Series:
    dates = pd.DatetimeIndex(pd.to_datetime(trading_dates).normalize()).unique().sort_values()
    values = dates.values

    def map_one(value: pd.Timestamp) -> pd.Timestamp | pd.NaT:
        if pd.isna(value):
            return pd.NaT
        position = np.searchsorted(values, pd.Timestamp(value).normalize().to_datetime64())
        if position >= len(values):
            return pd.NaT
        return pd.Timestamp(values[position])

    return candidate_dates.map(map_one)


def clean_news(
    news: pd.DataFrame,
    trading_dates: pd.Series | pd.DatetimeIndex,
    market_close_hour_utc: int = 21,
) -> pd.DataFrame:
    """Clean raw news and align each item to the tradable signal date.

    The default assumes US equities and UTC timestamps. Items published after
    the close are moved to the next business day and then snapped to the next
    available trading date from the price calendar.
    """
    cleaned = news.copy()
    cleaned["ticker"] = cleaned["ticker"].astype(str).str.upper().str.strip()
    cleaned["title"] = cleaned["title"].fillna("").astype(str)
    cleaned["clean_title"] = (
        cleaned["title"]
        .map(lambda text: re.sub(r"\s+", " ", text).strip())
        .str.replace("\u00a0", " ", regex=False)
    )
    cleaned = cleaned[cleaned["clean_title"].ne("")]
    cleaned["published_at"] = pd.to_datetime(cleaned["published_at"], utc=True, errors="coerce")
    cleaned = cleaned.dropna(subset=["published_at", "ticker"])
    cleaned = cleaned.drop_duplicates(["ticker", "clean_title", "published_at"])

    published_utc = cleaned["published_at"].dt.tz_convert("UTC")
    base_date = published_utc.dt.tz_localize(None).dt.normalize()
    after_close = published_utc.dt.hour >= market_close_hour_utc
    candidate_date = base_date.copy()
    candidate_date.loc[after_close] = candidate_date.loc[after_close] + pd.offsets.BDay(1)
    cleaned["trade_date"] = _next_trading_day_map(candidate_date, pd.DatetimeIndex(trading_dates))
    cleaned = cleaned.dropna(subset=["trade_date"])
    cleaned["trade_date"] = pd.to_datetime(cleaned["trade_date"]).dt.normalize()
    return cleaned.sort_values(["ticker", "trade_date", "published_at"]).reset_index(drop=True)
