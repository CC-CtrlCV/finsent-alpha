from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import pandas as pd

from fin_sent_alpha.data_loader import NEWS_COLUMNS, load_news


class NewsProvider(Protocol):
    """Provider contract for raw news inputs."""

    name: str

    def load(self, tickers: list[str], start: str, end: str) -> pd.DataFrame:
        """Return raw news using the normalized project schema."""


@dataclass(frozen=True)
class CsvNewsProvider:
    """Load news from a user or vendor CSV export."""

    path: str | Path
    name: str = "csv"

    def load(self, tickers: list[str], start: str, end: str) -> pd.DataFrame:
        news = load_news(self.path)
        allowed = {ticker.upper().strip() for ticker in tickers}
        news = news.loc[news["ticker"].isin(allowed)].copy()
        published_at = pd.to_datetime(news["published_at"], utc=True, errors="coerce")
        start_ts = pd.Timestamp(start, tz="UTC")
        end_ts = pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1)
        in_window = published_at.ge(start_ts) & published_at.lt(end_ts)
        return news.loc[in_window].reset_index(drop=True)


@dataclass(frozen=True)
class EmptyNewsProvider:
    """Development placeholder for a vendor that has not been wired yet."""

    name: str = "empty"

    def load(self, tickers: list[str], start: str, end: str) -> pd.DataFrame:
        return pd.DataFrame(columns=NEWS_COLUMNS)


NEWS_PROVIDER_REGISTRY = {
    "csv": CsvNewsProvider,
    "empty": EmptyNewsProvider,
}
