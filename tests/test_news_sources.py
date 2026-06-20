from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fin_sent_alpha.factor_builder import build_sentiment_factors
from fin_sent_alpha.news_sources import CsvNewsProvider
from fin_sent_alpha.sentiment_model import SentimentScorer


def test_csv_news_provider_filters_tickers_and_dates(tmp_path: Path) -> None:
    path = tmp_path / "news.csv"
    pd.DataFrame(
        [
            {"ticker": "aapl", "title": "AAPL beats estimates", "published_at": "2023-01-03T14:00:00Z"},
            {"ticker": "MSFT", "title": "MSFT misses estimates", "published_at": "2023-01-04T14:00:00Z"},
            {"ticker": "TSLA", "title": "TSLA routine update", "published_at": "2023-02-01T14:00:00Z"},
        ]
    ).to_csv(path, index=False)

    news = CsvNewsProvider(path).load(tickers=["AAPL", "MSFT"], start="2023-01-01", end="2023-01-31")

    assert news["ticker"].tolist() == ["AAPL", "MSFT"]
    assert set(["news_id", "source", "url"]).issubset(news.columns)


def test_empty_news_scoring_keeps_factor_schema() -> None:
    empty_news = pd.DataFrame(columns=["ticker", "trade_date", "clean_title"])

    scored = SentimentScorer(mode="lexicon").score_news(empty_news)
    factors = build_sentiment_factors(scored)

    assert factors.empty
    assert "sentiment_score" in scored.columns
    assert "sentiment_alpha" not in factors.columns
