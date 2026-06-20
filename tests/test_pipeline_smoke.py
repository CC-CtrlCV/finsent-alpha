from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fin_sent_alpha.factor_builder import build_sentiment_factors, make_model_dataset
from fin_sent_alpha.news_cleaner import clean_news
from fin_sent_alpha.sample_data import generate_sample_data
from fin_sent_alpha.sentiment_model import SentimentScorer


def test_sample_pipeline_smoke() -> None:
    tickers = ["AAPL", "MSFT", "JPM", "XOM", "PFE"]
    sample = generate_sample_data(tickers, "SPY", "2023-01-01", "2023-06-30", seed=7)
    trading_dates = sample.prices.loc[sample.prices["ticker"].eq("SPY"), "date"]
    clean = clean_news(sample.news, trading_dates)
    scored = SentimentScorer(mode="lexicon").score_news(clean)
    sentiment = build_sentiment_factors(scored)
    dataset = make_model_dataset(sample.prices, sentiment, market_ticker="SPY", horizons=(1, 5))

    assert not dataset.empty
    assert "sentiment_alpha" in dataset.columns
    assert "future_excess_return_1d" in dataset.columns
    assert dataset["ticker"].nunique() == len(tickers)

