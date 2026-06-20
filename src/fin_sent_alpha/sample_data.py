from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


POSITIVE_TEMPLATES = [
    "{ticker} beats earnings estimates as revenue growth accelerates",
    "{ticker} raises full-year outlook after strong demand",
    "Analysts upgrade {ticker} on margin improvement and upside risk",
    "{ticker} shares surge after record profit and strong guidance",
    "{ticker} wins major contract and sees higher growth ahead",
]

NEGATIVE_TEMPLATES = [
    "{ticker} misses earnings estimates as demand slows",
    "Analysts downgrade {ticker} after weak guidance",
    "{ticker} faces lawsuit and regulatory probe over business practices",
    "{ticker} shares fall as margin pressure and loss risk increase",
    "{ticker} cuts outlook after warning of weaker demand",
]

NEUTRAL_TEMPLATES = [
    "{ticker} announces quarterly results next week",
    "{ticker} management to present at investor conference",
    "{ticker} files routine update with regulators",
    "{ticker} board approves regular dividend",
    "{ticker} releases monthly operating update",
]


@dataclass(frozen=True)
class SampleData:
    prices: pd.DataFrame
    news: pd.DataFrame


def generate_sample_data(
    tickers: list[str],
    market_ticker: str,
    start_date: str,
    end_date: str,
    seed: int = 42,
) -> SampleData:
    """Generate a deterministic synthetic dataset for local demos.

    The latent news signal at date t is injected into t+1 returns. That gives
    the research pipeline a non-trivial but controlled alpha pattern to find.
    """
    rng = np.random.default_rng(seed)
    trading_days = pd.bdate_range(start=start_date, end=end_date)
    n_days = len(trading_days)
    all_price_frames: list[pd.DataFrame] = []
    news_rows: list[dict[str, object]] = []

    market_returns = rng.normal(loc=0.00025, scale=0.010, size=n_days)
    all_price_frames.append(
        _make_price_frame(
            ticker=market_ticker,
            dates=trading_days,
            returns=market_returns,
            base_price=420.0,
            base_volume=80_000_000,
            rng=rng,
        )
    )

    for ticker in tickers:
        latent_sentiment = _make_latent_signal(n_days, rng)
        beta = rng.uniform(0.75, 1.35)
        idiosyncratic = rng.normal(loc=0.0001, scale=rng.uniform(0.012, 0.026), size=n_days)
        alpha_effect = np.r_[0.0, latent_sentiment[:-1]] * rng.uniform(0.0012, 0.0024)
        stock_returns = beta * market_returns + idiosyncratic + alpha_effect
        base_price = rng.uniform(40.0, 260.0)
        base_volume = int(rng.uniform(15_000_000, 95_000_000))
        all_price_frames.append(
            _make_price_frame(
                ticker=ticker,
                dates=trading_days,
                returns=stock_returns,
                base_price=base_price,
                base_volume=base_volume,
                rng=rng,
            )
        )
        news_rows.extend(_make_news_rows(ticker, trading_days, latent_sentiment, rng))

    prices = pd.concat(all_price_frames, ignore_index=True)
    news = pd.DataFrame(news_rows)
    news.insert(0, "news_id", range(1, len(news) + 1))
    return SampleData(prices=prices, news=news)


def _make_latent_signal(n_days: int, rng: np.random.Generator) -> np.ndarray:
    signal = np.zeros(n_days)
    for idx in range(1, n_days):
        signal[idx] = 0.72 * signal[idx - 1] + rng.normal(0.0, 0.85)
    return np.clip(signal, -2.5, 2.5)


def _make_price_frame(
    ticker: str,
    dates: pd.DatetimeIndex,
    returns: np.ndarray,
    base_price: float,
    base_volume: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    close = base_price * np.cumprod(1.0 + np.clip(returns, -0.18, 0.18))
    open_ = close * (1.0 + rng.normal(0.0, 0.003, len(dates)))
    intraday_width = np.abs(rng.normal(0.008, 0.004, len(dates)))
    high = np.maximum(open_, close) * (1.0 + intraday_width)
    low = np.minimum(open_, close) * (1.0 - intraday_width)
    volume = np.maximum(
        100_000,
        base_volume * rng.lognormal(mean=0.0, sigma=0.18, size=len(dates)),
    ).astype(int)
    return pd.DataFrame(
        {
            "date": dates,
            "ticker": ticker,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "adj_close": close,
            "volume": volume,
        }
    )


def _make_news_rows(
    ticker: str,
    dates: pd.DatetimeIndex,
    latent_sentiment: np.ndarray,
    rng: np.random.Generator,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for date, signal in zip(dates, latent_sentiment, strict=True):
        expected_count = min(2.8, 0.18 + 0.28 * abs(signal))
        count = rng.poisson(expected_count)
        for _ in range(count):
            if signal > 0.35:
                title = rng.choice(POSITIVE_TEMPLATES).format(ticker=ticker)
            elif signal < -0.35:
                title = rng.choice(NEGATIVE_TEMPLATES).format(ticker=ticker)
            else:
                title = rng.choice(NEUTRAL_TEMPLATES).format(ticker=ticker)
            hour = int(rng.choice([13, 15, 18, 20, 22], p=[0.18, 0.27, 0.25, 0.18, 0.12]))
            minute = int(rng.integers(0, 60))
            published_at = pd.Timestamp(date) + pd.Timedelta(hours=hour, minutes=minute)
            rows.append(
                {
                    "ticker": ticker,
                    "title": title,
                    "published_at": published_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "source": "SyntheticNews",
                    "url": "",
                }
            )
    return rows

