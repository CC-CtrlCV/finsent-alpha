from __future__ import annotations

from pathlib import Path

import pandas as pd


PRICE_COLUMNS = [
    "date",
    "ticker",
    "open",
    "high",
    "low",
    "close",
    "adj_close",
    "volume",
]

NEWS_COLUMNS = ["news_id", "ticker", "title", "published_at", "source", "url"]


def load_universe(path: str | Path) -> pd.DataFrame:
    universe = pd.read_csv(path)
    if "ticker" not in universe.columns:
        raise ValueError("Universe file must contain a 'ticker' column.")
    universe["ticker"] = universe["ticker"].astype(str).str.upper().str.strip()
    return universe.drop_duplicates("ticker").reset_index(drop=True)


def load_prices(path: str | Path) -> pd.DataFrame:
    prices = pd.read_csv(path)
    missing = set(PRICE_COLUMNS) - set(prices.columns)
    if missing:
        raise ValueError(f"Price file is missing columns: {sorted(missing)}")
    prices = prices[PRICE_COLUMNS].copy()
    prices["date"] = pd.to_datetime(prices["date"]).dt.normalize()
    prices["ticker"] = prices["ticker"].astype(str).str.upper().str.strip()
    prices = prices.sort_values(["ticker", "date"]).reset_index(drop=True)
    return prices


def load_news(path: str | Path) -> pd.DataFrame:
    news = pd.read_csv(path)
    missing = {"ticker", "title", "published_at"} - set(news.columns)
    if missing:
        raise ValueError(f"News file is missing columns: {sorted(missing)}")
    if "news_id" not in news.columns:
        news = news.copy()
        news["news_id"] = range(1, len(news) + 1)
    for col in NEWS_COLUMNS:
        if col not in news.columns:
            news[col] = ""
    news["ticker"] = news["ticker"].astype(str).str.upper().str.strip()
    return news[NEWS_COLUMNS].copy()


def save_frame(frame: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def download_yfinance_prices(
    tickers: list[str],
    start: str,
    end: str,
    output_path: str | Path | None = None,
) -> pd.DataFrame:
    """Download daily OHLCV data from yfinance.

    This function is optional and requires the `yfinance` package plus network
    access. The demo pipeline does not depend on it.
    """
    try:
        import yfinance as yf
    except ImportError as exc:
        raise ImportError(
            "Install optional data dependencies first: pip install -r requirements-optional.txt"
        ) from exc

    tickers = [ticker.upper().strip() for ticker in tickers]
    raw = yf.download(
        tickers=tickers,
        start=start,
        end=end,
        auto_adjust=False,
        progress=False,
        group_by="ticker",
        threads=True,
    )
    if raw.empty:
        raise ValueError("yfinance returned no price data.")

    frames: list[pd.DataFrame] = []
    if isinstance(raw.columns, pd.MultiIndex):
        for ticker in tickers:
            if ticker not in raw.columns.get_level_values(0):
                continue
            part = raw[ticker].reset_index()
            part["ticker"] = ticker
            frames.append(part)
    else:
        part = raw.reset_index()
        part["ticker"] = tickers[0]
        frames.append(part)

    prices = pd.concat(frames, ignore_index=True)
    prices = prices.rename(
        columns={
            "Date": "date",
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Adj Close": "adj_close",
            "Volume": "volume",
        }
    )
    prices = prices[PRICE_COLUMNS].dropna(subset=["date", "adj_close"])
    prices["date"] = pd.to_datetime(prices["date"]).dt.normalize()
    prices = prices.sort_values(["ticker", "date"]).reset_index(drop=True)
    if output_path is not None:
        save_frame(prices, output_path)
    return prices

