from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fin_sent_alpha.config import load_config
from fin_sent_alpha.data_loader import download_yfinance_prices, load_universe


def main() -> None:
    parser = argparse.ArgumentParser(description="Download real daily prices with yfinance.")
    parser.add_argument("--config", default="config/default_config.json")
    parser.add_argument("--universe", default="config/universe.csv")
    parser.add_argument("--output", default="data/raw/price_daily.csv")
    args = parser.parse_args()

    config = load_config(ROOT / args.config)
    universe = load_universe(ROOT / args.universe)
    tickers = [config.market_ticker, *universe["ticker"].tolist()]
    prices = download_yfinance_prices(
        tickers=tickers,
        start=config.start_date,
        end=config.end_date,
        output_path=ROOT / args.output,
    )
    print(f"Downloaded {len(prices):,} rows to {ROOT / args.output}")


if __name__ == "__main__":
    main()

