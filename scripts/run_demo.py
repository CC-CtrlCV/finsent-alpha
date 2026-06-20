from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib-cache"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(ROOT / "src"))

from fin_sent_alpha.backtest import run_long_only_top_backtest, run_long_short_backtest
from fin_sent_alpha.config import load_config
from fin_sent_alpha.data_loader import load_prices, load_universe, save_frame
from fin_sent_alpha.factor_builder import build_sentiment_factors, make_model_dataset
from fin_sent_alpha.factor_test import factor_decay_analysis, information_coefficient, quantile_return_analysis
from fin_sent_alpha.model_train import run_model_experiments
from fin_sent_alpha.news_cleaner import clean_news
from fin_sent_alpha.news_sources import CsvNewsProvider
from fin_sent_alpha.sample_data import generate_sample_data
from fin_sent_alpha.sentiment_model import SentimentScorer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the FinSent Alpha research pipeline.")
    parser.add_argument("--config", default="config/default_config.json", help="Path to project config JSON.")
    parser.add_argument("--universe", default="config/universe.csv", help="Path to ticker universe CSV.")
    parser.add_argument(
        "--data-mode",
        default="sample",
        choices=["sample", "file"],
        help="Use generated sample data or user-supplied price/news CSV files.",
    )
    parser.add_argument(
        "--price-file",
        default="data/raw/price_daily.csv",
        help="Daily OHLCV CSV used when --data-mode file.",
    )
    parser.add_argument(
        "--news-file",
        default="data/raw/news_raw.csv",
        help="Raw news CSV used when --data-mode file.",
    )
    parser.add_argument(
        "--sentiment-mode",
        default="lexicon",
        choices=["lexicon", "auto", "finbert"],
        help="Use lexicon for offline runs, auto for FinBERT-with-fallback, finbert to require FinBERT.",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Only load FinBERT from local Hugging Face cache when sentiment mode is auto/finbert.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(ROOT / args.config)
    config.ensure_dirs()

    universe = load_universe(ROOT / args.universe)
    tickers = universe["ticker"].tolist()
    prices, news, news_source = load_pipeline_inputs(args, config, tickers)

    trading_dates = prices.loc[prices["ticker"].eq(config.market_ticker), "date"]
    if trading_dates.empty:
        raise ValueError(f"Price data must include market ticker {config.market_ticker}.")

    clean = clean_news(news, trading_dates=trading_dates, market_close_hour_utc=config.market_close_hour_utc)
    save_frame(clean, config.processed_dir / "news_clean.csv")

    scorer = SentimentScorer(mode=args.sentiment_mode, local_files_only=args.local_files_only)
    news_sentiment = scorer.score_news(clean)
    save_frame(news_sentiment, config.processed_dir / "news_sentiment.csv")

    sentiment_factors = build_sentiment_factors(news_sentiment)
    save_frame(sentiment_factors, config.feature_dir / "sentiment_factor_daily.csv")

    dataset = make_model_dataset(
        prices=prices,
        sentiment_factors=sentiment_factors,
        market_ticker=config.market_ticker,
        horizons=config.target_horizons,
    )
    dataset = dataset.merge(universe, on="ticker", how="left")
    save_frame(dataset, config.feature_dir / "model_dataset.csv")

    factor_cols = [
        "sentiment_alpha",
        "sentiment_mean_z",
        "negative_ratio_z",
        "news_count_z",
        "sentiment_momentum_5d_z",
        "negative_shock_5d_z",
    ]
    daily_ic, ic_summary = information_coefficient(dataset, factor_cols, "future_excess_return_1d")
    save_frame(daily_ic, config.report_dir / "daily_ic.csv")
    save_frame(ic_summary, config.report_dir / "ic_summary.csv")

    quantile_details, quantile_summary = quantile_return_analysis(
        dataset,
        factor_col="sentiment_alpha",
        target_col="future_excess_return_1d",
        n_quantiles=5,
    )
    save_frame(quantile_details, config.report_dir / "quantile_returns.csv")
    save_frame(quantile_summary, config.report_dir / "quantile_summary.csv")

    decay = factor_decay_analysis(dataset, "sentiment_alpha", horizons=config.target_horizons)
    save_frame(decay, config.report_dir / "factor_decay.csv")

    long_short_curve, long_short_metrics = run_long_short_backtest(
        dataset,
        score_col="sentiment_alpha",
        return_col="future_return_1d",
        top_quantile=config.top_quantile,
        transaction_cost_bps=config.transaction_cost_bps,
    )
    save_frame(long_short_curve, config.report_dir / "long_short_curve.csv")

    long_only_curve, long_only_metrics = run_long_only_top_backtest(
        dataset,
        score_col="sentiment_alpha",
        return_col="future_return_1d",
        benchmark_col="future_market_return_1d",
        top_quantile=config.top_quantile,
        transaction_cost_bps=config.transaction_cost_bps,
    )
    save_frame(long_only_curve, config.report_dir / "long_only_curve.csv")

    model_metrics, model_predictions = run_model_experiments(dataset)
    save_frame(model_metrics, config.report_dir / "model_metrics.csv")
    save_frame(model_predictions, config.report_dir / "model_predictions.csv")

    make_plots(config.figure_dir, daily_ic, quantile_summary, long_short_curve, long_only_curve)
    write_report(
        config=config,
        data_mode=args.data_mode,
        news_source=news_source,
        sentiment_mode=scorer.active_mode,
        n_prices=len(prices),
        n_news=len(news),
        n_clean_news=len(clean),
        n_dataset=len(dataset),
        ic_summary=ic_summary,
        quantile_summary=quantile_summary,
        decay=decay,
        long_short_metrics=long_short_metrics,
        long_only_metrics=long_only_metrics,
        model_metrics=model_metrics,
    )
    print(f"Pipeline completed. Report: {config.report_dir / 'factor_report.md'}")


def load_pipeline_inputs(args: argparse.Namespace, config, tickers: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    if args.data_mode == "sample":
        sample = generate_sample_data(
            tickers=tickers,
            market_ticker=config.market_ticker,
            start_date=config.start_date,
            end_date=config.end_date,
            seed=config.random_seed,
        )
        save_frame(sample.prices, config.raw_dir / "price_daily_sample.csv")
        save_frame(sample.news, config.raw_dir / "news_raw_sample.csv")
        return sample.prices, sample.news, "synthetic_sample"

    prices = load_prices(ROOT / args.price_file)
    provider = CsvNewsProvider(ROOT / args.news_file)
    news = provider.load(tickers=tickers, start=config.start_date, end=config.end_date)
    return prices, news, provider.name


def make_plots(
    figure_dir: Path,
    daily_ic: pd.DataFrame,
    quantile_summary: pd.DataFrame,
    long_short_curve: pd.DataFrame,
    long_only_curve: pd.DataFrame,
) -> None:
    figure_dir.mkdir(parents=True, exist_ok=True)

    if not daily_ic.empty:
        alpha_ic = daily_ic.loc[daily_ic["factor"].eq("sentiment_alpha")].sort_values("date")
        plt.figure(figsize=(10, 4))
        plt.plot(pd.to_datetime(alpha_ic["date"]), alpha_ic["rank_ic"].rolling(20, min_periods=5).mean())
        plt.axhline(0, color="black", linewidth=0.8)
        plt.title("Sentiment Alpha 20-Day Rolling Rank IC")
        plt.tight_layout()
        plt.savefig(figure_dir / "rolling_rank_ic.png", dpi=150)
        plt.close()

    if not quantile_summary.empty:
        plot_data = quantile_summary.loc[quantile_summary["quantile"].ne("Q_high_minus_Q_low")].copy()
        plt.figure(figsize=(7, 4))
        plt.bar(plot_data["quantile"].astype(str), plot_data["mean_return"])
        plt.axhline(0, color="black", linewidth=0.8)
        plt.title("Average Forward Excess Return by Sentiment Quantile")
        plt.tight_layout()
        plt.savefig(figure_dir / "quantile_returns.png", dpi=150)
        plt.close()

    if not long_short_curve.empty:
        plt.figure(figsize=(10, 4))
        plt.plot(pd.to_datetime(long_short_curve["date"]), long_short_curve["equity"], label="Long-short")
        if not long_only_curve.empty:
            plt.plot(pd.to_datetime(long_only_curve["date"]), long_only_curve["equity"], label="Long-only top")
            plt.plot(pd.to_datetime(long_only_curve["date"]), long_only_curve["benchmark_equity"], label="Benchmark")
        plt.legend()
        plt.title("Backtest Equity Curve")
        plt.tight_layout()
        plt.savefig(figure_dir / "equity_curve.png", dpi=150)
        plt.close()


def write_report(
    config,
    data_mode: str,
    news_source: str,
    sentiment_mode: str,
    n_prices: int,
    n_news: int,
    n_clean_news: int,
    n_dataset: int,
    ic_summary: pd.DataFrame,
    quantile_summary: pd.DataFrame,
    decay: pd.DataFrame,
    long_short_metrics: dict[str, float],
    long_only_metrics: dict[str, float],
    model_metrics: pd.DataFrame,
) -> None:
    report = f"""# FinSent Alpha 因子研究报告

## 项目概览

- 研究目标：把金融新闻情绪转化为日频 Alpha 因子，并检验其对未来超额收益的预测能力。
- 数据模式：`{data_mode}`
- 新闻来源：`{news_source}`
- 股票池：`config/universe.csv`
- 时间范围：{config.start_date} 至 {config.end_date}
- 情绪模型：{sentiment_mode}
- 交易成本：单边 {config.transaction_cost_bps:.1f} bps

## 数据规模

- 行情记录：{n_prices:,}
- 原始新闻：{n_news:,}
- 清洗后新闻：{n_clean_news:,}
- 建模样本：{n_dataset:,}

## IC 检验

```text
{_format_table(ic_summary)}
```

## 分组收益

```text
{_format_table(quantile_summary)}
```

## 因子衰减

```text
{_format_table(decay)}
```

## 多空回测

```text
{_format_dict(long_short_metrics)}
```

## 多头增强回测

```text
{_format_dict(long_only_metrics)}
```

## 模型对比

```text
{_format_table(model_metrics)}
```

## 输出文件

- 因子表：`data/features/model_dataset.csv`
- IC 明细：`reports/daily_ic.csv`
- 回测曲线：`reports/long_short_curve.csv`
- 模型指标：`reports/model_metrics.csv`
- 图表目录：`reports/figures/`
"""
    (config.report_dir / "factor_report.md").write_text(report, encoding="utf-8")


def _format_table(frame: pd.DataFrame, max_rows: int = 12) -> str:
    if frame is None or frame.empty:
        return "(empty)"
    numeric_cols = frame.select_dtypes("number").columns
    display = frame.head(max_rows).copy()
    display[numeric_cols] = display[numeric_cols].round(4)
    return display.to_string(index=False)


def _format_dict(values: dict[str, float]) -> str:
    if not values:
        return "(empty)"
    return "\n".join(f"{key}: {value:.4f}" for key, value in values.items())


if __name__ == "__main__":
    main()
