from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


TEXT = {
    "zh": {
        "language": "语言",
        "ticker": "股票",
        "missing_data": "请先运行 `python scripts/run_demo.py` 生成数据。",
        "price_sentiment": "价格与情绪",
        "snapshot": "最新因子快照",
        "ic_summary": "IC 汇总",
        "backtest": "回测",
        "model_metrics": "模型指标",
        "columns": {
            "date": "日期",
            "ticker": "股票",
            "sentiment_alpha": "情绪Alpha",
            "sentiment_mean": "平均情绪",
            "negative_ratio": "负面比例",
            "news_count": "新闻数量",
            "adj_close": "复权收盘价",
            "equity": "净值",
            "drawdown": "回撤",
        },
    },
    "en": {
        "language": "Language",
        "ticker": "Ticker",
        "missing_data": "Run `python scripts/run_demo.py` first.",
        "price_sentiment": "Price and Sentiment",
        "snapshot": "Latest Factor Snapshot",
        "ic_summary": "IC Summary",
        "backtest": "Backtest",
        "model_metrics": "Model Metrics",
        "columns": {
            "date": "Date",
            "ticker": "Ticker",
            "sentiment_alpha": "Sentiment Alpha",
            "sentiment_mean": "Mean Sentiment",
            "negative_ratio": "Negative Ratio",
            "news_count": "News Count",
            "adj_close": "Adjusted Close",
            "equity": "Equity",
            "drawdown": "Drawdown",
        },
    },
}


def rename_columns(frame: pd.DataFrame, lang: str) -> pd.DataFrame:
    return frame.rename(columns=TEXT[lang]["columns"])


st.set_page_config(page_title="FinSent Alpha", layout="wide")
st.title("FinSent Alpha")

language_label = st.sidebar.radio(
    "Language / 语言",
    options=["zh", "en"],
    format_func=lambda value: "中文" if value == "zh" else "English",
    horizontal=True,
)
text = TEXT[language_label]

dataset_path = ROOT / "data" / "features" / "model_dataset.csv"
curve_path = ROOT / "reports" / "long_short_curve.csv"
ic_path = ROOT / "reports" / "ic_summary.csv"
metrics_path = ROOT / "reports" / "model_metrics.csv"

if not dataset_path.exists():
    st.warning(text["missing_data"])
    st.stop()

dataset = pd.read_csv(dataset_path, parse_dates=["date"])
tickers = sorted(dataset["ticker"].unique())
selected = st.sidebar.selectbox(text["ticker"], tickers)

single = dataset.loc[dataset["ticker"].eq(selected)].sort_values("date")
left, right = st.columns(2)
with left:
    st.subheader(text["price_sentiment"])
    chart_cols = ["adj_close", "sentiment_alpha"]
    st.line_chart(rename_columns(single.set_index("date")[chart_cols], language_label))

with right:
    st.subheader(text["snapshot"])
    cols = ["date", "ticker", "sentiment_alpha", "sentiment_mean", "negative_ratio", "news_count"]
    st.dataframe(rename_columns(single[cols].tail(20), language_label), use_container_width=True)

st.subheader(text["ic_summary"])
if ic_path.exists():
    st.dataframe(pd.read_csv(ic_path), use_container_width=True)

st.subheader(text["backtest"])
if curve_path.exists():
    curve = pd.read_csv(curve_path, parse_dates=["date"])
    st.line_chart(rename_columns(curve.set_index("date")[["equity", "drawdown"]], language_label))

st.subheader(text["model_metrics"])
if metrics_path.exists():
    st.dataframe(pd.read_csv(metrics_path), use_container_width=True)
