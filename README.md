# FinSent Alpha

FinSent Alpha is an open-source financial news sentiment factor research toolkit. It turns stock news into daily sentiment factors, tests their predictive power, runs simple backtests, compares machine learning feature sets, and provides a Streamlit dashboard with Chinese/English language switching.

中文说明：这是一个金融新闻情绪 Alpha 因子研究项目。它支持离线样例数据和用户自带真实 CSV 数据，适合用于量化因子研究、课程项目、金融 NLP 原型验证和开源学习。

## Documentation

- [Project Overview](docs/PROJECT_OVERVIEW.md): project purpose, architecture, technologies, algorithms, and outputs.
- [User Guide](docs/USER_GUIDE.md): environment setup, commands, parameters, data placement, and common workflows.
- [Repository Guide](docs/REPOSITORY_GUIDE.md): explanation of every folder and every Python code file.
- [Dashboard Guide](docs/DASHBOARD_GUIDE.md): how to use and interpret the Streamlit frontend.
- [Interview Q&A 中文版](docs/INTERVIEW_QA_CN.md): resume project interview questions and reference answers.
- [Contributing](CONTRIBUTING.md): how to report issues, propose changes, and add new data providers.

The project is designed to work in two modes:

- **Sample mode**: fully offline synthetic prices and news, useful for demos and tests.
- **File mode**: user-supplied price and news CSV files, useful for real research once data has been prepared.

Real news data vendors are intentionally treated as a selectable integration choice. The project provides a CSV contract and a small provider interface, so users can bring their own vendor export while developers can add NewsAPI, Polygon, Bloomberg, Refinitiv, internal databases, or other sources without changing the factor logic.

## Environment Setup

Recommended Conda setup:

```bash
conda env create -f environment.yml
conda activate finsent-alpha
```

If the environment already exists and you only need to update dependencies:

```bash
conda activate finsent-alpha
python -m pip install -r requirements.txt
```

Pip-only setup:

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate
python -m pip install -r requirements.txt
```

Optional integrations:

```bash
python -m pip install -r requirements-optional.txt
```

Optional packages enable yfinance price download, FinBERT sentiment scoring, LightGBM models, and HTTP-based news provider extensions.

## Quick Start

Run the offline demo:

```bash
python scripts/run_demo.py
```

Run with FinBERT if it is installed and available:

```bash
python scripts/run_demo.py --sentiment-mode auto
```

Open the dashboard after a pipeline run:

```bash
streamlit run app/streamlit_app.py
```

The dashboard includes a Chinese/English language switch in the sidebar.

## Run With Real CSV Data

Prepare a daily price CSV with these columns:

```text
date,ticker,open,high,low,close,adj_close,volume
```

Prepare a news CSV with at least these columns:

```text
ticker,title,published_at
```

Optional news columns are:

```text
news_id,source,url
```

Then run:

```bash
python scripts/run_demo.py --data-mode file --price-file data/raw/price_daily.csv --news-file data/raw/news_raw.csv
```

The price file must include the market benchmark ticker from `config/default_config.json`, currently `SPY`.

## Real News Source Options

For users:

- **CSV export**: export news from your vendor or database to the CSV schema above, then use `--data-mode file`.
- **Vendor script**: write a small script that downloads vendor data and saves `data/raw/news_raw.csv`.

For developers:

- Add a new class in `src/fin_sent_alpha/news_sources.py`.
- Return the normalized news schema: `news_id,ticker,title,published_at,source,url`.
- Register the provider in `NEWS_PROVIDER_REGISTRY` if it should be available from the CLI later.

This keeps vendor credentials, rate limits, licensing, and article entitlements outside the research core.

## Pipeline Outputs

The pipeline writes:

- `data/processed/news_clean.csv`
- `data/processed/news_sentiment.csv`
- `data/features/sentiment_factor_daily.csv`
- `data/features/model_dataset.csv`
- `reports/ic_summary.csv`
- `reports/quantile_summary.csv`
- `reports/factor_decay.csv`
- `reports/long_short_curve.csv`
- `reports/long_only_curve.csv`
- `reports/model_metrics.csv`
- `reports/factor_report.md`
- `reports/figures/*.png`

## Tests

```bash
pytest
```

## GitHub Download Workflow

For a fresh clone:

```bash
git clone <repo-url>
cd <repo-folder>
conda env create -f environment.yml
conda activate finsent-alpha
python scripts/run_demo.py
streamlit run app/streamlit_app.py
```

If Conda cannot resolve the environment on your machine, create Python 3.11 manually and install with pip:

```bash
conda create -n finsent-alpha python=3.11
conda activate finsent-alpha
python -m pip install -r requirements.txt
```

## Notes

The built-in sample data intentionally injects a latent news signal into next-day returns. That makes the pipeline useful for smoke tests and demonstrations, but sample performance should not be interpreted as live-market evidence.

## License

This project is released under the [MIT License](LICENSE).
