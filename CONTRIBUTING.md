# Contributing

感谢你考虑参与 FinSent Alpha。这个项目欢迎三类贡献：修复 bug、改进文档、扩展真实数据源或研究方法。

## Development Setup

```bash
conda env create -f environment.yml
conda activate finsent-alpha
python scripts/run_demo.py
pytest
```

If the environment already exists:

```bash
conda activate finsent-alpha
python -m pip install -r requirements.txt
```

## Contribution Workflow

1. Fork this repository.
2. Create a feature branch.
3. Make a focused change.
4. Run `pytest`.
5. Open a pull request with a clear description.

## Adding a News Provider

Real news vendors differ in schema, credentials, rate limits, licensing, and article entitlement. Keep vendor-specific logic out of the factor core.

Recommended steps:

1. Add a provider class in `src/fin_sent_alpha/news_sources.py`.
2. Return the normalized schema: `news_id,ticker,title,published_at,source,url`.
3. Register it in `NEWS_PROVIDER_REGISTRY` if it should be exposed later.
4. Add a small test in `tests/test_news_sources.py`.
5. Document vendor-specific setup in `docs/USER_GUIDE.md`.

## Coding Style

- Keep factor logic deterministic and testable.
- Prefer small functions with explicit inputs and outputs.
- Avoid committing credentials, API keys, private data, or large vendor exports.
- Keep sample data lightweight enough for GitHub.

## Research Disclaimer

This project is for research and education. Backtest results are not investment advice and do not guarantee live trading performance.
