# FinSent Alpha 目录与代码文件说明

本文档解释项目中每一个主要文件夹和每一个 Python 代码文件的作用，方便使用者快速定位功能。

## 1. 根目录文件

### `README.md`

GitHub 首页入口。包含项目简介、文档链接、快速安装和运行命令。

### `environment.yml`

Conda 环境配置文件。推荐用户下载项目后运行：

```bash
conda env create -f environment.yml
```

### `requirements.txt`

核心 Python 依赖，包括 pandas、numpy、matplotlib、scikit-learn、streamlit、pytest。

### `requirements-optional.txt`

可选依赖，包括 yfinance、transformers、torch、lightgbm、requests。

### `LICENSE`

开源许可证。当前使用 MIT License。

### `CONTRIBUTING.md`

贡献指南。说明如何配置环境、提交 PR、扩展新闻数据源。

### `SECURITY.md`

安全说明。提醒不要提交 API key、私有数据、供应商 token。

### `.gitignore`

Git 忽略规则。忽略缓存、日志、本地虚拟环境等不应提交的文件。

## 2. `app/`

前端应用目录。

### `app/streamlit_app.py`

Streamlit dashboard 入口文件。功能包括：

- 读取 `data/features/model_dataset.csv`
- 读取 `reports/long_short_curve.csv`
- 读取 `reports/ic_summary.csv`
- 读取 `reports/model_metrics.csv`
- 提供股票选择框
- 展示价格与情绪因子折线图
- 展示最新因子快照
- 展示 IC 汇总
- 展示回测曲线
- 展示模型指标
- 支持中文/英文切换

启动命令：

```bash
streamlit run app/streamlit_app.py
```

## 3. `config/`

配置文件目录。

### `config/default_config.json`

项目主配置文件。控制时间范围、市场基准、预测周期、交易成本、目录路径等。

重要字段：

- `start_date`
- `end_date`
- `market_ticker`
- `target_horizons`
- `transaction_cost_bps`
- `top_quantile`
- `raw_dir`
- `processed_dir`
- `feature_dir`
- `report_dir`

### `config/universe.csv`

股票池文件。默认包含美股大盘股票和行业信息。

字段：

- `ticker`
- `sector`

## 4. `data/`

数据目录。包含原始数据、清洗后数据和建模特征。

### `data/raw/`

原始数据目录。

当前样例文件：

- `price_daily_sample.csv`：样例日频行情
- `news_raw_sample.csv`：样例原始新闻

真实数据建议放置：

- `price_daily.csv`
- `news_raw.csv`

### `data/processed/`

处理后的新闻数据。

当前文件：

- `news_clean.csv`：清洗并对齐交易日后的新闻
- `news_sentiment.csv`：带情绪分数的新闻

### `data/features/`

建模特征和因子数据。

当前文件：

- `sentiment_factor_daily.csv`：日频情绪因子
- `model_dataset.csv`：行情、技术因子、情绪因子、目标变量合并后的建模表

## 5. `docs/`

项目文档目录。

### `docs/PROJECT_OVERVIEW.md`

项目说明文档。介绍项目定位、技术栈、算法、输出结果和局限性。

### `docs/USER_GUIDE.md`

操作说明文档。介绍环境配置、运行命令、参数修改、真实数据放置位置。

### `docs/REPOSITORY_GUIDE.md`

目录和代码文件说明文档，也就是当前文件。

### `docs/DASHBOARD_GUIDE.md`

前端页面使用说明。介绍如何打开页面、切换语言、选择股票、解读图表。

## 6. `reports/`

研究输出目录。

当前文件：

- `daily_ic.csv`：每日 IC 明细
- `ic_summary.csv`：IC 汇总
- `quantile_returns.csv`：每日分组收益明细
- `quantile_summary.csv`：分组收益汇总
- `factor_decay.csv`：因子衰减结果
- `long_short_curve.csv`：多空策略净值曲线
- `long_only_curve.csv`：多头增强策略净值曲线
- `model_metrics.csv`：模型指标
- `model_predictions.csv`：模型预测结果
- `factor_report.md`：Markdown 研究报告

### `reports/figures/`

报告图表目录。

当前文件：

- `rolling_rank_ic.png`：滚动 Rank IC 图
- `quantile_returns.png`：分组收益图
- `equity_curve.png`：回测净值曲线图

## 7. `scripts/`

命令行脚本目录。

### `scripts/run_demo.py`

项目主 pipeline。功能包括：

1. 读取配置和股票池
2. 根据 `--data-mode` 选择样例数据或用户 CSV 数据
3. 清洗新闻
4. 情绪打分
5. 构建情绪因子和建模数据集
6. 计算 IC、分组收益、因子衰减
7. 运行多空和多头增强回测
8. 运行机器学习实验
9. 生成图表和 Markdown 报告

常用命令：

```bash
python scripts/run_demo.py
```

```bash
python scripts/run_demo.py --data-mode file --price-file data/raw/price_daily.csv --news-file data/raw/news_raw.csv
```

### `scripts/download_prices.py`

真实行情下载脚本。使用 yfinance 下载股票池和市场基准的日频行情。

命令：

```bash
python scripts/download_prices.py --output data/raw/price_daily.csv
```

需要先安装可选依赖：

```bash
python -m pip install -r requirements-optional.txt
```

## 8. `src/fin_sent_alpha/`

核心 Python 包目录。

### `src/fin_sent_alpha/__init__.py`

包初始化文件。定义包说明和版本号。

### `src/fin_sent_alpha/config.py`

配置加载模块。负责：

- 从 JSON 读取项目配置
- 转换路径为 `Path`
- 创建必要输出目录

核心对象：

- `ProjectConfig`
- `load_config`

### `src/fin_sent_alpha/data_loader.py`

数据读取和保存模块。负责：

- 读取股票池
- 读取行情 CSV
- 读取新闻 CSV
- 保存 DataFrame
- 使用 yfinance 下载行情

核心函数：

- `load_universe`
- `load_prices`
- `load_news`
- `save_frame`
- `download_yfinance_prices`

### `src/fin_sent_alpha/sample_data.py`

样例数据生成模块。负责生成合成行情和合成新闻。

特点：

- 使用固定随机种子，结果可复现
- 构造潜在情绪信号
- 将潜在情绪信号注入下一交易日收益
- 生成正面、负面、中性新闻标题

核心函数：

- `generate_sample_data`

### `src/fin_sent_alpha/news_cleaner.py`

新闻清洗模块。负责：

- 标准化 ticker
- 清洗新闻标题
- 解析发布时间
- 去重
- 根据市场收盘时间对齐交易日
- 把收盘后新闻移动到下一交易日

核心函数：

- `clean_news`

### `src/fin_sent_alpha/news_sources.py`

新闻源抽象模块。负责让真实新闻接入变成可选方案。

当前 provider：

- `CsvNewsProvider`：从 CSV 读取用户或供应商导出的新闻
- `EmptyNewsProvider`：开发占位 provider

扩展点：

- `NEWS_PROVIDER_REGISTRY`
- `NewsProvider` 协议

### `src/fin_sent_alpha/sentiment_model.py`

情绪打分模块。负责将新闻标题转成情绪概率和情绪分数。

支持模式：

- `lexicon`
- `auto`
- `finbert`

核心类：

- `SentimentScorer`

输出字段：

- `positive_prob`
- `negative_prob`
- `neutral_prob`
- `sentiment_label`
- `sentiment_score`
- `sentiment_model`

### `src/fin_sent_alpha/factor_builder.py`

因子构建模块。负责：

- 聚合新闻情绪因子
- 构建技术因子
- 计算未来收益和未来超额收益
- 合并情绪因子和行情特征
- 计算每日横截面 z-score
- 生成综合情绪因子 `sentiment_alpha`

核心函数：

- `build_sentiment_factors`
- `build_technical_factors`
- `make_model_dataset`
- `add_cross_sectional_zscores`

### `src/fin_sent_alpha/factor_test.py`

因子检验模块。负责：

- 计算 IC 和 Rank IC
- 汇总 ICIR 和正值占比
- 分位数组合收益分析
- 因子衰减分析

核心函数：

- `information_coefficient`
- `quantile_return_analysis`
- `factor_decay_analysis`

### `src/fin_sent_alpha/backtest.py`

回测模块。负责：

- 多空分位数组合回测
- 多头增强组合回测
- 计算换手率和交易成本
- 计算净值、回撤和绩效指标

核心函数：

- `run_long_short_backtest`
- `run_long_only_top_backtest`
- `performance_metrics`
- `annualized_return`
- `annualized_volatility`

### `src/fin_sent_alpha/model_train.py`

机器学习实验模块。负责：

- 定义技术特征、情绪特征、混合特征
- 按时间切分训练集和测试集
- 优先训练 LightGBM
- 无 LightGBM 时回退到逻辑回归
- 输出分类指标和预测结果

核心函数：

- `default_feature_sets`
- `run_model_experiments`
- `temporal_train_test_split`
- `make_classifier`
- `classification_metrics`

## 9. `tests/`

测试目录。

### `tests/test_pipeline_smoke.py`

pipeline 冒烟测试。验证从样例数据生成到因子数据集构建的主链路能跑通。

覆盖内容：

- 样例数据生成
- 新闻清洗
- 词典情绪打分
- 情绪因子构建
- 建模数据集构建

### `tests/test_news_sources.py`

新闻源和空新闻边界测试。

覆盖内容：

- CSV provider 按 ticker 和日期过滤
- 空新闻情绪打分仍保留标准字段
- 空情绪输入不会破坏因子构建

## 10. 推荐阅读顺序

新用户：

1. `README.md`
2. `docs/USER_GUIDE.md`
3. `docs/DASHBOARD_GUIDE.md`
4. `docs/PROJECT_OVERVIEW.md`

开发者：

1. `docs/REPOSITORY_GUIDE.md`
2. `scripts/run_demo.py`
3. `src/fin_sent_alpha/factor_builder.py`
4. `src/fin_sent_alpha/sentiment_model.py`
5. `src/fin_sent_alpha/news_sources.py`
