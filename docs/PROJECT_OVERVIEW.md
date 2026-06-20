# FinSent Alpha 项目说明文档

## 1. 项目定位

FinSent Alpha 是一个金融新闻情绪因子研究项目。它把股票新闻标题转化为日频情绪因子，再用量化研究常见方法检验该因子是否对未来收益有预测能力。

项目目标不是直接提供实盘交易系统，而是提供一条清晰、可复现、可扩展的研究链路：

```text
新闻数据 -> 新闻清洗 -> 情绪打分 -> 日频因子 -> IC 检验 -> 分组收益 -> 回测 -> 模型对比 -> 前端展示
```

## 2. 适用场景

- 金融 NLP 和量化因子研究学习
- 新闻情绪 Alpha 的课程项目或毕业设计原型
- 真实新闻供应商接入前的离线验证
- 因子构建、回测、机器学习分类实验的教学样例

## 3. 技术栈

核心技术：

- Python 3.11：主要开发语言
- pandas：表格数据处理、因子表合并、时间序列处理
- numpy：随机样例数据、数值计算、z-score
- scikit-learn：分类模型、特征预处理、模型评价指标
- matplotlib：研究报告图表输出
- Streamlit：前端 dashboard
- pytest：自动化测试

可选技术：

- yfinance：下载真实日频行情
- transformers + torch：加载 FinBERT 情绪模型
- LightGBM：替代逻辑回归的树模型分类器
- requests：扩展 HTTP 新闻数据源时使用

## 4. 数据模式

项目支持两种数据模式。

### Sample mode

默认模式，完全离线运行。`src/fin_sent_alpha/sample_data.py` 会生成合成行情和合成新闻。

样例数据里有一个刻意设计的机制：潜在新闻情绪信号会影响下一交易日收益。因此这个模式适合验证研究流程是否能把信号找出来，但不能把样例回测结果当作真实市场证据。

### File mode

用户自带真实行情 CSV 和新闻 CSV：

```bash
python scripts/run_demo.py --data-mode file --price-file data/raw/price_daily.csv --news-file data/raw/news_raw.csv
```

真实新闻来源不绑定单一供应商。用户可以先用 CSV 接入；开发者可以在 `news_sources.py` 里扩展 NewsAPI、Polygon、Bloomberg、Refinitiv、内部数据库等 provider。

## 5. 核心算法

### 5.1 新闻清洗和交易日对齐

模块：`src/fin_sent_alpha/news_cleaner.py`

主要步骤：

- 标准化股票代码
- 清洗新闻标题空白字符
- 解析 UTC 发布时间
- 删除重复新闻
- 根据美股收盘时间 `market_close_hour_utc` 对齐交易日
- 收盘后新闻顺延到下一交易日
- 映射到行情数据中实际存在的下一个交易日

### 5.2 情绪打分

模块：`src/fin_sent_alpha/sentiment_model.py`

支持三种模式：

- `lexicon`：内置金融正负词典，离线可运行
- `auto`：优先尝试 FinBERT，失败后回退到词典
- `finbert`：强制使用 `ProsusAI/finbert`

词典模式输出：

- `positive_prob`
- `negative_prob`
- `neutral_prob`
- `sentiment_label`
- `sentiment_score = positive_prob - negative_prob`
- `sentiment_model`

### 5.3 情绪因子构建

模块：`src/fin_sent_alpha/factor_builder.py`

新闻会按 `ticker + date` 聚合成日频指标：

- `news_count`：新闻数量
- `sentiment_mean`：平均情绪
- `sentiment_sum`：情绪总和
- `sentiment_std`：情绪标准差
- `positive_ratio`：正面新闻比例
- `negative_ratio`：负面新闻比例
- `neutral_ratio`：中性新闻比例
- `negative_shock`：是否出现强负面新闻
- `positive_shock`：是否出现强正面新闻
- `high_confidence_negative_count`：高置信负面新闻数

进一步构造滚动特征：

- `sentiment_momentum_5d`
- `negative_shock_5d`
- `attention_5d`

综合情绪因子：

```text
sentiment_alpha =
    sentiment_mean_z
    - 0.40 * negative_ratio_z
    + 0.25 * sentiment_momentum_5d_z
    + 0.10 * news_count_z
    - 0.15 * negative_shock_5d_z
```

这里 `_z` 表示每日横截面 z-score。

### 5.4 技术因子

模块：`src/fin_sent_alpha/factor_builder.py`

技术特征包括：

- `ret_1d`
- `momentum_5d`
- `momentum_20d`
- `volatility_5d`
- `volatility_20d`
- `volume_zscore_20d`
- `ma_gap_5d`
- `ma_gap_20d`
- `high_low_range`
- `market_ret_1d`

目标变量包括：

- `future_return_1d`
- `future_return_5d`
- `future_excess_return_1d`
- `future_excess_return_5d`
- `target_direction_1d`

### 5.5 因子检验

模块：`src/fin_sent_alpha/factor_test.py`

检验方法：

- Pearson IC
- Spearman Rank IC
- ICIR
- IC 正值占比
- 分位数组合收益
- 高分位减低分位收益
- 因子衰减分析

### 5.6 回测

模块：`src/fin_sent_alpha/backtest.py`

策略类型：

- 多空策略：做多高分位股票，做空低分位股票
- 多头增强策略：只买高分位股票，并对比市场基准

回测假设：

- 日频调仓
- 等权持仓
- 使用未来 1 日收益
- 考虑单边交易成本 `transaction_cost_bps`
- 使用换手率估算成本

输出指标：

- 总收益
- 年化收益
- 年化波动
- Sharpe
- 最大回撤
- 胜率
- 平均换手率

### 5.7 机器学习模型

模块：`src/fin_sent_alpha/model_train.py`

模型任务：预测下一交易日超额收益方向 `target_direction_1d`。

特征组：

- `technical_only`
- `sentiment_only`
- `technical_plus_sentiment`

训练方式：

- 按时间顺序切分训练集和测试集
- 默认 75% 日期用于训练，25% 日期用于测试
- 优先使用 LightGBM
- 如果未安装 LightGBM，则使用 `SimpleImputer + StandardScaler + LogisticRegression`

评价指标：

- Accuracy
- Precision
- Recall
- F1
- ROC AUC

## 6. 输出结果

主要输出：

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

## 7. 局限性

- 默认新闻情绪来自标题，不分析正文。
- 默认样例数据是合成数据。
- 真实新闻 API 需要使用者或开发者按供应商自行扩展。
- 回测是研究级简化回测，不包含停牌、涨跌停、成交额容量、滑点细节等实盘约束。
- 因子未做行业中性化、市值中性化、去极值等更严格处理。

## 8. 免责声明

本项目仅用于研究、学习和工程演示，不构成投资建议。任何回测或模型结果都不能保证未来收益。
