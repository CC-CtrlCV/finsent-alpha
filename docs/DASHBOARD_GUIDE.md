# FinSent Alpha 前端页面使用说明

## 1. 页面作用

前端页面基于 Streamlit 构建，用于查看 pipeline 生成的研究结果。它不是独立数据源，必须先运行：

```bash
python scripts/run_demo.py
```

然后启动页面：

```bash
streamlit run app/streamlit_app.py
```

浏览器打开：

```text
http://localhost:8501
```

## 2. 语言切换

页面左侧 sidebar 顶部有语言选项：

```text
中文 / English
```

切换后会影响：

- 股票选择标签
- 图表标题
- 关键表格列名
- 缺少数据时的提示信息

## 3. 股票选择

左侧 sidebar 中的股票选择框用于选择单只股票。

股票列表来自：

```text
data/features/model_dataset.csv
```

如果没有看到股票，请先确认 pipeline 是否成功运行。

## 4. Price and Sentiment / 价格与情绪

该图展示选中股票的两个时间序列：

- `adj_close`：复权收盘价
- `sentiment_alpha`：综合情绪 Alpha 因子

怎么看：

- 情绪因子上升表示新闻情绪和关注度组合后更偏正面。
- 情绪因子下降表示负面比例、负面冲击等因素更强。
- 价格和情绪同图只是辅助观察，不代表因果关系。

## 5. Latest Factor Snapshot / 最新因子快照

该表展示选中股票最近 20 条因子记录。

主要列：

- `date`：日期
- `ticker`：股票代码
- `sentiment_alpha`：综合情绪因子
- `sentiment_mean`：当日新闻平均情绪
- `negative_ratio`：负面新闻比例
- `news_count`：新闻数量

怎么看：

- `news_count` 高表示当日相关新闻较多。
- `negative_ratio` 高表示负面新闻占比高。
- `sentiment_alpha` 综合考虑平均情绪、负面比例、情绪动量、新闻数量和负面冲击。

## 6. IC Summary / IC 汇总

该表来自：

```text
reports/ic_summary.csv
```

重要字段：

- `factor`：因子名称
- `ic_mean`：Pearson IC 平均值
- `icir`：IC 均值除以 IC 标准差
- `rank_ic_mean`：Spearman Rank IC 平均值
- `rank_icir`：Rank ICIR
- `rank_ic_positive_rate`：Rank IC 为正的日期比例
- `observations`：有效日期数量

怎么看：

- `rank_ic_mean` 越高，说明因子横截面排序和未来收益排序越一致。
- `rank_ic_positive_rate` 高于 0.5 表示多数日期方向为正。
- IC 绝对值通常不会很大，稳定性比单日数值更重要。

## 7. Backtest / 回测

该图来自：

```text
reports/long_short_curve.csv
```

展示：

- `equity`：多空策略净值
- `drawdown`：回撤

怎么看：

- `equity` 上升表示策略累计净收益上升。
- `drawdown` 越低表示从历史高点回撤越深。
- 该回测是研究级简化回测，不能直接视为实盘结果。

## 8. Model Metrics / 模型指标

该表来自：

```text
reports/model_metrics.csv
```

比较三类特征组：

- `technical_only`
- `sentiment_only`
- `technical_plus_sentiment`

重要字段：

- `accuracy`
- `precision`
- `recall`
- `f1`
- `roc_auc`
- `n_features`
- `train_rows`
- `test_rows`

怎么看：

- `roc_auc` 高于 0.5 表示模型有一定方向预测能力。
- 比较 `sentiment_only` 和 `technical_only` 可以判断情绪特征是否提供增量信息。
- 样例数据结果只说明流程有效，不代表真实市场表现。

## 9. 页面数据更新

如果你修改了配置或换了真实数据：

1. 重新运行 pipeline：

```bash
python scripts/run_demo.py --data-mode file --price-file data/raw/price_daily.csv --news-file data/raw/news_raw.csv
```

2. 回到浏览器刷新页面。

## 10. 常见问题

### 页面提示需要先运行 demo

说明缺少：

```text
data/features/model_dataset.csv
```

运行：

```bash
python scripts/run_demo.py
```

### 图表为空

检查：

- `data/features/model_dataset.csv` 是否有对应 ticker
- `reports/long_short_curve.csv` 是否存在
- 真实数据是否覆盖配置里的日期范围

### 切换语言后原始指标表仍是英文列名

部分研究输出表直接展示 CSV 原始字段，保留英文是为了方便和代码、文件字段对应。
