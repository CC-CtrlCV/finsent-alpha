# FinSent Alpha 因子研究报告

## 项目概览

- 研究目标：把金融新闻情绪转化为日频 Alpha 因子，并检验其对未来超额收益的预测能力。
- 数据模式：`sample`
- 新闻来源：`synthetic_sample`
- 股票池：`config/universe.csv`
- 时间范围：2023-01-01 至 2024-12-31
- 情绪模型：lexicon
- 交易成本：单边 10.0 bps

## 数据规模

- 行情记录：8,874
- 原始新闻：3,729
- 清洗后新闻：3,724
- 建模样本：8,352

## IC 检验

```text
                 factor  ic_mean  ic_std    icir  ic_positive_rate  rank_ic_mean  rank_ic_std  rank_icir  rank_ic_positive_rate  observations
       sentiment_mean_z   0.0665  0.2458  0.2705            0.6158        0.0676       0.2498     0.2706                 0.6139           518
        sentiment_alpha   0.0651  0.2455  0.2651            0.6161        0.0512       0.2616     0.1957                 0.5758           521
sentiment_momentum_5d_z   0.0342  0.2641  0.1294            0.5481        0.0292       0.2682     0.1090                 0.5346           520
           news_count_z   0.0163  0.2494  0.0654            0.5481        0.0185       0.2570     0.0720                 0.5365           520
       negative_ratio_z  -0.0451  0.2487 -0.1812            0.4304       -0.0445       0.2530    -0.1760                 0.4325           474
    negative_shock_5d_z  -0.0542  0.2536 -0.2137            0.4335       -0.0524       0.2530    -0.2073                 0.4374           519
```

## 分组收益

```text
          quantile  mean_return  positive_rate
                 1      -0.0012         0.4462
                 2       0.0001         0.5173
                 3       0.0001         0.5192
                 4       0.0002         0.5019
                 5       0.0018         0.5788
Q_high_minus_Q_low       0.0031         0.5769
```

## 因子衰减

```text
         factor  ic_mean  ic_std   icir  ic_positive_rate  rank_ic_mean  rank_ic_std  rank_icir  rank_ic_positive_rate  observations  horizon
sentiment_alpha   0.0651  0.2455 0.2651            0.6161        0.0512       0.2616     0.1957                 0.5758           521        1
sentiment_alpha   0.0914  0.2644 0.3455            0.6518        0.0671       0.2609     0.2572                 0.6015           517        5
```

## 多空回测

```text
total_return: 1.2900
annual_return: 0.4930
annual_volatility: 0.2468
sharpe: 1.9975
max_drawdown: -0.1673
win_rate: 0.5528
daily_mean: 0.0017
avg_turnover: 1.4101
total_cost: 0.7347
```

## 多头增强回测

```text
total_return: 0.8823
annual_return: 0.3579
annual_volatility: 0.2437
sharpe: 1.4684
max_drawdown: -0.2191
win_rate: 0.5355
daily_mean: 0.0013
excess_annual_return: 0.3407
information_ratio: 1.8861
avg_turnover: 0.7450
```

## 模型对比

```text
 accuracy  precision  recall     f1  roc_auc              feature_set  n_features  train_rows  test_rows
   0.5281     0.5243  0.5197 0.5220   0.5360           sentiment_only          10        6240       2096
   0.5177     0.5139  0.4995 0.5066   0.5317 technical_plus_sentiment          20        6240       2096
   0.5043     0.5000  0.4841 0.4919   0.5048           technical_only          10        6240       2096
```

## 输出文件

- 因子表：`data/features/model_dataset.csv`
- IC 明细：`reports/daily_ic.csv`
- 回测曲线：`reports/long_short_curve.csv`
- 模型指标：`reports/model_metrics.csv`
- 图表目录：`reports/figures/`
