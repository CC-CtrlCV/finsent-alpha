# FinSent Alpha 操作说明文档

## 1. 下载项目

```bash
git clone <repo-url>
cd <repo-folder>
```

如果你是直接下载 zip，解压后进入项目根目录即可。

项目根目录应包含：

```text
README.md
environment.yml
requirements.txt
app/
config/
data/
scripts/
src/
tests/
```

## 2. 环境配置

推荐使用 Conda。

```bash
conda env create -f environment.yml
conda activate finsent-alpha
```

如果环境已经存在：

```bash
conda activate finsent-alpha
python -m pip install -r requirements.txt
```

如果不使用 Conda，也可以用 Python venv。

Windows PowerShell：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

macOS/Linux：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

可选依赖：

```bash
python -m pip install -r requirements-optional.txt
```

可选依赖用于：

- yfinance 真实行情下载
- FinBERT 情绪模型
- LightGBM 模型
- HTTP 新闻源扩展

## 3. 一键运行样例数据

```bash
python scripts/run_demo.py
```

该命令会：

1. 生成样例行情和新闻
2. 清洗新闻
3. 做情绪打分
4. 构建因子表
5. 做 IC 和分组收益分析
6. 跑多空和多头增强回测
7. 训练机器学习模型
8. 生成图表和报告

运行完成后查看：

```text
reports/factor_report.md
reports/figures/
data/features/model_dataset.csv
```

## 4. 启动前端页面

运行 pipeline 后启动：

```bash
streamlit run app/streamlit_app.py
```

浏览器打开：

```text
http://localhost:8501
```

如果你想指定地址和端口：

```bash
python -m streamlit run app/streamlit_app.py --server.address 127.0.0.1 --server.port 8501
```

## 5. 运行真实 CSV 数据

### 5.1 行情数据放在哪里

建议放在：

```text
data/raw/price_daily.csv
```

必须包含列：

```text
date,ticker,open,high,low,close,adj_close,volume
```

示例：

```csv
date,ticker,open,high,low,close,adj_close,volume
2024-01-02,AAPL,185.64,188.44,183.89,185.15,185.15,82488700
2024-01-02,SPY,472.16,473.67,470.49,472.65,472.65,123623700
```

注意：行情文件必须包含配置里的市场基准代码，默认是 `SPY`。

### 5.2 新闻数据放在哪里

建议放在：

```text
data/raw/news_raw.csv
```

必须包含列：

```text
ticker,title,published_at
```

可选列：

```text
news_id,source,url
```

示例：

```csv
news_id,ticker,title,published_at,source,url
1,AAPL,AAPL beats earnings estimates as revenue growth accelerates,2024-01-03T14:30:00Z,VendorName,https://example.com/aapl-news
2,MSFT,MSFT raises full-year outlook after strong demand,2024-01-03T16:00:00Z,VendorName,https://example.com/msft-news
```

`published_at` 建议使用 UTC 时间，格式类似：

```text
2024-01-03T14:30:00Z
```

### 5.3 用真实 CSV 运行

```bash
python scripts/run_demo.py --data-mode file --price-file data/raw/price_daily.csv --news-file data/raw/news_raw.csv
```

## 6. 下载真实行情

安装可选依赖：

```bash
python -m pip install -r requirements-optional.txt
```

下载行情：

```bash
python scripts/download_prices.py --output data/raw/price_daily.csv
```

该脚本会读取：

- `config/default_config.json`
- `config/universe.csv`

并下载：

- `market_ticker`，默认 `SPY`
- 股票池里的所有 ticker

## 7. 常用参数

主入口：

```bash
python scripts/run_demo.py [options]
```

可用参数：

```text
--config config/default_config.json
--universe config/universe.csv
--data-mode sample|file
--price-file data/raw/price_daily.csv
--news-file data/raw/news_raw.csv
--sentiment-mode lexicon|auto|finbert
--local-files-only
```

示例：

```bash
python scripts/run_demo.py --sentiment-mode lexicon
```

```bash
python scripts/run_demo.py --sentiment-mode auto
```

```bash
python scripts/run_demo.py --data-mode file --price-file data/raw/price_daily.csv --news-file data/raw/news_raw.csv
```

## 8. 修改配置

主要配置文件：

```text
config/default_config.json
```

字段说明：

```text
project_name: 项目名称
start_date: 研究开始日期
end_date: 研究结束日期
market_ticker: 市场基准 ticker
target_horizons: 未来收益预测周期，例如 [1, 5]
market_close_hour_utc: 市场收盘小时，UTC 时间
transaction_cost_bps: 单边交易成本，单位 bps
top_quantile: 回测选股比例，例如 0.2
random_seed: 样例数据随机种子
raw_dir: 原始数据目录
processed_dir: 清洗后数据目录
feature_dir: 特征数据目录
report_dir: 报告目录
figure_dir: 图表目录
```

股票池文件：

```text
config/universe.csv
```

至少需要：

```text
ticker
```

可选：

```text
sector
```

## 9. 运行测试

```bash
pytest
```

如果想指定 Python：

```bash
python -m pytest
```

## 10. 常见问题

### 运行后前端提示没有数据

先运行：

```bash
python scripts/run_demo.py
```

### 真实数据运行时报缺少市场基准

检查 `data/raw/price_daily.csv` 是否包含 `config/default_config.json` 里的 `market_ticker`，默认是 `SPY`。

### FinBERT 下载失败

使用离线词典模式：

```bash
python scripts/run_demo.py --sentiment-mode lexicon
```

或者提前安装并缓存 Hugging Face 模型，再使用：

```bash
python scripts/run_demo.py --sentiment-mode auto --local-files-only
```

### 中文报告在终端显示乱码

报告文件本身是 UTF-8。Windows 终端可能显示编码不一致，请用 VS Code、PyCharm 或浏览器打开 `reports/factor_report.md`。
