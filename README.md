# Ultra-Advanced Market Analysis & Forecasting Tool

This project provides a quant-style, research-grade system for market analysis and stock prediction with both CLI and web UI interfaces.

## What you can use

### 1) Interactive Web Interface (recommended)
A full dashboard lets you run analysis without memorizing command flags.

- Configure ticker, period, interval, and simulation parameters
- Optionally upload offline OHLCV CSV
- View forecasts, risk, backtests, Monte Carlo, and stochastic modeling
- Download full JSON report

Run it with:

```bash
streamlit run ui_dashboard.py
```

### Interface highlights

- Preset modes (**Fast Exploratory / Balanced / Deep Research**)
- Multi-tab workspace (Forecast, Backtest, Risk, Simulations, Features, Report/History)
- Session run history for quick comparison
- Benchmark-relative analytics (alpha/beta/tracking error/information ratio)
- Watchlist ranking engine for multi-asset triage
- One-click JSON export for downstream automation

### 2) CLI Interface
For automation and scripting.

```bash
python market_analysis_tool.py AAPL --period 10y --interval 1d --mc-paths 10000 --mc-days 60 --stress-days 20 --stochastic-paths 5000 --stochastic-days 60 --benchmark SPY --watchlist AAPL,MSFT,NVDA,AMZN,GOOGL --output aapl_report.json
```

Offline CSV mode:

```bash
python market_analysis_tool.py AAPL --input-csv sample_ohlcv.csv --output report.json
```

---

## Core analytics capabilities

- **Multi-horizon forecasting**: predicts **1-day, 5-day, and 10-day** returns and prices.
- **Dual-model intelligence**:
  - Regression ensemble for expected returns.
  - Classification ensemble for probability of upward movement.
- **Dynamic model weighting** using walk-forward `TimeSeriesSplit` results.
- **Advanced feature engineering**:
  - Momentum/returns (`1,2,5,10,21` day)
  - Trend structure (`SMA/EMA`, spread and price distance factors)
  - Oscillators (`RSI`, `MACD`)
  - Volatility/range (`vol_10/21/63`, `ATR%`, Bollinger position/width)
  - Volume/flow (`volume z-scores`, `OBV`, `OBV slope`)
  - Candle microstructure (`close location`, `body%`, `gap%`)
- **Regime detection** (e.g., `steady_bull`, `persistent_bear`, `risk_off_bear`).
- **Backtesting engine** with:
  - Confidence-aware long/short/flat signals
  - Volatility-targeted position sizing
  - Transaction-cost modeling
  - Performance metrics (annual return/volatility, Sharpe, drawdown, hit rate)
- **Robust risk module**:
  - `VaR(95/99)`, `CVaR(95/99)`
  - max drawdown, Sharpe, Sortino, Calmar, skew, kurtosis
- **Forward distribution modeling**:
  - Block-bootstrap Monte Carlo (more robust than IID normal assumptions)
  - Stress tests (flash crash, selloff, risk-on, whipsaw)
- **Stochastic process modeling**:
  - Geometric Brownian Motion (GBM)
  - Ornstein-Uhlenbeck (mean-reverting log-price dynamics)
  - Jump diffusion (Merton-style jumps)
- **Top feature importance** report for explainability.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## CSV format (offline mode)
CSV must include datetime index and columns:

- `Open`
- `High`
- `Low`
- `Close`
- `Volume`

## Output structure (JSON)

- `regime`
- `forecast.h1`, `forecast.h5`, `forecast.h10`
- `cv_metrics`
- `backtest`
- `risk`
- `monte_carlo`
- `stress_test`
- `feature_importance_top_5d`
- `stochastic_modeling`
- `benchmark`
- `watchlist_ranking`
- `investment_score`

## Disclaimer

This tool is for research and educational use only, **not financial advice**.
