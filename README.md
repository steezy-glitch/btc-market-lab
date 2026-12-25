# Bitcoin Market Lab (educational)

A Python analytics engine plus Streamlit dashboard for exploring public BTC spot-market data.
It is deliberately limited to research, visualization, and historical model evaluation. It does
not connect to Kalshi, place orders, generate betting instructions, or provide trade signals.

## Run locally

1. Install Python 3.10 or newer.
2. In this folder, create and activate a virtual environment.
3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Start the dashboard:

   ```bash
   streamlit run app.py
   ```

The dashboard retrieves public BTCUSDT candles from Binance. Choose 15m for 15-minute candles.
The endpoint may be unavailable or restricted in some regions.

## What's included

- Candlesticks and EMA overlays
- RSI, MACD, VWAP, Bollinger Bands, ATR, returns, and rolling volatility
- A logistic-regression research baseline using lagged indicators
- Chronological 70/30 holdout evaluation with accuracy, balanced accuracy, and Brier score

## Important limitations

- The displayed latest candle may still be forming.
- A single chronological holdout is a basic baseline, not robust proof of predictive ability.
- The model does not account for fees, slippage, market impact, latency, outages, or regime changes.
- Technical indicators are transformations of past prices and do not establish future direction.
- A probability estimate is only meaningful if calibrated and tested out-of-sample on fresh data.
- This is not financial advice and should not be used to make financial or event-contract decisions.

## Suggested next research upgrades

- Rolling walk-forward validation with multiple test windows
- Probability calibration (isotonic or Platt) and reliability diagrams
- Benchmark against the unconditional up/down base rate
- Compare logistic regression with simple baseline models
- Store timestamped predictions and later score them without overwriting history
- Add exchange redundancy and data-quality / stale-feed alerts


## Dashboard appearance
The Streamlit interface uses a dark market-terminal layout with a live candle chart, market readout, indicator monitor, candle clock, and model validation panel. The model probability is experimental and must not be treated as a reliable forecast.
