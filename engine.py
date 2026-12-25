import requests
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, balanced_accuracy_score, brier_score_loss

BASE = "https://api.binance.com/api/v3/klines"

def fetch_klines(symbol="BTCUSDT", interval="15m", limit=1000):
    r = requests.get(BASE, params={"symbol": symbol, "interval": interval, "limit": limit}, timeout=15)
    r.raise_for_status()
    raw = r.json()
    cols = ["open_time","open","high","low","close","volume","close_time",
            "quote_volume","trades","taker_buy_base","taker_buy_quote","ignore"]
    df = pd.DataFrame(raw, columns=cols)
    for c in ["open","high","low","close","volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    return df[["time","open","high","low","close","volume"]].dropna().reset_index(drop=True)

def add_indicators(df):
    x = df.copy()
    delta = x.close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    x["rsi"] = (100 - 100/(1+rs)).fillna(50)
    x["ema9"] = x.close.ewm(span=9, adjust=False).mean()
    x["ema21"] = x.close.ewm(span=21, adjust=False).mean()
    x["ema50"] = x.close.ewm(span=50, adjust=False).mean()
    fast = x.close.ewm(span=12, adjust=False).mean()
    slow = x.close.ewm(span=26, adjust=False).mean()
    x["macd"] = fast - slow
    x["macd_signal"] = x.macd.ewm(span=9, adjust=False).mean()
    typical = (x.high + x.low + x.close) / 3
    x["vwap"] = (typical*x.volume).cumsum() / x.volume.cumsum().replace(0, np.nan)
    mid = x.close.rolling(20).mean()
    std = x.close.rolling(20).std()
    x["bb_upper"] = mid + 2*std
    x["bb_lower"] = mid - 2*std
    prev = x.close.shift(1)
    tr = pd.concat([(x.high-x.low), (x.high-prev).abs(), (x.low-prev).abs()], axis=1).max(axis=1)
    x["atr"] = tr.rolling(14).mean()
    x["atr_pct"] = 100*x.atr/x.close
    x["return_1"] = x.close.pct_change()
    x["return_3"] = x.close.pct_change(3)
    x["volatility_20"] = x.return_1.rolling(20).std()
    return x

FEATURES = ["rsi","macd","return_1","return_3","atr_pct","volatility_20"]

def train_and_validate(df, horizon=1):
    x = df.copy()
    x["target"] = (x.close.shift(-horizon) > x.close).astype(int)
    x.loc[x.index[-horizon:], "target"] = np.nan
    data = x[FEATURES + ["target"]].replace([np.inf,-np.inf], np.nan).dropna()
    if len(data) < 150:
        raise ValueError("Not enough clean candles for a meaningful holdout test.")
    split = int(len(data)*0.70)
    train, test = data.iloc[:split], data.iloc[split:]
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))
    model.fit(train[FEATURES], train.target.astype(int))
    prob = model.predict_proba(test[FEATURES])[:,1]
    pred = (prob >= 0.5).astype(int)
    return {
        "accuracy": accuracy_score(test.target, pred),
        "balanced_accuracy": balanced_accuracy_score(test.target, pred),
        "brier": brier_score_loss(test.target, prob),
        "n_test": len(test)
    }

def latest_snapshot(df):
    r = df.iloc[-1]
    trend = "Upward EMA alignment" if r.ema9 > r.ema21 > r.ema50 else (
        "Downward EMA alignment" if r.ema9 < r.ema21 < r.ema50 else "Mixed / neutral")
    return {
        "close": float(r.close), "rsi": float(r.rsi), "trend": trend, "atr_pct": float(r.atr_pct),
        "rsi_state": "High momentum" if r.rsi >= 60 else ("Low momentum" if r.rsi <= 40 else "Middle range"),
        "macd_state": "Positive" if r.macd > r.macd_signal else "Negative",
        "vwap_state": "Above VWAP" if r.close > r.vwap else "Below VWAP",
        "volatility_state": "Elevated" if r.atr_pct > df.atr_pct.tail(100).median() else "Below recent median"
    }

def research_probability(df):
    x = df.copy()
    x["target"] = (x.close.shift(-1) > x.close).astype(int)
    x.loc[x.index[-1], "target"] = float("nan")
    data = x[FEATURES + ["target"]].replace([np.inf, -np.inf], np.nan).dropna()
    if len(data) < 150:
        raise ValueError("Not enough candles to estimate an experimental probability.")
    split = int(len(data) * 0.70)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))
    model.fit(data.iloc[:split][FEATURES], data.iloc[:split].target.astype(int))
    latest = x[FEATURES].replace([np.inf, -np.inf], np.nan).dropna().iloc[[-1]]
    return {"up_probability": float(model.predict_proba(latest[FEATURES])[:, 1][0])}
