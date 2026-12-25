import time
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from engine import fetch_klines, add_indicators, train_and_validate, latest_snapshot, research_probability

st.set_page_config(page_title="BTC Market Intelligence", page_icon="₿", layout="wide")

st.markdown("""
<style>
.stApp {background: radial-gradient(circle at 15% 0%, #17243b 0%, #080d18 48%, #060910 100%); color:#edf3ff;}
[data-testid="stSidebar"] {background:#0b1322;}
.block-container {padding-top:1.1rem; max-width:1600px;}
h1,h2,h3 {color:#eef5ff;}
.metric-card {background:linear-gradient(145deg,#14233a,#0d1728);border:1px solid #263b59;
 border-radius:14px;padding:14px 16px;min-height:104px;}
.metric-label {font-size:12px;color:#9db0ca;text-transform:uppercase;letter-spacing:1px;}
.metric-value {font-size:25px;font-weight:750;color:#f4f8ff;margin-top:7px;}
.metric-sub {font-size:12px;color:#8fa4c2;margin-top:3px;}
.panel {background:linear-gradient(150deg,rgba(20,34,55,.96),rgba(10,17,30,.98));
 border:1px solid #263b59;border-radius:16px;padding:17px;margin-bottom:12px;}
.signal-up {color:#39df9b;font-weight:800;font-size:27px;}
.signal-down {color:#ff6b78;font-weight:800;font-size:27px;}
.signal-neutral {color:#f5c76a;font-weight:800;font-size:27px;}
.small-muted {color:#91a4c0;font-size:12px;}
div[data-testid="stMetric"] {background:#111e31;border:1px solid #263b59;padding:12px;border-radius:12px;}
.stButton>button {border-radius:10px;background:#1c9b70;color:white;border:0;}
</style>
""", unsafe_allow_html=True)

st.title("₿ BTC MARKET INTELLIGENCE")
st.caption("LIVE MARKET MONITOR  •  TECHNICAL RESEARCH  •  MODEL VALIDATION")

with st.sidebar:
    st.markdown("## CONTROL CENTER")
    symbol = st.selectbox("Asset", ["BTCUSDT"])
    interval = st.selectbox("Primary timeframe", ["15m", "1m", "5m", "1h"], index=0)
    bars = st.slider("Historical candles", 500, 1500, 1000, 100)
    auto = st.checkbox("Refresh automatically (30 sec)", False)
    st.markdown("---")
    st.markdown("**Research mode**")
    st.caption("Read-only market analytics. No order execution, account connection, or betting instructions.")
    if st.button("Refresh data", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

@st.cache_data(ttl=15)
def load_data(sym, tf, count):
    raw = fetch_klines(symbol=sym, interval=tf, limit=count)
    return add_indicators(raw)

try:
    df = load_data(symbol, interval, bars)
    snap = latest_snapshot(df)
    prob = research_probability(df)
    val = train_and_validate(df, horizon=1)
except Exception as e:
    st.error(f"Market data unavailable: {e}")
    st.info("The dashboard needs internet access to retrieve public BTC spot candles.")
    st.stop()

last_time = df.iloc[-1]["time"]
remaining = max(0, int((last_time.timestamp() + {"1m":60,"5m":300,"15m":900,"1h":3600}[interval]) - time.time()))
mins, secs = divmod(remaining, 60)

top = st.columns([1.3,1,1,1,1])
with top[0]:
    st.markdown(f'<div class="metric-card"><div class="metric-label">BTC / USDT</div><div class="metric-value">${snap["close"]:,.2f}</div><div class="metric-sub">Last candle: {last_time.strftime("%H:%M:%S UTC")}</div></div>', unsafe_allow_html=True)
with top[1]:
    st.markdown(f'<div class="metric-card"><div class="metric-label">RSI (14)</div><div class="metric-value">{snap["rsi"]:.1f}</div><div class="metric-sub">Momentum oscillator</div></div>', unsafe_allow_html=True)
with top[2]:
    st.markdown(f'<div class="metric-card"><div class="metric-label">ATR</div><div class="metric-value">{snap["atr_pct"]:.3f}%</div><div class="metric-sub">Volatility estimate</div></div>', unsafe_allow_html=True)
with top[3]:
    st.markdown(f'<div class="metric-card"><div class="metric-label">Candle clock</div><div class="metric-value">{mins:02d}:{secs:02d}</div><div class="metric-sub">{interval} candle window</div></div>', unsafe_allow_html=True)
with top[4]:
    st.markdown(f'<div class="metric-card"><div class="metric-label">Model test</div><div class="metric-value">{val["accuracy"]:.1%}</div><div class="metric-sub">Chronological holdout accuracy</div></div>', unsafe_allow_html=True)

left, right = st.columns([1.65,1], gap="large")
with left:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.subheader(f"PRICE ACTION  /  {interval}")
    fig = go.Figure()
    fig.add_trace(go.Candlestick(x=df.time, open=df.open, high=df.high, low=df.low, close=df.close, name="BTC"))
    fig.add_trace(go.Scatter(x=df.time, y=df.ema9, name="EMA 9", line=dict(width=1.4)))
    fig.add_trace(go.Scatter(x=df.time, y=df.ema21, name="EMA 21", line=dict(width=1.4)))
    fig.update_layout(height=480, template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(5,12,22,0.7)", xaxis_rangeslider_visible=False,
        margin=dict(l=5,r=5,t=10,b=5), legend=dict(orientation="h", y=1.04))
    st.plotly_chart(fig, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

with right:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.subheader("AI MARKET READOUT")
    trend_class = "signal-up" if "Upward" in snap["trend"] else ("signal-down" if "Downward" in snap["trend"] else "signal-neutral")
    st.markdown(f'<div class="{trend_class}">{snap["trend"].upper()}</div>', unsafe_allow_html=True)
    st.caption("Descriptive trend state from EMA alignment — not a forecast.")
    st.markdown("---")
    st.markdown("**Statistical research estimate · next candle**")
    st.metric("Model probability of positive return", f'{prob["up_probability"]:.1%}')
    st.metric("Model probability of non-positive return", f'{1-prob["up_probability"]:.1%}')
    st.progress(float(prob["up_probability"]))
    st.caption("Experimental logistic-regression estimate. It is not calibrated for real-world decisions and may be wrong.")
    st.markdown("---")
    st.markdown("**Market conditions**")
    st.write(f'• RSI condition: **{snap["rsi_state"]}**')
    st.write(f'• MACD: **{snap["macd_state"]}**')
    st.write(f'• Price vs VWAP: **{snap["vwap_state"]}**')
    st.write(f'• Volatility: **{snap["volatility_state"]}**')
    st.markdown('</div>', unsafe_allow_html=True)

c1,c2 = st.columns(2, gap="large")
with c1:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.subheader("MODEL VALIDATION")
    v1,v2,v3 = st.columns(3)
    v1.metric("Accuracy", f'{val["accuracy"]:.1%}')
    v2.metric("Balanced accuracy", f'{val["balanced_accuracy"]:.1%}')
    v3.metric("Brier score", f'{val["brier"]:.4f}')
    st.caption(f'{val["n_test"]:,} chronological holdout observations. Brier score: lower is better. Compare against simple baselines before trusting the model.')
    st.markdown('</div>', unsafe_allow_html=True)
with c2:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.subheader("INDICATOR MONITOR")
    st.dataframe(df[["time","close","volume","rsi","macd","vwap","atr_pct"]].tail(10),
                 use_container_width=True, hide_index=True)
    st.markdown('</div>', unsafe_allow_html=True)

st.caption("Data: Binance public spot candles. The latest candle may be incomplete. Research prototype only; excludes execution, fees, slippage, latency, and event-contract pricing.")
if auto:
    time.sleep(30)
    st.rerun()
