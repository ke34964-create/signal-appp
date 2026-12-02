import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import yfinance as yf

st.set_page_config(page_title="Signals", layout="wide")
st.title("Observation Signals")

symbol = st.sidebar.text_input("NSE Symbol", "TRENT").upper().strip()
iv = st.sidebar.selectbox("Timeframe (min)", [1, 2, 3, 5, 15], index=3)
atr_len = st.sidebar.number_input("ATR length", 1, 50, 10)
factor = st.sidebar.number_input("Supertrend factor", 0.5, 10.0, 3.0, 0.1)
ema_len = st.sidebar.number_input("EMA filter", 5, 200, 50)
use_ema = st.sidebar.checkbox("Use EMA filter", True)
sl_mult = st.sidebar.number_input("SL (x ATR)", 0.2, 5.0, 1.0, 0.1)
R = [0.4, 1.0, 1.5, 2.0, 2.5]


@st.cache_data(ttl=60)
def load(sym, iv):
    base = "1m" if iv < 5 else "5m"
    days = "5d" if base == "1m" else "10d"
    df = yf.download(sym + ".NS", period=days, interval=base, progress=False)
    if df.empty:
        return df
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(1)
    df.index = df.index.tz_convert("Asia/Kolkata")
    df = df[["Open", "High", "Low", "Close"]]
    if iv not in (1, 5):
        df = df.resample(f"{iv}min").agg(
            {"Open": "first", "High": "max", "Low": "min", "Close": "last"}
        ).dropna()
    return df


def indicator(df):
    h, l, c = df.High, df.Low, df.Close
    pc = c.shift()
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / atr_len, adjust=False).mean()
    hl2 = (h + l) / 2
    ub = (hl2 + factor * atr).values
    lb = (hl2 - factor * atr).values
    cv = c.values
    fu, fl = ub.copy(), lb.copy()
    d = np.ones(len(df))
    for i in range(1, len(df)):
        fu[i] = ub[i] if ub[i] < fu[i-1] or cv[i-1] > fu[i-1] else fu[i-1]
        fl[i] = lb[i] if lb[i] > fl[i-1] or cv[i-1] < fl[i-1] else fl[i-1]
        if d[i-1] == -1 and cv[i] > fu[i-1]:
            d[i] = 1
        elif d[i-1] == 1 and cv[i] < fl[i-1]:
            d[i] = -1
        else:
            d[i] = d[i-1]
    df = df.copy()
    df["atr"] = atr
    ema = c.ewm(span=ema_len, adjust=False).mean()
    chg = pd.Series(d, index=df.index).diff()
    df["buy"] = (chg > 0) & ((c > ema) | (not use_ema))
    df["sell"] = (chg < 0) & ((c < ema) | (not use_ema))
    return df


def signals(df):
    rows = []
    for t, r in df[df.buy | df.sell].iterrows():
        s = 1 if r.buy else -1
        risk = r.atr * sl_mult
        e = r.Close
        row = {"Time": t, "Side": "Buy" if s == 1 else "Sell",
               "Entry": round(e, 2), "SL": round(e - s * risk, 2)}
        for i, m in enumerate(R):
            row[f"Lvl {i+1}"] = round(e + s * risk * m, 2)
        rows.append(row)
    return pd.DataFrame(rows)


raw = load(symbol, iv)
if raw.empty:
    st.warning("Data nahi mila. Symbol check karo.")
    st.stop()

df = indicator(raw)
sig = signals(df)

if len(sig):
    last = sig.iloc[-1]
    color = "#0a9a82" if last.Side == "Buy" else "#8B1A5A"
    lv = "<br>".join(f"Ref Lvl {i} @ {last['Lvl ' + str(i)]}" for i in range(1, 6))
    st.markdown(
        f"<div style='background:{color};color:white;padding:12px;border-radius:8px'>"
        f"<b>{last.Side} Observation @ {last.Entry}</b><br>"
        f"Ref SL @ {last.SL}<br>{lv}<br>Time - {last.Time:%I:%M %p}</div>",
        unsafe_allow_html=True)

fig = go.Figure(go.Candlestick(x=df.index, open=df.Open, high=df.High,
                               low=df.Low, close=df.Close))
for _, r in sig.tail(10).iterrows():
    buy = r.Side == "Buy"
    fig.add_trace(go.Scatter(
        x=[r.Time], y=[r.Entry], mode="markers", showlegend=False,
        marker=dict(symbol="triangle-up" if buy else "triangle-down", size=14,
                    color="#0a9a82" if buy else "#c0267a")))
fig.update_layout(height=500, xaxis_rangeslider_visible=False, template="plotly_dark")
st.plotly_chart(fig, use_container_width=True)
st.dataframe(sig.iloc[::-1], use_container_width=True)
