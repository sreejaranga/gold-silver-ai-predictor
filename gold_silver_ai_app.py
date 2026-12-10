"""
Gold & Silver AI Price Predictor
Run:  pip install streamlit yfinance pandas scikit-learn
      streamlit run gold_silver_ai_app.py
"""
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

TICKERS = {"Gold": "GC=F", "Silver": "SI=F"}  # COMEX futures, USD per troy ounce


@st.cache_data(ttl=3600)
def load(ticker: str) -> pd.Series:
    df = yf.download(ticker, period="5y", auto_adjust=True, progress=False)
    return df["Close"].squeeze().dropna()


def make_features(close: pd.Series) -> pd.DataFrame:
    r = close.pct_change()
    f = pd.DataFrame(index=close.index)
    for n in (1, 2, 3, 5, 10):
        f[f"ret{n}"] = close.pct_change(n)
    f["sma_ratio"] = close.rolling(5).mean() / close.rolling(20).mean()
    f["vol10"] = r.rolling(10).std()
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    f["rsi"] = 100 - 100 / (1 + gain / loss)
    return f


def train(close: pd.Series):
    X = make_features(close)
    next_ret = close.pct_change().shift(-1)
    data = X.join(next_ret.rename("y")).dropna()
    split = int(len(data) * 0.8)  # time-based split, no shuffling
    tr, te = data.iloc[:split], data.iloc[split:]
    cols = X.columns
    reg = RandomForestRegressor(300, min_samples_leaf=5, random_state=42, n_jobs=-1)
    clf = RandomForestClassifier(300, min_samples_leaf=5, random_state=42, n_jobs=-1)
    reg.fit(tr[cols], tr["y"])
    clf.fit(tr[cols], tr["y"] > 0)
    acc = (clf.predict(te[cols]) == (te["y"] > 0)).mean()
    base = max((te["y"] > 0).mean(), 1 - (te["y"] > 0).mean())
    # refit on all data for live use
    reg.fit(data[cols], data["y"])
    clf.fit(data[cols], data["y"] > 0)
    return reg, clf, cols, acc, base


def forecast(close: pd.Series, reg, cols, days: int = 7) -> pd.Series:
    s = close.copy()
    for _ in range(days):
        x = make_features(s).iloc[[-1]][cols]
        nxt = s.iloc[-1] * (1 + reg.predict(x)[0])
        s.loc[s.index[-1] + pd.offsets.BDay(1)] = nxt
    return s.iloc[-days:]


st.set_page_config(page_title="Gold & Silver AI", page_icon="🪙")
st.title("🪙 Gold & Silver AI Predictor")
metal = st.radio("Metal", list(TICKERS), horizontal=True)
close = load(TICKERS[metal])
today, yday = close.iloc[-1], close.iloc[-2]

c1, c2, c3 = st.columns(3)
c1.metric("Latest close", f"${today:,.2f}", f"{today - yday:+.2f}")
c2.metric("Previous close", f"${yday:,.2f}")
c3.metric("Change", f"{(today / yday - 1) * 100:+.2f}%")

with st.spinner("Training model..."):
    reg, clf, cols, acc, base = train(close)

x_now = make_features(close).iloc[[-1]][cols]
p_up = clf.predict_proba(x_now)[0][1]
direction = "📈 INCREASE" if p_up >= 0.5 else "📉 DECREASE"
st.subheader(f"Tomorrow: {direction}")
st.write(f"Probability of rise: **{p_up:.0%}**")
st.caption(f"Backtest direction accuracy: {acc:.1%} (always-guess-majority baseline: {base:.1%})")

fc = forecast(close, reg, cols, 7)
st.subheader("Past (1 year) + next 7 business days")
hist = close.iloc[-252:].rename("Past")
chart = pd.concat([hist, fc.rename("Forecast")], axis=1)
st.line_chart(chart)
st.dataframe(fc.rename("Predicted price (USD)").round(2))
st.warning("Educational project only. Markets are noisy; this is not financial advice.")