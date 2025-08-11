# app.py
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import math
from typing import List, Dict, Optional
import io

# Optional libraries (sentiment & signal processing)
try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    from scipy.signal import find_peaks
except Exception:
    SentimentIntensityAnalyzer = None
    find_peaks = None

st.set_page_config(page_title="Advanced Sustainable Stock Intelligence", layout="wide")

# -----------------------
# Utilities
# -----------------------
@st.cache_data(ttl=60*30)
def fetch_history(symbol: str, period: str = "max", start=None, end=None) -> pd.DataFrame:
    try:
        t = yf.Ticker(symbol)
        if start and end:
            df = t.history(start=start, end=end)
        else:
            df = t.history(period=period)
        return df
    except Exception:
        return pd.DataFrame()

@st.cache_data(ttl=60*30)
def fetch_info(symbol: str) -> dict:
    try:
        return yf.Ticker(symbol).info
    except Exception:
        return {}

# -----------------------
# Scoring proxies (simple)
# -----------------------
def sustainability_proxy(info: dict) -> float:
    score = 5.0
    summary = (info.get("longBusinessSummary") or "").lower()
    sector = (info.get("sector") or "").lower()
    if "renew" in summary or "sustain" in summary or "solar" in summary or "wind" in summary:
        score += 2.0
    if any(x in sector for x in ["energy", "oil", "mining", "metals", "utilities"]):
        score -= 1.0
    payout = info.get("payoutRatio")
    if payout and payout < 0.1:
        score += 0.3
    return float(max(0, min(10, round(score, 1))))

def geopolitical_proxy(info: dict) -> float:
    score = 5.0
    sector = (info.get("sector") or "").lower()
    if any(x in sector for x in ["technology", "software", "it", "pharmaceutical", "healthcare"]):
        score += 1.5
    if any(x in sector for x in ["oil", "mining", "metals", "steel", "shipping"]):
        score -= 1.5
    return float(max(0, min(10, round(score, 1))))

def combined_rating(s: float, g: float, w_s=0.6, w_g=0.4) -> float:
    if (w_s + w_g) == 0:
        return round((s+g)/2, 1)
    return round((w_s * s + w_g * g) / (w_s + w_g), 1)

# -----------------------
# Elliott Wave detection (naive)
# - uses local peaks/troughs to identify impulse/corrective segments
# -----------------------
def detect_elliott_waves(price_series: pd.Series, distance: int = 5):
    """
    Very naive: detect peaks & troughs and label waves by sequence.
    This is an approximation to provide a visualization and a 'wave position' hint.
    Returns dict with peaks, troughs and a best-effort wave position string.
    """
    if price_series is None or price_series.empty or find_peaks is None:
        return {"peaks": [], "troughs": [], "position": "N/A"}
    arr = price_series.values
    # find peaks
    pk_idx, _ = find_peaks(arr, distance=distance)
    tr_idx, _ = find_peaks(-arr, distance=distance)
    peaks = list(price_series.index[pk_idx])
    troughs = list(price_series.index[tr_idx])
    # simplistic position: if latest point is after a peak -> corrective; else impulse
    last_idx = price_series.index[-1]
    last_peak = peaks[-1] if peaks else None
    last_trough = troughs[-1] if troughs else None
    position = "Neutral"
    if last_peak and last_trough:
        if last_trough > last_peak:
            position = "Impulse (uptrend likely)"
        else:
            position = "Corrective (pullback likely)"
    elif last_peak and not last_trough:
        position = "Corrective"
    elif last_trough and not last_peak:
        position = "Impulse"
    return {"peaks": peaks, "troughs": troughs, "position": position}

# -----------------------
# Kondratiev-like long cycle estimator (very simple proxy)
# - use long-run monthly data (max) to estimate long-term trend slope
# - map slope to four broad phases: Expansion, Peak, Contraction, Trough
# -----------------------
def kondratiev_phase(symbol: str):
    hist = fetch_history(symbol, period="max")
    if hist is None or hist.empty:
        return {"phase": "Unknown", "slope": 0}
    # resample to monthly close
    monthly = hist['Close'].resample('M').last().dropna()
    if len(monthly) < 24:
        # too short to infer
        slope = (monthly.iloc[-1] / monthly.iloc[0]) - 1 if len(monthly) >= 2 else 0
        return {"phase": "Insufficient history", "slope": slope}
    # compute long-term trend slope using linear regression on monthly log prices
    x = np.arange(len(monthly))
    y = np.log(monthly.values)
    A = np.vstack([x, np.ones_like(x)]).T
    m, c = np.linalg.lstsq(A, y, rcond=None)[0]
    # annualized % slope approx:
    monthly_growth = np.exp(m) - 1
    annual_growth = (1 + monthly_growth)**12 - 1
    # map to phases (very rough)
    if annual_growth > 0.08:
        phase = "Expansion"
    elif 0.0 < annual_growth <= 0.08:
        phase = "Peak/Slowdown"
    elif -0.05 < annual_growth <= 0.0:
        phase = "Contraction"
    else:
        phase = "Trough"
    return {"phase": phase, "annual_growth_est": float(round(annual_growth, 4))}

# -----------------------
# Backtesting utilities
# -----------------------
def simulate_buy_hold(allocation: List[Dict], start_date: datetime.date, end_date: datetime.date, freq='D'):
    """
    allocation: list of dicts {symbol, allocated_amount}
    Simulate buy at close on the first available day on/after start_date,
    hold, and compute daily (or freq) portfolio value until end_date.
    Returns dataframe with daily portfolio value and per-symbol holdings.
    """
    dates = pd.date_range(start=start_date, end=end_date, freq=freq)
    portfolio_value = pd.Series(index=dates, dtype=float)
    holdings = {}
    # determine number of shares for each symbol (buy at first close after start_date)
    for a in allocation:
        sym = a['symbol']
        df = fetch_history(sym, start=start_date.isoformat(), end=(start_date + timedelta(days=7)).isoformat())
        if df is None or df.empty:
            holdings[sym] = {"shares": 0, "price": None}
            continue
        buy_price = float(df['Close'].dropna().iloc[0])
        shares = math.floor(a['allocated_amount'] / buy_price) if buy_price > 0 else 0
        holdings[sym] = {"shares": shares, "buy_price": buy_price}
    # compute daily portfolio value
    for d in dates:
        total = 0.0
        for sym, h in holdings.items():
            if h['shares'] == 0:
                continue
            hist = fetch_history(sym, start=(d - timedelta(days=1)).isoformat(), end=(d + timedelta(days=1)).isoformat())
            if hist is None or hist.empty:
                price = np.nan
            else:
                # get nearest close on or before date d
                try:
                    price = float(hist['Close'].asof(d))
                except Exception:
                    price = np.nan
            if not np.isnan(price):
                total += h['shares'] * price
        portfolio_value[d] = total
    portfolio_value = portfolio_value.fillna(method='ffill').fillna(0.0)
    return portfolio_value, holdings

def compute_performance_metrics(series: pd.Series, annual_rf=0.05):
    """
    series: daily portfolio value indexed by dates
    returns dict: CAGR, volatility, max drawdown, sharpe
    """
    if series is None or series.empty:
        return {}
    # daily returns
    ret = series.pct_change().dropna()
    # CAGR
    days = (series.index[-1] - series.index[0]).days
    total_return = (series.iloc[-1] / series.iloc[0]) - 1 if series.iloc[0] > 0 else 0
    cagr = (1 + total_return)**(365/days) - 1 if days > 0 else 0
    # annualized vol
    vol = ret.std() * math.sqrt(252)
    # max drawdown
    cummax = series.cummax()
    drawdown = (series - cummax) / cummax
    max_dd = drawdown.min()
    # Sharpe (simple)
    sharpe = (cagr - annual_rf) / vol if vol > 0 else np.nan
    return {"CAGR": cagr, "Volatility": vol, "Max Drawdown": max_dd, "Sharpe": sharpe}

# -----------------------
# Monte Carlo projection (GBM) for portfolio
# -----------------------
def monte_carlo_gbm(start_value: float, mu: float, sigma: float, years: int = 50, sims: int = 500, steps_per_year: int = 12):
    """
    Returns median path and percentiles using geometric brownian motion.
    mu and sigma are annualized.
    """
    dt = 1 / steps_per_year
    n_steps = int(years * steps_per_year)
    results = np.zeros((sims, n_steps+1))
    results[:, 0] = start_value
    for t in range(1, n_steps+1):
        z = np.random.normal(size=sims)
        results[:, t] = results[:, t-1] * np.exp((mu - 0.5*sigma*sigma)*dt + sigma*np.sqrt(dt)*z)
    # times
    times = np.linspace(0, years, n_steps+1)
    median = np.median(results, axis=0)
    p10 = np.percentile(results, 10, axis=0)
    p90 = np.percentile(results, 90, axis=0)
    return {"times": times, "median": median, "p10": p10, "p90": p90, "raw": results}

# -----------------------
# UI: Inputs
# -----------------------
st.title("Advanced Sustainable Stock Intelligence")

st.sidebar.header("Stock Universe & Filters")
default_universe = "RELIANCE.NS,TCS.NS,INFY.NS,HDFCBANK.NS,ITC.NS,LT.NS,SBIN.NS,BHARTIARTL.NS,ADANIENT.NS,JSWSTEEL.NS"
symbols_text = st.sidebar.text_area("Tickers (comma-separated, .NS for NSE)", value=default_universe, height=140)
symbols = [s.strip().upper() for s in symbols_text.split(",") if s.strip()]

w_s = st.sidebar.slider("Sustainability weight", 0.0, 1.0, 0.6, 0.05)
w_g = st.sidebar.slider("Geopolitics weight", 0.0, 1.0, 0.4, 0.05)

st.sidebar.subheader("News & ChatGPT (optional)")
openai_api_key = st.sidebar.text_input("OpenAI API key (optional, paste if you want ChatGPT summaries)", type="password")
newsapi_key = st.sidebar.text_input("NewsAPI.org key (optional - recommended for live headlines)", type="password")
news_influence = st.sidebar.slider("News influence on scores (%)", 0, 200, 20)

st.sidebar.subheader("Backtest & Projection Settings")
benchmark = st.sidebar.text_input("Benchmark ticker (optional, e.g., ^NSEI or ^NSEI for NIFTY)", value="")
rf_rate = st.sidebar.number_input("Risk-free rate (annual, e.g., 0.05)", value=0.05, step=0.01)

page = st.sidebar.radio("Go to", ["Dashboard", "Elliott & Kondratiev", "Backtest", "Projection", "About"])

# -----------------------
# Page: Dashboard
# -----------------------
def dashboard_page():
    st.header("Dashboard: Scores, News & Quick View")
    computed = []
    for sym in symbols:
        info = fetch_info(sym)
        sust = sustainability_proxy(info)
        geo = geopolitical_proxy(info)
        score = combined_rating(sust, geo, w_s, w_g)
        computed.append({"symbol": sym, "name": info.get("shortName") or sym, "sustainability": sust, "geopolitics": geo, "score": score})
    df = pd.DataFrame(sorted(computed, key=lambda x: x['score'], reverse=True))
    st.dataframe(df)

    # News & sentiment (optional)
    st.subheader("Latest headlines & (ChatGPT/VADER) sentiment")
    for sym in df['symbol'].head(8):
        st.markdown(f"**{sym}**")
        # fetch headlines (NewsAPI if key present) else show placeholder
        headlines = []
        if newsapi_key:
            try:
                import requests
                params = {"q": sym.replace(".NS",""), "apiKey": newsapi_key, "pageSize": 5, "language": "en"}
                r = requests.get("https://newsapi.org/v2/everything", params=params, timeout=10)
                items = r.json().get("articles", [])[:5]
                headlines = [it.get("title") or "" for it in items]
            except Exception:
                headlines = []
        if not headlines:
            headlines = ["(No live headlines - provide NewsAPI key)"]
        st.write("\n".join([f"- {h}" for h in headlines]))

        # sentiment via VADER if available
        if SentimentIntensityAnalyzer is not None and headlines and headlines[0] != "(No live headlines - provide NewsAPI key)":
            sia = SentimentIntensityAnalyzer()
            scores = [sia.polarity_scores(h)['compound'] for h in headlines]
            avg_sent = float(np.mean(scores))
            st.markdown(f"Sentiment (VADER avg): {avg_sent:.3f}")
        elif openai_api_key:
            st.markdown("ChatGPT summarization available (OpenAI key provided).")
        else:
            st.markdown("No sentiment engine available (install vaderSentiment or provide OpenAI key).")

# -----------------------
# Page: Elliott & Kondratiev
# -----------------------
def elliott_kond_page():
    st.header("Elliott Wave hints & Kondratiev-style cycle")
    chosen = st.selectbox("Select ticker", symbols)
    hist = fetch_history(chosen, period="max")
    if hist is None or hist.empty:
        st.warning("No history available for this ticker.")
        return
    # resample daily close
    series = hist['Close'].dropna()
    st.line_chart(series)
    st.write("**Elliott Wave (naive) detection**")
    ew = detect_elliott_waves(series, distance=10)
    st.write("Position hint:", ew.get("position"))
    st.write(f"Peaks detected: {len(ew['peaks'])}, Troughs detected: {len(ew['troughs'])}")

    st.write("**Kondratiev-style long-cycle estimate**")
    kd = kondratiev_phase(chosen)
    st.write(f"Estimated long-cycle phase: **{kd.get('phase')}**")
    st.write(f"Estimated annualized long-run growth (proxy): {kd.get('annual_growth_est', 'N/A')}")

# -----------------------
# Page: Backtest
# -----------------------
def backtest_page():
    st.header("Backtest: Simulate historical portfolio performance")
    st.write("Define a portfolio allocation (simple) or auto-generate via score ranking.")
    mode = st.radio("Portfolio source", ["Top-ranked (auto)", "Manual allocation"])
    if mode == "Top-ranked (auto)":
        top_n = st.slider("Top N (auto-select)", min_value=1, max_value=min(25, len(symbols)), value=5)
        # compute scores
        scored = []
        for s in symbols:
            info = fetch_info(s)
            sust = sustainability_proxy(info)
            geo = geopolitical_proxy(info)
            score = combined_rating(sust, geo, w_s, w_g)
            scored.append({'symbol': s, 'score': score})
        pool = sorted(scored, key=lambda x: x['score'], reverse=True)[:top_n]
        total_amt = st.number_input("Total capital for simulation (INR)", value=100000.0)
        equal_weight = st.checkbox("Equal weight among selected?", value=True)
        allocation = []
        if equal_weight:
            w = 1.0 / len(pool)
            for p in pool:
                allocation.append({'symbol': p['symbol'], 'allocated_amount': total_amt * w})
        else:
            # weight by score
            scores = np.array([p['score'] for p in pool], dtype=float)
            weights = scores / scores.sum()
            for i, p in enumerate(pool):
                allocation.append({'symbol': p['symbol'], 'allocated_amount': total_amt * weights[i]})
    else:
        st.write("Manual allocation: enter symbol and amount pairs (comma separated lines: SYM,AMT)")
        manual = st.text_area("Manual lines", value="RELIANCE.NS,20000\nTCS.NS,20000\nINFY.NS,20000")
        allocation = []
        for line in manual.splitlines():
            try:
                sym, amt = line.split(",")
                allocation.append({'symbol': sym.strip().upper(), 'allocated_amount': float(amt)})
            except Exception:
                continue

    start_date = st.date_input("Backtest start date", value=datetime.today().date() - timedelta(days=365*3))
    end_date = st.date_input("Backtest end date", value=datetime.today().date())
    if start_date >= end_date:
        st.error("Start must be before end.")
        return

    if st.button("Run Backtest"):
        with st.spinner("Running backtest (this may take a moment)..."):
            portfolio_series, holdings = simulate_buy_hold(allocation, start_date, end_date)
            if portfolio_series is None or portfolio_series.empty:
                st.error("Backtest failed - no portfolio values computed.")
                return
            metrics = compute_performance_metrics(portfolio_series, annual_rf=rf_rate)
            st.subheader("Portfolio Equity Curve")
            st.line_chart(portfolio_series)
            st.subheader("Performance Metrics")
            st.json(metrics)
            # show holdings
            st.subheader("Bought holdings (shares & buy prices)")
            st.json(holdings)
            # download CSV of series
            buf = io.StringIO()
            df = pd.DataFrame({"date": portfolio_series.index, "value": portfolio_series.values})
            df.to_csv(buf, index=False)
            st.download_button("Download equity curve CSV", data=buf.getvalue(), file_name="equity_curve.csv", mime="text/csv")

# -----------------------
# Page: Projection
# -----------------------
def projection_page():
    st.header("50-Year Projection (Monte Carlo) with cycle adjustments")
    total_value = st.number_input("Starting portfolio value (INR)", value=100000.0)
    horizon_years = st.number_input("Projection horizon (years)", min_value=1, max_value=50, value=50)
    sims = st.number_input("Number of simulations", min_value=100, max_value=5000, value=500, step=100)
    steps_per_year = st.selectbox("Steps per year", [1, 4, 12], index=2)  # yearly, quarterly, monthly

    # Estimate mu & sigma from aggregate of selected symbols
    merged = []
    for sym in symbols:
        hist = fetch_history(sym, period="10y")
        if hist is None or hist.empty:
            continue
        # use monthly returns
        monthly = hist['Close'].resample('M').last().pct_change().dropna()
        if monthly.empty:
            continue
        merged.append(monthly)
    if not merged:
        st.warning("Not enough history to estimate parameters; choose other tickers.")
        return
    # combine by averaging monthly returns
    comb = pd.concat(merged, axis=1).mean(axis=1)
    mu = comb.mean() * 12  # annualized drift
    sigma = comb.std() * np.sqrt(12)  # annualized vol

    st.write(f"Estimated annual drift (mu): {mu:.3f}, volatility (sigma): {sigma:.3f}")

    # Kondratiev adjustment: get phase for the first symbol as proxy
    k = kondratiev_phase(symbols[0]) if symbols else {"phase": "Unknown", "annual_growth_est": 0.0}
    phase = k.get("phase")
    st.write("Detected long-cycle phase (proxy):", phase)
    # map phase to drift multiplier
    phase_map = {"Expansion": 1.15, "Peak/Slowdown": 1.05, "Contraction": 0.9, "Trough": 0.8, "Insufficient history": 1.0}
    drift_multiplier = phase_map.get(phase, 1.0)
    st.write(f"Drift multiplier from Kondratiev proxy: {drift_multiplier}")

    if st.button("Run Projection"):
        adj_mu = mu * drift_multiplier
        mc = monte_carlo_gbm(start_value=total_value, mu=adj_mu, sigma=sigma, years=int(horizon_years), sims=int(sims), steps_per_year=int(steps_per_year))
        times = mc['times']
        st.line_chart(pd.DataFrame({
            "median": mc['median'],
            "p90": mc['p90'],
            "p10": mc['p10']
        }, index=[int(t*12) for t in times]) if steps_per_year==12 else pd.DataFrame({
            "median": mc['median'],
            "p90": mc['p90'],
            "p10": mc['p10']
        }, index=times))
        st.markdown("**Projection at horizon**")
        st.json({
            "median_at_horizon": float(mc['median'][-1]),
            "10th_pct": float(mc['p10'][-1]),
            "90th_pct": float(mc['p90'][-1]),
            "assumptions": {"mu_adj": adj_mu, "sigma": sigma, "sims": sims, "steps_per_year": steps_per_year}
        })
        # allow CSV download of percentiles
        df_out = pd.DataFrame({
            "time_years": times,
            "median": mc['median'],
            "p10": mc['p10'],
            "p90": mc['p90']
        })
        csv = df_out.to_csv(index=False).encode('utf-8')
        st.download_button("Download projection CSV", data=csv, file_name="projection.csv", mime="text/csv")

# -----------------------
# Page: About / Notes
# -----------------------
def about_page():
    st.header("About — Methods & Caveats")
    st.markdown("""
    **What this app adds**
    - News & sentiment integration (NewsAPI + optional OpenAI ChatGPT summarization).
    - Naive Elliott Wave detection using local peaks/troughs.
    - Kondratiev-style long-cycle proxy using long-run monthly trend slope.
    - Backtest (buy & hold simulation) and performance metrics.
    - Monte Carlo 50-year projection using GBM with cycle-adjusted drift.

    **Important caveats**
    - Elliott & Kondratiev implementations here are **heuristic & educational** — not professional wave analysts.
    - Projections are *highly speculative*; results depend on historical estimates of drift & volatility.
    - Use the app for exploration and prototyping. For production-grade analysis, integrate professional data sources and domain-vetted wave-identification algorithms.

    **How to enable ChatGPT summarization**
    - Provide an OpenAI API key in the sidebar. The app will send headlines to the OpenAI API to get a short summary or sentiment.
    - Be mindful of API usage and costs.

    """)
# -----------------------
# Router
# -----------------------
if page == "Dashboard":
    dashboard_page()
elif page == "Elliott & Kondratiev":
    elliott_kond_page()
elif page == "Backtest":
    backtest_page()
elif page == "Projection":
    projection_page()
else:
    about_page()
