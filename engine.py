import io
import json
import os
import urllib.parse
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from sklearn.ensemble import GradientBoostingClassifier

FALLBACK_SYMBOLS = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "ICICIBANK.NS", "INFY.NS",
    "BHARTIARTL.NS", "SBIN.NS", "LICI.NS", "ITC.NS", "HINDUNILVR.NS",
    "LT.NS", "BAJFINANCE.NS", "HCLTECH.NS", "MARUTI.NS", "SUNPHARMA.NS",
    "ADANIENT.NS", "KOTAKBANK.NS", "TITAN.NS", "ONGC.NS", "TMPV.NS",
    "NTPC.NS", "AXISBANK.NS", "ADANIPORTS.NS", "ULTRACEMCO.NS", "COALINDIA.NS",
    "BAJAJFINSV.NS", "POWERGRID.NS", "M&M.NS", "HAL.NS", "BEL.NS",
    "TRENT.NS", "ETERNAL.NS", "JIOFIN.NS", "DLF.NS", "SIEMENS.NS",
    "VBL.NS", "IOC.NS", "TATASTEEL.NS", "INDIGO.NS", "MAZDOCK.NS",
    "KAYNES.NS", "DIXON.NS", "KPITTECH.NS", "NHPC.NS", "RVNL.NS",
    "IRFC.NS", "PFC.NS", "RECLTD.NS", "CHOLAFIN.NS", "POLYCAB.NS"
]


def get_nifty500():
    """Fetches full NSE Nifty 500 symbol list with reliable mirrors."""
    urls = [
        "https://nseindia.com",
        "https://githubusercontent.com",
    ]
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Accept": "text/csv,text/plain,*/*",
        "Referer": "https://nseindia.com",
    }
    for url in urls:
        try:
            resp = requests.get(url, headers=headers, timeout=15)
            if resp.status_code == 200 and "Symbol" in resp.text:
                df = pd.read_csv(io.StringIO(resp.text))
                symbols = []
                for sym in df["Symbol"].dropna().unique():
                    clean = str(sym).strip()
                    if clean and clean != "DUMMYHDLVR":
                        symbols.append(f"{clean}.NS")
                if len(symbols) >= 400:
                    print(f"Loaded {len(symbols)} Nifty 500 symbols.", flush=True)
                    return symbols
        except Exception as e:
            print(f"Symbol fetch warning ({url}): {e}", flush=True)

    print(f"Using fallback list ({len(FALLBACK_SYMBOLS)} symbols).", flush=True)
    return FALLBACK_SYMBOLS


def get_nifty_context():
    """Calculates Nifty 50 trend regime and benchmark dataframe."""
    try:
        nifty_df = yf.Ticker("^NSEI").history(period="1y", interval="1d")
        if nifty_df.empty or len(nifty_df) < 50:
            return pd.DataFrame(), "NEUTRAL", 1.0

        close = nifty_df["Close"]
        curr = float(close.iloc[-1])
        dma20 = float(close.rolling(20).mean().iloc[-1])
        dma50 = float(close.rolling(50).mean().iloc[-1])
        pct_vs_20 = ((curr - dma20) / dma20) * 100

        if curr >= dma20 and curr >= dma50:
            regime = "BULLISH"
            mult = 1.05
        elif curr >= dma50:
            regime = "PULLBACK"
            mult = 0.95
        else:
            regime = "DEFENSIVE"
            mult = 0.85

        label = f"{regime} (Nifty {curr:,.0f}, {pct_vs_20:+.2f}% vs 20-DMA)"
        return nifty_df, label, mult
    except Exception:
        return pd.DataFrame(), "NEUTRAL", 1.0


def score_df(df, ticker, horizon, weights, nifty_df, regime_mult):
    """Scores a single stock DataFrame using technicals + GradientBoosting."""
    if df is None or df.empty or len(df) < 120:
        return None

    data = df.copy()
    data["ret_1d"] = data["Close"].pct_change(1)
    data["ret_5d"] = data["Close"].pct_change(5)
    data["ret_21d"] = data["Close"].pct_change(21)
    data["vol_ratio"] = data["Volume"] / data["Volume"].rolling(20).mean()
    data["dist_sma20"] = (data["Close"] - data["Close"].rolling(20).mean()) / data["Close"].rolling(20).mean()
    data["dist_sma50"] = (data["Close"] - data["Close"].rolling(50).mean()) / data["Close"].rolling(50).mean()
    data["high_20_ratio"] = data["Close"] / data["High"].rolling(20).max()

    delta = data["Close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    data["rsi"] = 100 - (100 / (1 + rs))

    lookahead = 1 if horizon == "day" else 20
    target_gain = 0.025 if horizon == "day" else 0.10
    future_high = data["High"].shift(-1) if lookahead == 1 else data["High"].shift(-1).rolling(lookahead).max()
    data["target"] = ((future_high - data["Close"]) / data["Close"] >= target_gain).astype(int)

    feature_cols = [
        "ret_1d", "ret_5d", "ret_21d", "vol_ratio",
        "dist_sma20", "dist_sma50", "high_20_ratio", "rsi"
    ]
    latest = data.iloc[-1]
    train_df = data.iloc[:-21].dropna(subset=feature_cols + ["target"])

    if len(train_df) < 60 or train_df["target"].nunique() < 2:
        return None

    vol_surge = float(latest["vol_ratio"]) if pd.notna(latest["vol_ratio"]) else 0.0
    if vol_surge < weights.get("min_vol_surge", 1.1):
        return None

    rsi_val = float(latest["rsi"]) if pd.notna(latest["rsi"]) else 50.0
    if not (45 <= rsi_val <= 82):
        return None

    nifty_ret_21d = 0.0
    if nifty_df is not None and not nifty_df.empty and len(nifty_df) >= 22:
        nifty_ret_21d = (
            (float(nifty_df["Close"].iloc[-1]) - float(nifty_df["Close"].iloc[-22]))
            / float(nifty_df["Close"].iloc[-22])
        ) * 100

    stock_ret_21d = (float(latest["ret_21d"]) * 100) if pd.notna(latest["ret_21d"]) else 0.0
    rs_21d = stock_ret_21d - nifty_ret_21d

    # Require positive outperformance vs Nifty during pullback/defensive markets
    if regime_mult < 1.0 and rs_21d < 1.5:
        return None

    model = GradientBoostingClassifier(n_estimators=75, max_depth=3, random_state=42)
    model.fit(train_df[feature_cols], train_df["target"])

    X_live = pd.DataFrame([latest[feature_cols]], columns=feature_cols).fillna(0)
    prob = float(model.predict_proba(X_live)[0][1])
    confidence = int(round(prob * 100))

    if confidence < weights.get("min_confidence", 25):
        return None

    price = float(latest["Close"])
    atr = float((data["High"] - data["Low"]).rolling(14).mean().iloc[-1])
    atr_mult = 1.6 if horizon == "day" else 5.0
    upside_mult = weights.get("upside_multiplier", 1.0) * regime_mult

    target_price = round(price + (atr * atr_mult * upside_mult), 2)
    pred_return_pct = round(((target_price - price) / price) * 100, 2)

    composite_score = (
        (prob * 100 * weights.get("prob_weight", 0.55))
        + (min(vol_surge, 5.0) * 15 * weights.get("vol_weight", 0.25))
        + (max(min(rs_21d, 25.0), -10.0) * 2 * weights.get("rs_weight", 0.20))
    ) * regime_mult

    return {
        "symbol": ticker.replace(".NS", ""),
        "price": round(price, 2),
        "target_price": target_price,
        "pred_return_pct": pred_return_pct,
        "confidence": confidence,
        "vol_surge": round(vol_surge, 2),
        "rs_21d": round(rs_21d, 1),
        "score": round(composite_score, 3),
        "reason": "High-RS volume breakout",
    }


def get_ai_reason(pick):
    """Fetches latest Google News headline and summarizes catalyst via Groq."""
    symbol = pick.get("symbol", "")
    fallback = f"RS {pick.get('rs_21d', 0):+.1f}% | {pick.get('vol_surge', 1)}x vol breakout"
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not api_key:
        return fallback

    try:
        q = urllib.parse.quote(f"{symbol} NSE stock news")
        rss_url = f"https://google.com{q}&hl=en-IN&gl=IN&ceid=IN:en"
        rss_resp = requests.get(rss_url, timeout=6)
        headlines = []
        if rss_resp.status_code == 200:
            root = ET.fromstring(rss_resp.content)
            for item in root.findall(".//item/title")[:3]:
                if item.text:
                    headlines.append(item.text.split(" - ")[0])

        if not headlines:
            return fallback

        prompt = (
            f"Stock: {symbol} (NSE). Headlines: {'; '.join(headlines)}. "
            "Write a 5-to-8 word market catalyst summary. No quotes or punctuation."
        )
        res = requests.post(
            "https://groq.com",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": "llama-3.1-8b-instant",
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 25,
                "temperature": 0.2,
            },
            timeout=8,
        )
        if res.status_code == 200:
            text = res.json()["choices"][0]["message"]["content"].strip()
            return text.replace("|", "-")[:75]
    except Exception:
        pass

    return fallback
