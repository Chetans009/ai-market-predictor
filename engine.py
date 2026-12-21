import io
import os
import urllib.parse
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import requests
import yfinance as yf
from sklearn.ensemble import GradientBoostingClassifier

FALLBACK_500 = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "ICICIBANK.NS", "INFY.NS",
    "BHARTIARTL.NS", "SBIN.NS", "LICI.NS", "ITC.NS", "HINDUNILVR.NS",
    "LT.NS", "BAJFINANCE.NS", "HCLTECH.NS", "MARUTI.NS", "SUNPHARMA.NS",
    "ADANIENT.NS", "KOTAKBANK.NS", "TITAN.NS", "ONGC.NS", "TATAMOTORS.NS",
    "NTPC.NS", "AXISBANK.NS", "ADANIPORTS.NS", "ULTRACEMCO.NS", "COALINDIA.NS",
    "BAJAJFINSV.NS", "POWERGRID.NS", "M&M.NS", "HAL.NS", "BEL.NS",
    "TRENT.NS", "ETERNAL.NS", "JIOFIN.NS", "DLF.NS", "SIEMENS.NS",
    "VBL.NS", "IOC.NS", "TATASTEEL.NS", "INDIGO.NS", "MAZDOCK.NS",
    "KAYNES.NS", "NHPC.NS", "DIXON.NS", "KPITTECH.NS", "SOLARINDS.NS",
    "POLYCAB.NS", "PERSISTENT.NS", "COFORGE.NS", "MAXHEALTH.NS", "SUZLON.NS"
]


def get_nifty500():
    """Fetches full Nifty 500 symbols with browser headers and mirror fallback."""
    urls = [
        "https://niftyindices.com",
        "https://nseindia.com",
    ]
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
        "Accept": "text/csv,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Referer": "https://niftyindices.com",
    }
    for url in urls:
        try:
            r = requests.get(url, headers=headers, timeout=12)
            if r.status_code == 200 and "Symbol" in r.text:
                df = pd.read_csv(io.StringIO(r.text))
                syms = [
                    f"{str(s).strip()}.NS"
                    for s in df["Symbol"].dropna().unique()
                    if str(s).strip() and str(s).strip() != "DUMMY"
                ]
                if len(syms) >= 400:
                    print(f"Loaded {len(syms)} Nifty 500 symbols.")
                    return syms
        except Exception as e:
            print(f"Symbol fetch warning ({url}): {e}")

    print(f"Using expanded fallback list ({len(FALLBACK_500)} symbols).")
    return FALLBACK_500


def get_nifty_context():
    """Returns (nifty_df, regime_label, regime_mult)."""
    try:
        nifty_df = yf.download("^NSEI", period="1y", interval="1d", progress=False)
        if isinstance(nifty_df.columns, pd.MultiIndex):
            nifty_df.columns = nifty_df.columns.get_level_values(0)
        close = nifty_df["Close"].dropna()
        curr = float(close.iloc[-1])
        dma20 = float(close.rolling(20).mean().iloc[-1])
        dma50 = float(close.rolling(50).mean().iloc[-1])
        pct_vs_20 = ((curr - dma20) / dma20) * 100

        if curr >= dma20 and curr >= dma50:
            regime = "BULLISH"
            mult = 1.0
        elif curr >= dma50:
            regime = "PULLBACK"
            mult = 0.90
        else:
            regime = "DEFENSIVE"
            mult = 0.80

        label = f"{regime} (Nifty {curr:,.0f}, {pct_vs_20:+.2f}% vs 20-DMA)"
        return nifty_df, label, mult
    except Exception as e:
        return pd.DataFrame(), f"NEUTRAL ({e})", 0.9


def score_df(df, ticker, horizon, weights, nifty_df, regime_mult):
    """Scores a single stock DataFrame and returns dict matching main_runner.py schema."""
    if df is None or df.empty or len(df) < 100:
        return None

    df = df.copy().dropna(subset=["Open", "High", "Low", "Close", "Volume"])
    if len(df) < 100:
        return None

    # Technical features
    df["ret_1d"] = df["Close"].pct_change(1)
    df["ret_5d"] = df["Close"].pct_change(5)
    df["ret_21d"] = df["Close"].pct_change(21)
    df["vol_surge"] = df["Volume"] / df["Volume"].rolling(20).mean()
    df["sma20"] = df["Close"].rolling(20).mean()
    df["sma50"] = df["Close"].rolling(50).mean()
    df["dist_sma20"] = (df["Close"] - df["sma20"]) / df["sma20"]
    df["dist_sma50"] = (df["Close"] - df["sma50"]) / df["sma50"]
    df["breakout_20"] = df["Close"] / df["High"].rolling(20).max()

    delta = df["Close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    df["rsi"] = 100 - (100 / (1 + (gain / loss.replace(0, np.nan))))

    latest = df.iloc[-1]
    price = float(latest["Close"])
    vol_surge = float(latest["vol_surge"]) if pd.notna(latest["vol_surge"]) else 0.0
    rsi = float(latest["rsi"]) if pd.notna(latest["rsi"]) else 50.0
    stock_ret_21d = float(latest["ret_21d"]) * 100 if pd.notna(latest["ret_21d"]) else 0.0

    # Relative Strength vs Nifty 50 (21 trading days)
    nifty_ret_21d = 0.0
    if nifty_df is not None and not nifty_df.empty and len(nifty_df) >= 22:
        n_close = nifty_df["Close"].dropna()
        nifty_ret_21d = ((float(n_close.iloc[-1]) - float(n_close.iloc[-22])) / float(n_close.iloc[-22])) * 100
    rs_21d = round(stock_ret_21d - nifty_ret_21d, 2)

    # Hard quality filters (adapted so DEFENSIVE still allows strong RS leaders)
    min_vol = float(weights.get("min_vol_surge", 1.1))
    if vol_surge < min_vol:
        return None
    if rsi < 48 or rsi > 82:
        return None
    if regime_mult < 0.85 and rs_21d < 2.0:
        return None

    # Supervised ML target
    lookahead = 1 if horizon == "day" else 20
    win_thresh = 0.025 if horizon == "day" else 0.08
    future_high = df["High"].shift(-1) if lookahead == 1 else df["High"].shift(-1).rolling(lookahead).max()
    df["target"] = ((future_high - df["Close"]) / df["Close"] >= win_thresh).astype(int)

    features = ["ret_1d", "ret_5d", "ret_21d", "vol_surge", "dist_sma20", "dist_sma50", "breakout_20", "rsi"]
    train = df.iloc[:-lookahead].dropna(subset=features + ["target"])
    if len(train) < 50 or train["target"].nunique() < 2:
        return None

    clf = GradientBoostingClassifier(n_estimators=75, max_depth=3, random_state=42)
    clf.fit(train[features], train["target"])

    X_curr = pd.DataFrame([latest[features]], columns=features).fillna(0)
    prob = float(clf.predict_proba(X_curr)[0][1])
    confidence = int(round(prob * 100))

    if confidence < int(weights.get("min_confidence", 25)):
        return None

    # ATR-based target price
    atr = float((df["High"] - df["Low"]).rolling(14).mean().iloc[-1])
    atr_mult = 1.6 if horizon == "day" else 5.0
    upside_mult = float(weights.get("upside_multiplier", 1.0)) * regime_mult
    raw_return_pct = ((atr * atr_mult * upside_mult) / price) * 100
    pred_return_pct = round(max(2.0 if horizon == "day" else 6.0, min(raw_return_pct, 15.0 if horizon == "day" else 45.0)), 2)
    target_price = round(price * (1 + pred_return_pct / 100), 2)

    # Composite ranking score
    prob_w = float(weights.get("prob_weight", 0.55))
    vol_w = float(weights.get("vol_weight", 0.25))
    rs_w = float(weights.get("rs_weight", 0.20))
    composite = (prob * 100 * prob_w) + (min(vol_surge, 5.0) * 10 * vol_w) + (max(rs_21d, -10) * rs_w)

    return {
        "symbol": ticker.replace(".NS", ""),
        "price": round(price, 2),
        "target_price": target_price,
        "pred_return_pct": pred_return_pct,
        "confidence": confidence,
        "vol_surge": round(vol_surge, 2),
        "rs_21d": rs_21d,
        "score": round(composite, 3),
        "reason": "Momentum & volume breakout",
    }


def get_ai_reason(pick):
    """Fetches Google News headline + Groq summary, with clean technical fallback."""
    sym = pick["symbol"]
    fallback = f"Vol {pick['vol_surge']}x | RS {pick['rs_21d']:+.1f}% vs Nifty"
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not api_key:
        return fallback

    try:
        q = urllib.parse.quote(f"{sym} NSE stock share news")
        rss_url = f"https://google.com{q}&hl=en-IN&gl=IN&ceid=IN:en"
        rss_resp = requests.get(rss_url, timeout=6)
        root = ET.fromstring(rss_resp.text)
        titles = [item.find("title").text for item in root.findall(".//item")[:3] if item.find("title") is not None]
        if not titles:
            return fallback

        prompt = (
            f"Summarize in max 8 words the stock catalyst for {sym} (NSE) based on these headlines: "
            f"{'; '.join(titles)}. No quotes, no period."
        )
        res = requests.post(
            "https://groq.com",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": "llama-3.1-8b-instant",
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 25,
                "temperature": 0.2,
            },
            timeout=8,
        )
        if res.status_code == 200:
            text = res.json()["choices"][0]["message"]["content"].strip().replace("|", "-")
            return text[:65] if text else fallback
    except Exception:
        pass
    return fallback
