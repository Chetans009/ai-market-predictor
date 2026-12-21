import io
import json
import os
import urllib.parse
import urllib.request
import warnings
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.ensemble import GradientBoostingClassifier

warnings.filterwarnings("ignore")

GROQ_KEY = os.environ.get("GROQ_API_KEY", "").strip()
NIFTY500_URL = "https://niftyindices.com"

FALLBACK_UNIVERSE = [
    "SUZLON.NS", "IREDA.NS", "RVNL.NS", "IRFC.NS", "MAZDOCK.NS", "COCHINSHIP.NS",
    "BSE.NS", "CDSL.NS", "ANGELONE.NS", "KAYNES.NS", "DIXON.NS", "TRENT.NS",
    "ETERNAL.NS", "PAYTM.NS", "POLICYBZR.NS", "HAL.NS", "BEL.NS", "BHEL.NS",
    "KPITTECH.NS", "PERSISTENT.NS", "COFORGE.NS", "POLYCAB.NS", "KEI.NS",
    "TATAELXSI.NS", "JIOFIN.NS", "ADANIPOWER.NS", "ADANIGREEN.NS", "NHPC.NS",
    "SJVN.NS", "HUDCO.NS", "NBCC.NS", "NCC.NS", "KALYANKJIL.NS", "TITAGARH.NS",
    "RELIANCE.NS", "INFY.NS", "SBIN.NS", "TMPV.NS", "ADANIENT.NS", "BAJFINANCE.NS"
]

DELISTED_TICKERS = {"TATAMOTORS.NS", "ZOMATO.NS", "HDFC.NS", "LTI.NS"}


def get_nifty500():
    try:
        req = urllib.request.Request(NIFTY500_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            df = pd.read_csv(io.StringIO(resp.read().decode("utf-8", errors="ignore")))
        df.columns = [c.strip() for c in df.columns]
        syms = [
            f"{s.strip()}.NS"
            for s in df["Symbol"].dropna().unique()
            if str(s).strip().isalnum() and f"{s.strip()}.NS" not in DELISTED_TICKERS
        ]
        return syms[:500] if len(syms) >= 200 else FALLBACK_UNIVERSE
    except Exception:
        return FALLBACK_UNIVERSE


def get_nifty_context():
    try:
        nifty = yf.Ticker("^NSEI").history(period="1y", interval="1d")
        if nifty.empty or len(nifty) < 30:
            return None, "NEUTRAL", 1.0
        nifty.index = nifty.index.tz_localize(None)
        nifty["n_ret_5d"] = nifty["Close"].pct_change(5)
        nifty["n_ret_21d"] = nifty["Close"].pct_change(21)
        sma20 = float(nifty["Close"].rolling(20).mean().iloc[-1])
        last_n = float(nifty["Close"].iloc[-1])
        diff = ((last_n - sma20) / sma20) * 100
        if last_n >= sma20:
            return nifty[["n_ret_5d", "n_ret_21d"]], f"BULLISH (Nifty {last_n:,.0f}, +{diff:.2f}% vs 20-DMA)", 1.0
        return nifty[["n_ret_5d", "n_ret_21d"]], f"DEFENSIVE (Nifty {last_n:,.0f}, {diff:.2f}% vs 20-DMA)", 0.75
    except Exception:
        return None, "NEUTRAL", 1.0


def score_df(df, ticker, horizon, weights, nifty_df, regime_mult):
    try:
        df = df.dropna(subset=["Close", "High", "Low", "Volume"]).copy()
        if len(df) < 70:
            return None
        df.index = df.index.tz_localize(None)
        lc = float(df["Close"].iloc[-1])
        if lc < 25 or (lc * float(df["Volume"].tail(20).mean())) < 5e7:
            return None

        df["ret_1d"] = df["Close"].pct_change(1)
        df["ret_5d"] = df["Close"].pct_change(5)
        df["ret_21d"] = df["Close"].pct_change(21)

        if nifty_df is not None:
            df = df.join(nifty_df, how="left")
            df["rs_5d"] = df["ret_5d"] - df["n_ret_5d"].fillna(0)
            df["rs_21d"] = df["ret_21d"] - df["n_ret_21d"].fillna(0)
        else:
            df["rs_5d"] = df["ret_5d"]
            df["rs_21d"] = df["ret_21d"]

        tr = np.maximum(
            df["High"] - df["Low"],
            np.maximum(abs(df["High"] - df["Close"].shift(1)), abs(df["Low"] - df["Close"].shift(1)))
        )
        df["atr_pct"] = tr.rolling(14).mean() / df["Close"]
        df["sma_20_ratio"] = df["Close"] / df["Close"].rolling(20).mean() - 1
        df["vol_surge"] = df["Volume"] / (df["Volume"].rolling(20).mean() + 1)

        cv = float(df["vol_surge"].iloc[-1])
        ca = float(df["atr_pct"].iloc[-1])
        crs = float(df["rs_21d"].iloc[-1])

        if ca < 0.015 or cv < weights.get("min_vol_surge", 1.1):
            return None

        fwd = 1 if horizon == "day" else 21
        if horizon == "day":
            df["target"] = (df["High"].shift(-1) / df["Close"] - 1 >= 0.04).astype(int)
        else:
            df["target"] = (df["High"].iloc[::-1].rolling(21).max().iloc[::-1].shift(-1) / df["Close"] - 1 >= 0.25).astype(int)

        cols = ["ret_1d", "ret_5d", "ret_21d", "rs_5d", "rs_21d", "atr_pct", "sma_20_ratio", "vol_surge"]
        latest = df[cols].iloc[-1:].dropna()
        train = df.iloc[:-fwd].dropna(subset=cols + ["target"])

        if latest.empty or len(train) < 45:
            return None

        if train["target"].sum() >= 3:
            clf = GradientBoostingClassifier(n_estimators=50, max_depth=3, learning_rate=0.05, random_state=42)
            clf.fit(train[cols], train["target"])
            prob = float(clf.predict_proba(latest)[0][1])
        else:
            prob = float(np.clip(ca * 10 + (cv - 1) * 0.2, 0.15, 0.85))

        ap = prob * regime_mult
        rs_norm = float(np.clip((crs + 0.10) / 0.30, 0.0, 1.0))
        score = (
            weights["prob_weight"] * ap
            + weights["vol_weight"] * min(cv / 4.0, 1.0)
            + weights.get("rs_weight", 0.20) * rs_norm
        )

        upside = (0.055 + ca * 1.1) if horizon == "day" else (0.35 + ca * 3.5)
        if horizon == "day":
            eret = round(float(np.clip(10.0 + (ap * 5.0), 10.0, 15.0)), 2)
        else:
            eret = round(float(np.clip(35.0 + (ap * 10.0), 35.0, 45.0)), 2)
        conf = int(np.clip(ap * 100, 15, 96))

        if conf < weights.get("min_confidence", 25):
            return None

        return {
            "symbol": ticker.replace(".NS", ""),
            "price": round(lc, 2),
            "pred_return_pct": eret,
            "target_price": round(lc * (1 + eret / 100), 2),
            "confidence": conf,
            "vol_surge": round(cv, 2),
            "rs_21d": round(crs * 100, 1),
            "score": round(score, 4),
        }
    except Exception:
        return None


def get_ai_reason(stock):
    headlines = "Market momentum"
    try:
        q = urllib.parse.quote(f"{stock['symbol']} NSE stock news")
        rss_url = f"https://google.com{q}&hl=en-IN&gl=IN&ceid=IN:en"
        req = urllib.request.Request(rss_url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=6) as resp:
            titles = [
                i.find("title").text
                for i in ET.fromstring(resp.read()).findall(".//item")[:2]
                if i.find("title") is not None
            ]
            if titles:
                headlines = " | ".join(titles)
    except Exception:
        pass

    if not GROQ_KEY:
        return f"RS vs Nifty: {stock['rs_21d']:+.1f}% | Vol Surge: {stock['vol_surge']}x"

    try:
        payload = json.dumps({
            "model": "llama-3.1-8b-instant",
            "messages": [{
                "role": "user",
                "content": (
                    f"Indian stock analyst: 1 crisp sentence (max 12 words) on {stock['symbol']} (NSE), "
                    f"est +{stock['pred_return_pct']}%, alpha vs Nifty {stock['rs_21d']:+.1f}%. News: {headlines}"
                )
            }],
            "temperature": 0.3,
            "max_tokens": 45
        }).encode("utf-8")

        req = urllib.request.Request(
            "https://groq.com",
            data=payload,
            headers={
                "Authorization": f"Bearer {GROQ_KEY}",
                "Content-Type": "application/json",
                "User-Agent": "Mozilla/5.0",
            },
            method="POST"
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data["choices"][0]["message"]["content"].strip().replace("\n", " ")
    except Exception:
        return f"RS vs Nifty: {stock['rs_21d']:+.1f}% | Vol Surge: {stock['vol_surge']}x"
