import os
import io
import csv
import json
import urllib.request
import urllib.parse
import warnings
import xml.etree.ElementTree as ET
from datetime import datetime
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.ensemble import GradientBoostingClassifier

warnings.filterwarnings("ignore")

HORIZON = os.environ.get("HORIZON", "day").lower()
TOP_N = int(os.environ.get("TOP_N", "10"))
GROQ_KEY = os.environ.get("GROQ_API_KEY", "").strip()
EVENT_NAME = os.environ.get("GITHUB_EVENT_NAME", "")

HISTORY_FILE = "predictions_history.csv"
SCORECARD_FILE = "SCORECARD.md"
WEIGHTS_FILE = "model_weights.json"
README_FILE = "README.md"
LATEST_JSON = f"latest_{HORIZON}.json"

CSV_HEADERS = [
    "run_date", "horizon", "symbol", "entry_price", "pred_return_pct",
    "target_price", "target_date", "vol_surge", "actual_price",
    "actual_return_pct", "direction_hit", "status"
]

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

def get_nifty500():
    try:
        req = urllib.request.Request(NIFTY500_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=12) as resp:
            df = pd.read_csv(io.StringIO(resp.read().decode("utf-8", errors="ignore")))
        df.columns = [c.strip() for c in df.columns]
        syms = [f"{s.strip()}.NS" for s in df["Symbol"].dropna().unique() if str(s).strip().isalnum()]
        return syms[:500] if len(syms) >= 200 else FALLBACK_UNIVERSE
    except Exception:
        return FALLBACK_UNIVERSE

def get_nifty_context():
    try:
        nifty = yf.Ticker("^NSEI").history(period="1y", interval="1d")
        if nifty.empty or len(nifty) < 30:
            return None, "NEUTRAL", 1.0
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

def load_weights():
    base = {
        "min_vol_surge": 1.1,
        "prob_weight": 0.55,
        "vol_weight": 0.25,
        "rs_weight": 0.20,
        "upside_multiplier": 1.0,
        "min_confidence": 25
    }
    if os.path.exists(WEIGHTS_FILE):
        try:
            with open(WEIGHTS_FILE, "r", encoding="utf-8") as f:
                base.update(json.load(f))
        except Exception:
            pass
    return base

def load_history():
    if not os.path.exists(HISTORY_FILE):
        return []
    with open(HISTORY_FILE, mode="r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def save_history(rows):
    with open(HISTORY_FILE, mode="w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_HEADERS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

def evaluate_and_tune(rows):
    now_utc = datetime.utcnow()
    today_str = now_utc.strftime("%Y-%m-%d")
    closed = (now_utc.hour >= 10) or (EVENT_NAME == "workflow_dispatch")
    updated = False
    for r in rows:
        if r.get("status") == "PENDING" and ((r.get("horizon") == "day" and closed) or (r.get("target_date", "") <= today_str and closed)):
            try:
                hist = yf.Ticker(f"{r['symbol']}.NS").history(period="1mo")
                if not hist.empty:
                    hist.index = hist.index.strftime("%Y-%m-%d")
                    valid = [d for d in hist.index if d >= r["run_date"]]
                    edf = hist.loc[valid] if valid else hist.tail(1)
                    ep = max(float(edf["High"].max()), float(edf["Close"].iloc[-1]))
                    ip = float(r["entry_price"])
                    ret = ((ep - ip) / ip) * 100
                    wt = 3.0 if r["horizon"] == "day" else 15.0
                    r["actual_price"] = f"{ep:.2f}"
                    r["actual_return_pct"] = f"{ret:.2f}"
                    r["direction_hit"] = "TRUE (WIN)" if ret >= wt else "MISSED"
                    r["status"] = "EVALUATED"
                    updated = True
            except Exception:
                pass
    if updated:
        save_history(rows)
        ev = [r for r in rows if r.get("status") == "EVALUATED"][-30:]
        if len(ev) >= 5:
            w = load_weights()
            wr = sum(1 for r in ev if "TRUE" in r["direction_hit"]) / len(ev)
            if wr < 0.45:
                w["min_vol_surge"] = round(min(w["min_vol_surge"] + 0.15, 2.5), 2)
            elif wr > 0.65:
                w["min_vol_surge"] = round(max(w["min_vol_surge"] - 0.1, 1.1), 2)
            with open(WEIGHTS_FILE, "w", encoding="utf-8") as f:
                json.dump(w, f, indent=2)
    return rows

def score_df(df, ticker, horizon, weights, nifty_df, regime_mult):
    try:
        df = df.dropna(subset=["Close", "High", "Low", "Volume"]).copy()
        if len(df) < 70:
            return None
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
        if ca < 0.015:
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
        score = weights["prob_weight"] * ap + weights["vol_weight"] * min(cv / 4.0, 1.0) + weights.get("rs_weight", 0.20) * rs_norm
        upside = (0.055 + ca * 1.1) if horizon == "day" else (0.35 + ca * 3.5)
        eret = round(upside * (0.6 + ap) * weights["upside_multiplier"] * regime_mult * 100, 2)
        return {
            "symbol": ticker.replace(".NS", ""),
            "price": round(lc, 2),
            "pred_return_pct": eret,
            "target_price": round(lc * (1 + eret / 100), 2),
            "confidence": int(np.clip(ap * 100, 15, 96)),
            "vol_surge": round(cv, 2),
            "rs_21d": round(crs * 100, 1),
            "score": round(score, 4)
        }
    except Exception:
        return None

def get_ai_reason(stock):
    headlines = "Market momentum"
    try:
        q = urllib.parse.quote(f"{stock['symbol']} NSE stock news")
        req = urllib.request.Request(
            f"https://google.com{q}&hl=en-IN&gl=IN&ceid=IN:en",
            headers={"User-Agent": "Mozilla/5.0"}
        )
        with urllib.request.urlopen(req, timeout=6) as resp:
            titles = [i.find("title").text for i in ET.fromstring(resp.read()).findall(".//item")[:2] if i.find("title") is not None]
            if titles:
                headlines = " | ".join(titles)
    except Exception:
        pass
    if not GROQ_KEY:
        return f"RS vs Nifty: {stock['rs_21d']:+.1f}%"
    try:
        payload = json.dumps({
            "model": "llama-3.1-8b-instant",
            "messages": [{
                "role": "user",
                "content": f"Indian stock analyst: 1 crisp sentence (max 12 words) on {stock['symbol']} (NSE), est +{stock['pred_return_pct']}%, alpha vs Nifty {stock['rs_21d']:+.1f}%. News: {headlines}"
            }],
            "temperature": 0.3,
            "max_tokens": 45
        }).encode("utf-8")
        req = urllib.request.Request(
            "https://groq.com",
