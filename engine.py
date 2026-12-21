import sys
import os
import io
import json
import urllib.request
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.ensemble import GradientBoostingClassifier

warnings.filterwarnings("ignore")

# Full CSV endpoints for NSE & Nifty 500
NSE_EQUITY_CSV = "https://nseindia.com"
NIFTY500_CSV = "https://niftyindices.com"
WEIGHTS_FILE = "model_weights.json"

DEFAULT_WEIGHTS = {
    "min_turnover_cr": 10.0,
    "min_atr_pct": 0.018,
    "min_vol_surge": 1.2,
    "prob_weight": 0.65,
    "vol_weight": 0.35,
    "upside_multiplier": 1.0,
    "min_confidence": 30
}

FALLBACK_TICKERS = [
    "SUZLON.NS", "IREDA.NS", "RVNL.NS", "IRFC.NS", "MAZDOCK.NS", "COCHINSHIP.NS",
    "BSE.NS", "CDSL.NS", "ANGELONE.NS", "KAYNES.NS", "DIXON.NS", "TRENT.NS",
    "ETERNAL.NS", "PAYTM.NS", "POLICYBZR.NS", "HAL.NS", "BEL.NS", "BHEL.NS",
    "KPITTECH.NS", "PERSISTENT.NS", "COFORGE.NS", "POLYCAB.NS", "KEI.NS",
    "TATAELXSI.NS", "JIOFIN.NS", "ADANIPOWER.NS", "ADANIGREEN.NS", "NHPC.NS",
    "SJVN.NS", "HUDCO.NS", "NBCC.NS", "NCC.NS", "KALYANKJIL.NS", "TITAGARH.NS",
    "RELIANCE.NS", "INFY.NS", "SBIN.NS", "TMPV.NS", "ADANIENT.NS", "BAJFINANCE.NS"
]

def load_weights() -> dict:
    if os.path.exists(WEIGHTS_FILE):
        try:
            with open(WEIGHTS_FILE, "r", encoding="utf-8") as f:
                return {**DEFAULT_WEIGHTS, **json.load(f)}
        except Exception:
            pass
    return DEFAULT_WEIGHTS.copy()

def get_daily_nse_universe() -> list[str]:
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
        "Accept": "text/csv,application/xhtml+xml"
    }
    # Try Nifty 500 first (fast & liquid), then full NSE equity CSV
    for url, col in [(NIFTY500_CSV, "Symbol"), (NSE_EQUITY_CSV, "SYMBOL")]:
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=12) as resp:
                text = resp.read().decode("utf-8", errors="ignore")
            df = pd.read_csv(io.StringIO(text))
            df.columns = [c.strip() for c in df.columns]
            if "SERIES" in df.columns:
                df = df[df["SERIES"].str.strip() == "EQ"]
            symbols = [f"{s.strip()}.NS" for s in df[col].dropna().unique() if str(s).strip().isalnum()]
            if len(symbols) >= 100:
                return symbols[:500]
        except Exception as e:
            sys.stderr.write(f"Source {url} skipped ({e})\n")
    return FALLBACK_TICKERS

def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["ret_1d"] = df["Close"].pct_change(1)
    df["ret_5d"] = df["Close"].pct_change(5)
    df["ret_21d"] = df["Close"].pct_change(21)

    tr = np.maximum(
        df["High"] - df["Low"],
        np.maximum(
            abs(df["High"] - df["Close"].shift(1)),
            abs(df["Low"] - df["Close"].shift(1))
        )
    )
    df["atr_pct"] = tr.rolling(14).mean() / df["Close"]
    df["dist_high_60d"] = df["Close"] / df["High"].rolling(60).max() - 1
    df["sma_20_ratio"] = df["Close"] / df["Close"].rolling(20).mean() - 1
    df["sma_50_ratio"] = df["Close"] / df["Close"].rolling(50).mean() - 1

    delta = df["Close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = -delta.clip(upper=0).rolling(14).mean()
    df["rsi_14"] = 100 - (100 / (1 + gain / (loss + 1e-9)))
    df["vol_surge"] = df["Volume"] / (df["Volume"].rolling(20).mean() + 1)
    return df

def score_stock(ticker: str, horizon: str, weights: dict) -> dict | None:
    try:
        df = yf.Ticker(ticker).history(period="1y", interval="1d")
        if df is None or df.empty or len(df) < 80:
            return None

        df = df.dropna(subset=["Close", "High", "Low", "Volume"])
        last_close = float(df["Close"].iloc[-1])
        avg_turnover_cr = float((df["Close"] * df["Volume"]).tail(20).mean()) / 1e7

        if last_close < 25 or avg_turnover_cr < weights["min_turnover_cr"]:
            return None

        df = compute_features(df)
        curr_vol_surge = float(df["vol_surge"].iloc[-1])
        curr_atr_pct = float(df["atr_pct"].iloc[-1])

        if horizon == "day":
            forward_max = df["High"].shift(-1) / df["Close"] - 1
            df["is_breakout"] = (forward_max >= 0.04).astype(int)
            forward_days = 1
        else:
            forward_max = df["High"].iloc[::-1].rolling(21).max().iloc[::-1].shift(-1) / df["Close"] - 1
            df["is_breakout"] = (forward_max >= 0.25).astype(int)
            forward_days = 21

        feature_cols = [
            "ret_1d", "ret_5d", "ret_21d", "atr_pct",
            "dist_high_60d", "sma_20_ratio", "sma_50_ratio", "rsi_14", "vol_surge"
        ]

        latest = df[feature_cols].iloc[-1:].dropna()
        train_df = df.iloc[:-forward_days].dropna(subset=feature_cols + ["is_breakout"])

        if latest.empty or len(train_df) < 50 or train_df["is_breakout"].sum() < 3:
            return None

        clf = GradientBoostingClassifier(
            n_estimators=70, max_depth=3, learning_rate=0.05, random_state=42
        )
        clf.fit(train_df[feature_cols], train_df["is_breakout"])

        breakout_prob = float(clf.predict_proba(latest)[0][1])
        confidence = int(np.clip(breakout_prob * 100, 15, 96))

        vol_norm = min(curr_vol_surge / 4.0, 1.0)
        composite_score = (
            weights["prob_weight"] * breakout_prob +
            weights["vol_weight"] * vol_norm
        )

        # Flag whether stock passes strict breakout thresholds vs top momentum runner-up
        is_strict = (
            curr_atr_pct >= weights["min_atr_pct"]
            and curr_vol_surge >= weights["min_vol_surge"]
            and confidence >= weights["min_confidence"]
        )

        base_upside = (0.055 + curr_atr_pct * 1.1) if horizon == "day" else (0.35 + curr_atr_pct * 3.5)
        est_return_pct = round(base_upside * (0.6 + breakout_prob) * weights["upside_multiplier"] * 100, 2)

        return {
            "symbol": ticker.replace(".NS", ""),
            "price": round(last_close, 2),
            "pred_return_pct": est_return_pct,
            "target_price": round(last_close * (1 + est_return_pct / 100), 2),
            "rsi": round(float(latest["rsi_14"].iloc[0]), 1),
            "confidence": confidence,
            "vol_surge": round(curr_vol_surge, 2),
            "composite_score": round(composite_score, 4),
            "is_strict": is_strict,
            "signal": f"BREAKOUT ({curr_vol_surge:.1f}x Vol)"
        }
    except Exception:
        return None

def main():
    horizon = sys.argv[1] if len(sys.argv) > 1 else "day"
    top_n = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    forward_days = 1 if horizon == "day" else 21

    weights = load_weights()
    universe = get_daily_nse_universe()
    sys.stderr.write(f"Daily NSE Scan: {len(universe)} equities | Weights: {json.dumps(weights)}\n")

    results = []
    with ThreadPoolExecutor(max_workers=20) as executor:
        futures = {executor.submit(score_stock, t, horizon, weights): t for t in universe}
        for future in as_completed(futures):
            res = future.result()
            if res:
                results.append(res)

    # Prioritize strict breakout matches first, then backfill with top-scoring high-beta movers
    strict_hits = sorted([r for r in results if r["is_strict"]], key=lambda x: x["composite_score"], reverse=True)
    runner_ups = sorted([r for r in results if not r["is_strict"]], key=lambda x: x["composite_score"], reverse=True)
    ranked = (strict_hits + runner_ups)[:top_n]

    print(json.dumps({"horizon": horizon, "forward_days": forward_days, "predictions": ranked}))

if __name__ == "__main__":
    main()
