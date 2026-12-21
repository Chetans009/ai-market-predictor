import sys
import os
import json
import warnings
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.ensemble import GradientBoostingClassifier

warnings.filterwarnings("ignore")

WEIGHTS_FILE = "model_weights.json"

DEFAULT_WEIGHTS = {
    "min_turnover_cr": 5.0,
    "min_atr_pct": 0.015,
    "min_vol_surge": 1.1,
    "prob_weight": 0.65,
    "vol_weight": 0.35,
    "upside_multiplier": 1.0,
    "min_confidence": 25
}

# Curated 60 high-beta & liquid NSE movers (batch-downloads cleanly in 1 request without Yahoo IP blocks)
NSE_UNIVERSE = [
    "SUZLON.NS", "IREDA.NS", "RVNL.NS", "IRFC.NS", "MAZDOCK.NS", "COCHINSHIP.NS",
    "BSE.NS", "CDSL.NS", "ANGELONE.NS", "KAYNES.NS", "DIXON.NS", "TRENT.NS",
    "ETERNAL.NS", "PAYTM.NS", "POLICYBZR.NS", "HAL.NS", "BEL.NS", "BHEL.NS",
    "KPITTECH.NS", "PERSISTENT.NS", "COFORGE.NS", "POLYCAB.NS", "KEI.NS",
    "TATAELXSI.NS", "JIOFIN.NS", "ADANIPOWER.NS", "ADANIGREEN.NS", "NHPC.NS",
    "SJVN.NS", "HUDCO.NS", "NBCC.NS", "NCC.NS", "KALYANKJIL.NS", "TITAGARH.NS",
    "RELIANCE.NS", "INFY.NS", "SBIN.NS", "TMPV.NS", "ADANIENT.NS", "BAJFINANCE.NS",
    "TATAPOWER.NS", "TATASTEEL.NS", "VEDL.NS", "HINDZINC.NS", "NMDC.NS",
    "BANKBARODA.NS", "PNB.NS", "CANBK.NS", "IDFCFIRSTB.NS", "FEDERALBNK.NS",
    "DLF.NS", "LODHA.NS", "GODREJPROP.NS", "OBEROIRLTY.NS", "PRESTIGE.NS",
    "INDHOTEL.NS", "IRCTC.NS", "CONCOR.NS", "TVSMOTOR.NS", "M&M.NS"
]

def load_weights() -> dict:
    if os.path.exists(WEIGHTS_FILE):
        try:
            with open(WEIGHTS_FILE, "r", encoding="utf-8") as f:
                return {**DEFAULT_WEIGHTS, **json.load(f)}
        except Exception:
            pass
    return DEFAULT_WEIGHTS.copy()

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

def score_df(df: pd.DataFrame, ticker: str, horizon: str, weights: dict) -> dict | None:
    try:
        df = df.dropna(subset=["Close", "High", "Low", "Volume"])
        if len(df) < 70:
            return None

        last_close = float(df["Close"].iloc[-1])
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

        if latest.empty or len(train_df) < 45:
            return None

        if train_df["is_breakout"].sum() >= 3:
            clf = GradientBoostingClassifier(
                n_estimators=60, max_depth=3, learning_rate=0.05, random_state=42
            )
            clf.fit(train_df[feature_cols], train_df["is_breakout"])
            breakout_prob = float(clf.predict_proba(latest)[0][1])
        else:
            breakout_prob = float(np.clip(curr_atr_pct * 10 + (curr_vol_surge - 1) * 0.2, 0.15, 0.85))

        confidence = int(np.clip(breakout_prob * 100, 15, 96))
        vol_norm = min(curr_vol_surge / 4.0, 1.0)
        composite_score = (
            weights["prob_weight"] * breakout_prob +
            weights["vol_weight"] * vol_norm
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
            "signal": f"BREAKOUT ({curr_vol_surge:.1f}x Vol)"
        }
    except Exception:
        return None

def main():
    horizon = sys.argv[1] if len(sys.argv) > 1 else "day"
    top_n = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    forward_days = 1 if horizon == "day" else 21
    weights = load_weights()

    # Single batch HTTP request prevents Yahoo Finance from blocking GitHub Actions IPs
    raw = yf.download(
        NSE_UNIVERSE, period="1y", interval="1d", group_by="ticker", progress=False, threads=True
    )

    results = []
    if raw is not None and not raw.empty:
        available_tickers = set(raw.columns.get_level_values(0))
        for ticker in NSE_UNIVERSE:
            if ticker in available_tickers:
                res = score_df(raw[ticker].copy(), ticker, horizon, weights)
                if res:
                    results.append(res)

    ranked = sorted(results, key=lambda x: x["composite_score"], reverse=True)[:top_n]
    print(json.dumps({"horizon": horizon, "forward_days": forward_days, "predictions": ranked}))

if __name__ == "__main__":
    main()
