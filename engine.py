import io
import json
import os
import requests
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.ensemble import GradientBoostingClassifier

WEIGHTS_FILE = "model_weights.json"

DEFAULT_WEIGHTS = {
    "min_confidence_bull": 0.45,
    "min_confidence_defensive": 0.58,
    "min_vol_surge": 1.2,
    "min_rs_21d_defensive": 3.0,
    "rsi_low": 50,
    "rsi_high": 78,
}

FALLBACK_SYMBOLS = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "ICICIBANK.NS", "INFY.NS",
    "BHARTIARTL.NS", "SBIN.NS", "LICI.NS", "ITC.NS", "HINDUNILVR.NS",
    "LT.NS", "BAJFINANCE.NS", "HCLTECH.NS", "MARUTI.NS", "SUNPHARMA.NS",
    "ADANIENT.NS", "KOTAKBANK.NS", "TITAN.NS", "ONGC.NS", "TATAMOTORS.NS",
    "NTPC.NS", "AXISBANK.NS", "ADANIPORTS.NS", "ULTRACEMCO.NS", "COALINDIA.NS",
    "BAJAJFINSV.NS", "POWERGRID.NS", "M&M.NS", "HAL.NS", "BEL.NS",
    "TRENT.NS", "ZOMATO.NS", "JIOFIN.NS", "DLF.NS", "SIEMENS.NS",
    "VBL.NS", "IOC.NS", "TATASTEEL.NS", "INDIGO.NS", "MAZDOCK.NS"
]


def load_weights():
    if os.path.exists(WEIGHTS_FILE):
        try:
            with open(WEIGHTS_FILE, "r") as f:
                data = json.load(f)
                return {**DEFAULT_WEIGHTS, **data}
        except Exception:
            pass
    return DEFAULT_WEIGHTS.copy()


def get_nifty500_symbols():
    """Fetches full Nifty 500 ticker list with reliable mirrors."""
    urls = [
        "https://nseindia.com",
        "https://githubusercontent.com",
    ]
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Accept": "text/csv,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Referer": "https://nseindia.com",
    }
    for url in urls:
        try:
            resp = requests.get(url, headers=headers, timeout=12)
            if resp.status_code == 200 and "Symbol" in resp.text:
                df = pd.read_csv(io.StringIO(resp.text))
                symbols = [
                    f"{s.strip()}.NS"
                    for s in df["Symbol"].dropna().unique()
                    if str(s).strip().isalnum() or "-" in str(s) or "&" in str(s)
                ]
                if len(symbols) >= 400:
                    print(f"Loaded {len(symbols)} Nifty 500 symbols from {url}")
                    return symbols
        except Exception as e:
            print(f"Failed source {url}: {e}")

    print("WARNING: Using fallback symbol list.")
    return FALLBACK_SYMBOLS


def get_market_regime():
    """Evaluates Nifty 50 trend and returns regime + 21D benchmark return."""
    try:
        nifty = yf.download("^NSEI", period="6mo", interval="1d", progress=False)
        if isinstance(nifty.columns, pd.MultiIndex):
            nifty.columns = nifty.columns.get_level_values(0)

        close = nifty["Close"].dropna()
        curr = float(close.iloc[-1])
        dma20 = float(close.rolling(20).mean().iloc[-1])
        dma50 = float(close.rolling(50).mean().iloc[-1])
        pct_vs_20 = ((curr - dma20) / dma20) * 100
        nifty_ret_21d = ((curr - float(close.iloc[-22])) / float(close.iloc[-22])) * 100

        if curr >= dma20 and curr >= dma50:
            regime = "BULLISH"
        elif curr >= dma50:
            regime = "NEUTRAL / PULLBACK"
        else:
            regime = "DEFENSIVE"

        summary = f"{regime} (Nifty {curr:,.0f}, {pct_vs_20:+.2f}% vs 20-DMA)"
        return {
            "regime": regime,
            "summary": summary,
            "nifty_price": round(curr, 2),
            "pct_vs_20dma": round(pct_vs_20, 2),
            "nifty_ret_21d": round(nifty_ret_21d, 2),
        }
    except Exception as e:
        return {
            "regime": "NEUTRAL",
            "summary": f"NEUTRAL (Nifty data unavailable: {e})",
            "nifty_price": 0,
            "pct_vs_20dma": 0.0,
            "nifty_ret_21d": 0.0,
        }


def compute_features(df, horizon="day"):
    """Builds technical features & supervised labels for GradientBoosting."""
    df = df.copy()
    df["ret_1d"] = df["Close"].pct_change(1)
    df["ret_5d"] = df["Close"].pct_change(5)
    df["ret_21d"] = df["Close"].pct_change(21)
    df["vol_ratio"] = df["Volume"] / df["Volume"].rolling(20).mean()
    df["dist_sma20"] = (df["Close"] - df["Close"].rolling(20).mean()) / df["Close"].rolling(20).mean()
    df["dist_sma50"] = (df["Close"] - df["Close"].rolling(50).mean()) / df["Close"].rolling(50).mean()
    df["high_20_ratio"] = df["Close"] / df["High"].rolling(20).max()

    delta = df["Close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    df["rsi"] = 100 - (100 / (1 + rs))

    lookahead = 1 if horizon == "day" else 20
    target_gain = 0.025 if horizon == "day" else 0.08
    future_max = df["High"].shift(-1).rolling(lookahead).max() if lookahead > 1 else df["High"].shift(-1)
    df["target"] = ((future_max - df["Close"]) / df["Close"] >= target_gain).astype(int)
    return df


def scan_market(horizon="day", top_n=10):
    weights = load_weights()
    regime_info = get_market_regime()
    symbols = get_nifty500_symbols()

    print(f"Downloading batch OHLCV for {len(symbols)} stocks ({horizon} horizon)...")
    raw = yf.download(symbols, period="1y", interval="1d", group_by="ticker", threads=True, progress=False)

    picks = []
    feature_cols = ["ret_1d", "ret_5d", "ret_21d", "vol_ratio", "dist_sma20", "dist_sma50", "high_20_ratio", "rsi"]

    for sym in symbols:
        try:
            if sym not in raw.columns.get_level_values(0):
                continue
            df = raw[sym].dropna()
            if len(df) < 120:
                continue

            feat_df = compute_features(df, horizon=horizon)
            latest = feat_df.iloc[-1]
            train_df = feat_df.iloc[:-21].dropna(subset=feature_cols + ["target"])

            if len(train_df) < 60 or train_df["target"].nunique() < 2:
                continue

            price = float(latest["Close"])
            vol_surge = float(latest["vol_ratio"])
            rs_21d = (float(latest["ret_21d"]) * 100) - regime_info["nifty_ret_21d"]
            rsi = float(latest["rsi"])

            # Filter rules adapted to market regime (no longer blocks everything in DEFENSIVE)
            if vol_surge < weights["min_vol_surge"]:
                continue
            if not (weights["rsi_low"] <= rsi <= weights["rsi_high"]):
                continue
            if regime_info["regime"] == "DEFENSIVE" and rs_21d < weights["min_rs_21d_defensive"]:
                continue

            model = GradientBoostingClassifier(n_estimators=80, max_depth=3, random_state=42)
            model.fit(train_df[feature_cols], train_df["target"])

            X_live = pd.DataFrame([latest[feature_cols]], columns=feature_cols).fillna(0)
            conf = float(model.predict_proba(X_live)[0][1])

            min_conf = (
                weights["min_confidence_defensive"]
                if regime_info["regime"] == "DEFENSIVE"
                else weights["min_confidence_bull"]
            )
            if conf < min_conf:
                continue

            atr = float((df["High"] - df["Low"]).rolling(14).mean().iloc[-1])
            mult = 1.8 if horizon == "day" else 5.5
            target_price = round(price + (atr * mult), 2)
            est_return = round(((target_price - price) / price) * 100, 2)

            picks.append({
                "symbol": sym.replace(".NS", ""),
                "price": round(price, 2),
                "target": target_price,
                "est_return": f"+{est_return:.2f}%",
                "conf": f"{int(conf * 100)}%",
                "conf_score": conf,
                "vol_surge": f"{vol_surge:.2f}x",
                "rs_21d": f"{rs_21d:+.1f}%",
                "catalyst": "High-RS momentum breakout" if rs_21d > 5 else "Volume expansion setup",
            })
        except Exception:
            continue

    picks.sort(key=lambda x: (x["conf_score"], float(x["rs_21d"].replace("%", ""))), reverse=True)
    return {
        "regime": regime_info["summary"],
        "horizon": horizon,
        "picks": picks[:top_n],
    }
