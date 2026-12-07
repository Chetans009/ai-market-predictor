import sys
import json
import warnings
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.ensemble import GradientBoostingRegressor

warnings.filterwarnings("ignore")

# Sample liquid NSE tickers (expand to full Nifty 100/500 CSV in production)
NSE_TICKERS = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "ICICIBANK.NS", "INFY.NS",
    "BHARTIARTL.NS", "SBIN.NS", "LT.NS", "ITC.NS", "AXISBANK.NS",
    "KOTAKBANK.NS", "BAJFINANCE.NS", "SUNPHARMA.NS", "MARUTI.NS", "TATAMOTORS.NS",
    "HCLTECH.NS", "NTPC.NS", "TITAN.NS", "M&M.NS", "ADANIENT.NS"
]

def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["ret_1d"] = df["Close"].pct_change(1)
    df["ret_5d"] = df["Close"].pct_change(5)
    df["ret_21d"] = df["Close"].pct_change(21)
    df["volatility_14d"] = df["ret_1d"].rolling(14).std()
    
    # Moving average ratios
    df["sma_10_ratio"] = df["Close"] / df["Close"].rolling(10).mean() - 1
    df["sma_50_ratio"] = df["Close"] / df["Close"].rolling(50).mean() - 1
    
    # RSI (14-day)
    delta = df["Close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = -delta.clip(upper=0).rolling(14).mean()
    rs = gain / (loss + 1e-9)
    df["rsi_14"] = 100 - (100 / (1 + rs))
    
    # Volume surge
    df["vol_ratio"] = df["Volume"] / (df["Volume"].rolling(20).mean() + 1)
    return df

def predict_stock(ticker: str, forward_days: int) -> dict | None:
    try:
        df = yf.download(ticker, period="2y", interval="1d", progress=False)
        if df.empty or len(df) < 120:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        df = compute_features(df)
        df["target"] = df["Close"].shift(-forward_days) / df["Close"] - 1

        feature_cols = [
            "ret_1d", "ret_5d", "ret_21d", "volatility_14d",
            "sma_10_ratio", "sma_50_ratio", "rsi_14", "vol_ratio"
        ]

        latest_features = df[feature_cols].iloc[-1:].dropna()
        train_df = df.dropna(subset=feature_cols + ["target"])

        if latest_features.empty or len(train_df) < 60:
            return None

        X_train = train_df[feature_cols]
        y_train = train_df["target"]

        model = GradientBoostingRegressor(
            n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42
        )
        model.fit(X_train, y_train)

        pred_return = float(model.predict(latest_features)[0])
        last_close = float(df["Close"].iloc[-1])
        rsi_val = float(df["rsi_14"].iloc[-1])
        vol_val = float(df["volatility_14d"].iloc[-1])

        # Risk-adjusted confidence score (0-100)
        sharpe_proxy = pred_return / (vol_val * np.sqrt(forward_days) + 1e-6)
        confidence = int(np.clip(50 + sharpe_proxy * 25, 15, 95))

        signal = "STRONG BUY" if pred_return > 0.03 else ("BUY" if pred_return > 0.01 else "WATCH")

        return {
            "symbol": ticker.replace(".NS", ""),
            "price": round(last_close, 2),
            "pred_return_pct": round(pred_return * 100, 2),
            "target_price": round(last_close * (1 + pred_return), 2),
            "rsi": round(rsi_val, 1),
            "confidence": confidence,
            "signal": signal
        }
    except Exception:
        return None

def main():
    horizon = sys.argv[1] if len(sys.argv) > 1 else "day"
    top_n = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    forward_days = 5 if horizon == "day" else 21

    results = []
    for ticker in NSE_TICKERS:
        res = predict_stock(ticker, forward_days)
        if res:
            results.append(res)

    # Sort descending by risk-adjusted predicted return
    ranked = sorted(results, key=lambda x: (x["pred_return_pct"], x["confidence"]), reverse=True)[:top_n]
    print(json.dumps({"horizon": horizon, "forward_days": forward_days, "predictions": ranked}))

if __name__ == "__main__":
    main()
