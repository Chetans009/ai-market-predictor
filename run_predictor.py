import os
import sys
import csv
import json
import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta
import warnings
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.ensemble import GradientBoostingClassifier

warnings.filterwarnings("ignore")

HORIZON = os.environ.get("HORIZON", "day").lower()
TOP_N = int(os.environ.get("TOP_N", "10"))
GROQ_KEY = os.environ.get("GROQ_API_KEY", "").strip()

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

DEFAULT_WEIGHTS = {
    "min_turnover_cr": 5.0,
    "min_atr_pct": 0.015,
    "min_vol_surge": 1.1,
    "prob_weight": 0.65,
    "vol_weight": 0.35,
    "upside_multiplier": 1.0,
    "min_confidence": 25
}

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


def load_weights():
    if os.path.exists(WEIGHTS_FILE):
        try:
            with open(WEIGHTS_FILE, "r", encoding="utf-8") as f:
                return {**DEFAULT_WEIGHTS, **json.load(f)}
        except Exception:
            pass
    return DEFAULT_WEIGHTS.copy()


def load_history():
    if not os.path.exists(HISTORY_FILE):
        return []
    with open(HISTORY_FILE, mode="r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save_history(rows):
    with open(HISTORY_FILE, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_HEADERS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def auto_tune_weights(rows):
    evaluated = [r for r in rows if r.get("status") == "EVALUATED"]
    if len(evaluated) < 5:
        return

    recent = evaluated[-30:]
    wins = [r for r in recent if r["direction_hit"] == "WIN"]
    losses = [r for r in recent if r["direction_hit"] == "LOSS"]
    win_rate = len(wins) / len(recent)

    avg_pred = sum(float(r["pred_return_pct"]) for r in recent) / len(recent)
    avg_actual = sum(float(r["actual_return_pct"]) for r in recent) / len(recent)

    weights = load_weights()

    if win_rate < 0.45:
        weights["min_vol_surge"] = round(min(weights["min_vol_surge"] + 0.15, 2.5), 2)
        weights["min_confidence"] = min(weights["min_confidence"] + 5, 70)
    elif win_rate > 0.65:
        weights["min_vol_surge"] = round(max(weights["min_vol_surge"] - 0.1, 1.1), 2)
        weights["min_confidence"] = max(weights["min_confidence"] - 3, 25)

    win_vol = sum(float(r.get("vol_surge") or 1.5) for r in wins) / max(len(wins), 1)
    loss_vol = sum(float(r.get("vol_surge") or 1.5) for r in losses) / max(len(losses), 1)
    if win_vol > loss_vol * 1.15:
        weights["vol_weight"] = round(min(weights["vol_weight"] + 0.05, 0.60), 2)
        weights["prob_weight"] = round(1.0 - weights["vol_weight"], 2)

    if avg_pred > 0 and avg_actual > 0:
        ratio = max(0.6, min(1.4, avg_actual / avg_pred))
        weights["upside_multiplier"] = round(0.7 * weights["upside_multiplier"] + 0.3 * ratio, 2)

    with open(WEIGHTS_FILE, "w", encoding="utf-8") as f:
        json.dump(weights, f, indent=2)


def evaluate_and_self_tune(rows):
    today_str = datetime.utcnow().strftime("%Y-%m-%d")
    updated = False

    for row in rows:
        if row.get("status") == "PENDING" and row.get("target_date", "") <= today_str:
            ticker = f"{row['symbol']}.NS"
            try:
                hist = yf.Ticker(ticker).history(start=row["run_date"], period="2mo")
                if not hist.empty:
                    hist.index = hist.index.strftime("%Y-%m-%d")
                    valid_dates = [d for d in hist.index if d >= row["target_date"]]
                    if valid_dates:
                        window = hist.loc[:valid_dates[0]]
                        peak_price = float(window["High"].max())
                        close_price = float(hist.loc[valid_dates[0]]["Close"])
                        eval_price = max(peak_price, close_price)

                        entry_price = float(row["entry_price"])
                        actual_ret = ((eval_price - entry_price) / entry_price) * 100
                        min_win_move = 3.0 if row["horizon"] == "day" else 15.0

                        row["actual_price"] = f"{eval_price:.2f}"
                        row["actual_return_pct"] = f"{actual_ret:.2f}"
                        row["direction_hit"] = "WIN" if actual_ret >= min_win_move else "LOSS"
                        row["status"] = "EVALUATED"
                        updated = True
            except Exception as e:
                sys.stderr.write(f"Eval skip {ticker}: {e}\n")

    if updated:
        save_history(rows)
        auto_tune_weights(rows)
    return rows


def get_scorecard_summary(rows):
    evaluated = [r for r in rows if r.get("status") == "EVALUATED"]
    pending = [r for r in rows if r.get("status") == "PENDING"]
    if not evaluated:
        return f"Pending evaluation: **{len(pending)}** picks awaiting next market close."

    wins = sum(1 for r in evaluated if r["direction_hit"] == "WIN")
    win_rate = (wins / len(evaluated)) * 100
    avg_pred = sum(float(r["pred_return_pct"]) for r in evaluated) / len(evaluated)
    avg_actual = sum(float(r["actual_return_pct"]) for r in evaluated) / len(evaluated)

    summary = (
        f"Evaluated: **{len(evaluated)}** | Breakout Win Rate: **{win_rate:.1f}%** ({wins}/{len(evaluated)}) | "
        f"Avg Pred: **{avg_pred:+.2f}%** vs Actual/Peak: **{avg_actual:+.2f}%** | Pending: **{len(pending)}**"
    )

    with open(SCORECARD_FILE, "w", encoding="utf-8") as f:
        f.write("# AI Market Predictor — Live Self-Learning Scorecard\n\n")
        f.write(f"{summary}\n\n")
        if os.path.exists(WEIGHTS_FILE):
            with open(WEIGHTS_FILE, "r", encoding="utf-8") as wf:
                f.write(f"**Auto-Tuned Weights:** `{wf.read().strip()}`\n\n")
        f.write("| Run Date | Horizon | Symbol | Entry (₹) | Pred % | Actual/Peak (₹) | Actual % | Result |\n")
        f.write("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n")
        for r in reversed(evaluated[-40:]):
            f.write(
                f"| {r['run_date']} | {r['horizon'].upper()} | {r['symbol']} | "
                f"{r['entry_price']} | {r['pred_return_pct']}% | {r['actual_price']} | "
                f"{r['actual_return_pct']}% | **{r['direction_hit']}** |\n"
            )
    return summary


def compute_features(df):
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


def score_df(df, ticker, horizon, weights):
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
