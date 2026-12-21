import csv
import datetime as dt
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import yfinance as yf

from engine import get_ai_reason, get_nifty500, get_nifty_context, score_df

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
HISTORY_FILE = "predictions_history.csv"
WEIGHTS_FILE = "model_weights.json"
SCORECARD_FILE = "SCORECARD.md"
README_FILE = "README.md"

DEFAULT_WEIGHTS = {
    "min_vol_surge": 1.1,
    "min_confidence": 25,
    "upside_multiplier": 1.0,
    "prob_weight": 0.55,
    "vol_weight": 0.25,
    "rs_weight": 0.20,
}

CSV_HEADERS = [
    "date",
    "horizon",
    "symbol",
    "entry_price",
    "target_price",
    "pred_return_pct",
    "confidence",
    "vol_surge",
    "rs_21d",
    "reason",
    "status",
    "actual_high",
    "actual_close",
    "actual_return_pct",
]


def load_weights():
    if os.path.exists(WEIGHTS_FILE):
        try:
            with open(WEIGHTS_FILE, "r", encoding="utf-8") as f:
                saved = json.load(f)
                return {**DEFAULT_WEIGHTS, **saved}
        except Exception:
            pass
    return DEFAULT_WEIGHTS.copy()


def save_weights(weights):
    with open(WEIGHTS_FILE, "w", encoding="utf-8") as f:
        json.dump(weights, f, indent=2)


def load_history():
    if not os.path.exists(HISTORY_FILE):
        return []
    rows = []
    with open(HISTORY_FILE, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def save_history(rows):
    with open(HISTORY_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_HEADERS)
        writer.writeheader()
        for row in rows:
            clean_row = {k: row.get(k, "") for k in CSV_HEADERS}
            writer.writerow(clean_row)


def load_json_safe(path, default_horizon):
    if not os.path.exists(path):
        return {
            "updated_at": "Not run yet",
            "regime": "N/A",
            "horizon": default_horizon,
            "picks": [],
        }
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            return {
                "updated_at": "Legacy Format (Run scan to refresh)",
                "regime": "N/A",
                "horizon": default_horizon,
                "picks": data,
            }
        return data
    except Exception:
        return {
            "updated_at": "Error reading JSON",
            "regime": "N/A",
            "horizon": default_horizon,
            "picks": [],
        }


def evaluate_and_tune():
    """Grades PENDING predictions against actual market prices and tunes weights."""
    rows = load_history()
    if not rows:
        print("No history rows found to grade.", flush=True)
        return

    today_str = dt.datetime.now(IST).strftime("%Y-%m-%d")
    updated_count = 0

    for row in rows:
        if row.get("status", "PENDING") != "PENDING":
            continue

        pred_date_str = row.get("date", "")
        horizon = row.get("horizon", "day")
        symbol = row.get("symbol", "")
        if not pred_date_str or not symbol:
            continue

        try:
            pred_date = dt.date.fromisoformat(pred_date_str)
            today_date = dt.date.fromisoformat(today_str)
            days_elapsed = (today_date - pred_date).days

            if horizon == "month" and days_elapsed < 28:
                continue

            ticker = f"{symbol}.NS"
            hist = yf.Ticker(ticker).history(
                start=pred_date_str,
                end=(today_date + dt.timedelta(days=2)).isoformat(),
                interval="1d",
            )
            if hist.empty:
                continue

            entry = float(row.get("entry_price", 0))
            target = float(row.get("target_price", 0))
            if entry <= 0 or target <= 0:
                continue

            period_high = float(hist["High"].max())
            latest_close = float(hist["Close"].iloc[-1])
            actual_ret = ((period_high - entry) / entry) * 100

            row["actual_high"] = f"{period_high:.2f}"
            row["actual_close"] = f"{latest_close:.2f}"
            row["actual_return_pct"] = f"{actual_ret:+.2f}%"

            if period_high >= target:
                row["status"] = "TRUE (WIN)"
                updated_count += 1
            elif horizon == "day" and days_elapsed >= 1:
                row["status"] = "MISSED"
                updated_count += 1
            elif horizon == "month" and days_elapsed >= 28:
                row["status"] = "MISSED"
                updated_count += 1
        except Exception as e:
            print(f"Grade error for {symbol}: {e}", flush=True)

    save_history(rows)

    graded = [r for r in rows if r.get("status") in ("TRUE (WIN)", "MISSED")]
    if len(graded) >= 5:
        wins = sum(1 for r in graded if r.get("status") == "TRUE (WIN)")
        win_rate = wins / len(graded)
        weights = load_weights()
        if win_rate < 0.40:
            weights["min_confidence"] = min(65, weights["min_confidence"] + 3)
            weights["min_vol_surge"] = round(min(2.0, weights["min_vol_surge"] + 0.1), 2)
        elif win_rate > 0.65:
            weights["min_confidence"] = max(20, weights["min_confidence"] - 2)
        save_weights(weights)

    print(f"Graded {updated_count} predictions.", flush=True)


def update_scorecard():
    rows = load_history()
    graded = [r for r in rows if r.get("status") in ("TRUE (WIN)", "MISSED")]
    wins = sum(1 for r in graded if r.get("status") == "TRUE (WIN)")
    losses = sum(1 for r in graded if r.get("status") == "MISSED")
    pending = sum(1 for r in rows if r.get("status", "PENDING") == "PENDING")
    win_rate = (wins / len(graded) * 100) if graded else 0.0

    now_ist = dt.datetime.now(IST).strftime("%Y-%m-%d %H:%M IST")
    lines = [
        "# AI Market Predictor Scorecard",
        "",
        f"**Last Updated:** {now_ist}",
        "",
        "## Performance Summary",
        "",
        "| Metric | Value |",
        "| :--- | :--- |",
        f"| **Win Rate** | **{win_rate:.1f}%** ({wins}W / {losses}L) |",
        f"| **Total Graded** | {len(graded)} |",
        f"| **Pending Active Picks** | {pending} |",
        "",
        "## Recent Predictions Log",
        "",
        "| Date | Horizon | Symbol | Entry (₹) | Target (₹) | Actual High (₹) | Status |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]

    for r in reversed(rows[-30:]):
        lines.append(
            f"| {r.get('date', '')} | {r.get('horizon', '')} | **{r.get('symbol', '')}** | "
            f"{r.get('entry_price', '')} | {r.get('target_price', '')} | "
            f"{r.get('actual_high', '-') or '-'} | {r.get('status', 'PENDING')} |"
        )

    with open(SCORECARD_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def format_picks_table(data, title):
    updated = data.get("updated_at", "N/A")
    regime = data.get("regime", "N/A")
    picks = data.get("picks", [])

    lines = [
        f"## {title}",
        "",
        f"**Updated:** {updated} | **Regime:** {regime}",
        "",
        "| Symbol | Price (₹) | Target (₹) | Est. Return | Conf | Vol Surge | RS (21D) | AI Catalyst |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]

    if not picks:
        lines.append("| *No qualifying breakouts found* | - | - | - | - | - | - | - |")
    else:
        for p in picks:
            sym = p.get("symbol", "")
            price = p.get("price", 0)
            target = p.get("target_price", p.get("target", 0))
            ret = p.get("pred_return_pct", 0)
            ret_str = f"+{float(ret):.2f}%" if not isinstance(ret, str) else ret
            conf = p.get("confidence", p.get("conf", 0))
            conf_str = f"{conf}%" if not str(conf).endswith("%") else str(conf)
            vol = p.get("vol_surge", 0)
            vol_str = f"{vol}x" if not str(vol).endswith("x") else str(vol)
            rs = p.get("rs_21d", 0)
            rs_str = f"{float(rs):+.1f}%" if not isinstance(rs, str) else rs
            reason = p.get("reason", p.get("catalyst", "Momentum breakout"))
            lines.append(
                f"| **{sym}** | {price} | {target} | {ret_str} | {conf_str} | {vol_str} | {rs_str} | {reason} |"
            )

    lines.append("")
    return "\n".join(lines)


def update_readme(day_data, month_data):
    lines = [
        "# AI Market Predictor (NSE 500)",
        "",
        "Automated machine-learning breakout scanner & self-tuning scorecard for Indian equities.",
        "",
        format_picks_table(day_data, "Daily Breakout Picks (Day Horizon)"),
        format_picks_table(month_data, "Monthly Swing Picks (Month Horizon)"),
        "Track live win rate and historical grades in [SCORECARD.md](SCORECARD.md).",
        "",
    ]
    with open(README_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def run_scan_for_horizon(horizon, symbols, raw_data, weights, nifty_df, regime_label, regime_mult, top_n):
    print(f"Scoring {len(symbols)} stocks for horizon: {horizon}...", flush=True)
    scored = []

    def worker(sym):
        try:
            if isinstance(raw_data.columns, pd.MultiIndex):
                if sym not in raw_data.columns.get_level_values(0):
                    return None
                df = raw_data[sym].dropna()
            else:
                df = raw_data.dropna()
            return score_df(df, sym, horizon, weights, nifty_df, regime_mult)
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=12) as pool:
        futures = [pool.submit(worker, s) for s in symbols]
        for fut in as_completed(futures):
            res = fut.result()
            if res:
                scored.append(res)

