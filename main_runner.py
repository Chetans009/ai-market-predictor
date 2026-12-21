import csv
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
import yfinance as yf
from engine import get_ai_reason, get_nifty500, get_nifty_context, score_df

IST = timezone(timedelta(hours=5, minutes=30))
HISTORY_FILE = "predictions_history.csv"
SCORECARD_FILE = "SCORECARD.md"
WEIGHTS_FILE = "model_weights.json"
README_FILE = "README.md"

CSV_HEADERS = [
    "run_date", "horizon", "symbol", "entry_price", "pred_return_pct",
    "target_price", "target_date", "vol_surge", "actual_price",
    "actual_return_pct", "direction_hit", "status"
]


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
    with open(WEIGHTS_FILE, "w", encoding="utf-8") as f:
        json.dump(base, f, indent=2)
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
    now_ist = datetime.now(IST)
    today_str = now_ist.strftime("%Y-%m-%d")
    closed = (now_ist.hour > 15 or (now_ist.hour == 15 and now_ist.minute >= 30)) or (
        os.environ.get("RUN_MODE", "").lower() == "grade"
    )
    updated = False

    for r in rows:
        if r.get("status") == "PENDING" and (
            (r.get("horizon") == "day" and closed)
            or (r.get("target_date", "") <= today_str and closed)
        ):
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
            wr = sum(1 for r in ev if "TRUE" in r.get("direction_hit", "")) / len(ev)
            if wr < 0.45:
                w["min_vol_surge"] = round(min(w["min_vol_surge"] + 0.15, 1.25), 2)
            elif wr > 0.65:
                w["min_vol_surge"] = round(max(w["min_vol_surge"] - 0.1, 1.1), 2)
            with open(WEIGHTS_FILE, "w", encoding="utf-8") as f:
                json.dump(w, f, indent=2)

    update_scorecard(rows)
    return rows


def update_scorecard(rows):
    ev = [r for r in rows if r.get("status") == "EVALUATED"]
    total = len(ev)
    wins = sum(1 for r in ev if "TRUE" in r.get("direction_hit", ""))
    win_rate = (wins / total * 100) if total > 0 else 0.0

    lines = [
        "# NSE AI Predictor Scorecard\n",
        f"- **Evaluated Predictions:** {total}",
        f"- **Wins (`TRUE`):** {wins}",
        f"- **Missed (`MISSED`):** {total - wins}",
        f"- **Win Rate:** **{win_rate:.1f}%**\n",
        "## Recent Graded Picks",
        "| Run Date | Horizon | Symbol | Entry | Target | Actual High | Return | Result |",
        "| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in reversed(ev[-25:]):
        lines.append(
            f"| {r['run_date']} | {r['horizon'].upper()} | **{r['symbol']}** | "
            f"{r['entry_price']} | {r['target_price']} | {r['actual_price']} | "
            f"{r['actual_return_pct']}% | **{r['direction_hit']}** |"
        )
    with open(SCORECARD_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def fetch_and_score(ticker, horizon, weights, nifty_df, regime_mult):
    try:
        df = yf.Ticker(ticker).history(period="1y", interval="1d")
        return score_df(df, ticker, horizon, weights, nifty_df, regime_mult)
    except Exception:
        return None


def update_readme(latest_day, latest_month):
    lines = [
        "# AI Market Predictor (NSE 500)",
        "Automated machine-learning breakout scanner & self-tuning scorecard for Indian equities.\n",
    ]
    for label, data in [("Daily Breakout Picks (Day Horizon)", latest_day), ("Monthly Swing Picks (Month Horizon)", latest_month)]:
        if not data:
            continue

        # Support both new dict schema and legacy list schema
        if isinstance(data, list):
            updated_at = "Legacy Format (Run monthly scan to refresh)"
            regime = "N/A"
            picks = data
        else:
            updated_at = data.get("updated_at", "N/A")
            regime = data.get("regime", "N/A")
            picks = data.get("picks", [])

        lines.append(f"## {label}")
        lines.append(f"**Updated:** {updated_at} | **Regime:** `{regime}`\n")
        lines.append("| Symbol | Price (₹) | Target (₹) | Est. Return | Conf | Vol Surge | RS (21D) | AI Catalyst |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |")
        if picks:
            for p in picks:
                lines.append(
                    f"| **{p.get('symbol', '-')}** | {p.get('price', '-')} | {p.get('target_price', '-')} | "
                    f"+{p.get('pred_return_pct', 0)}% | {p.get('confidence', '-')}% | {p.get('vol_surge', '-')}x | "
                    f"{p.get('rs_21d', 0):+.1f}% | {p.get('reason', '-')} |"
                )
        else:
            lines.append("| *No qualifying breakouts found* | - | - | - | - | - | - | - |")
        lines.append("")

    lines.append("---\nTrack live win rate and historical grades in SCORECARD.md.")
    with open(README_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def run():
    mode = os.environ.get("RUN_MODE", "predict").lower()
    horizon = os.environ.get("HORIZON", "day").lower()
    top_n = int(os.environ.get("TOP_N", "10"))

    rows = load_history()
    rows = evaluate_and_tune(rows)

    if mode == "grade":
        print("Grading complete.")
        return

    weights = load_weights()
    nifty_df, regime_label, regime_mult = get_nifty_context()
    universe = get_nifty500()
    print(f"Scanning {len(universe)} NSE stocks | Horizon: {horizon} | Regime: {regime_label}")

    scored = []
    with ThreadPoolExecutor(max_workers=12) as pool:
        futures = {
            pool.submit(fetch_and_score, t, horizon, weights, nifty_df, regime_mult): t
            for t in universe
        }
        for fut in as_completed(futures):
            res = fut.result()
            if res:
                scored.append(res)

    scored.sort(key=lambda x: x["score"], reverse=True)
    top_picks = scored[:top_n]

    for p in top_picks:
        p["reason"] = get_ai_reason(p)

    now_ist = datetime.now(IST)
    run_date = now_ist.strftime("%Y-%m-%d")
    target_date = (now_ist + timedelta(days=1 if horizon == "day" else 30)).strftime("%Y-%m-%d")

    latest_payload = {
        "updated_at": now_ist.strftime("%Y-%m-%d %H:%M IST"),
        "horizon": horizon,
        "regime": regime_label,
        "picks": top_picks,
    }
    latest_file = f"latest_{horizon}.json"
    with open(latest_file, "w", encoding="utf-8") as f:
        json.dump(latest_payload, f, indent=2)

    # Remove duplicate pending rows for the same date & horizon before appending
    rows = [r for r in rows if not (r.get("run_date") == run_date and r.get("horizon") == horizon and r.get("status") == "PENDING")]
    for p in top_picks:
        rows.append({
            "run_date": run_date,
            "horizon": horizon,
            "symbol": p["symbol"],
            "entry_price": f"{p['price']:.2f}",
            "pred_return_pct": f"{p['pred_return_pct']:.2f}",
            "target_price": f"{p['target_price']:.2f}",
            "target_date": target_date,
            "vol_surge": f"{p['vol_surge']:.2f}",
            "actual_price": "",
            "actual_return_pct": "",
            "direction_hit": "",
            "status": "PENDING",
        })
    save_history(rows)

    day_data = json.load(open("latest_day.json")) if os.path.exists("latest_day.json") else None
    month_data = json.load(open("latest_month.json")) if os.path.exists("latest_month.json") else None
    update_readme(day_data, month_data)
    print(f"Done. Saved {len(top_picks)} picks to {latest_file} and updated README.md.")

if __name__ == "__main__":
    run()
