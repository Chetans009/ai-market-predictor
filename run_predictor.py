import os
import sys
import csv
import json
import subprocess
import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta
import yfinance as yf

horizon = os.environ.get("HORIZON", "day").lower()
top_n = os.environ.get("TOP_N", "10")
groq_key = os.environ.get("GROQ_API_KEY", "").strip()

HISTORY_FILE = "predictions_history.csv"
SCORECARD_FILE = "SCORECARD.md"
WEIGHTS_FILE = "model_weights.json"

CSV_HEADERS = [
    "run_date", "horizon", "symbol", "entry_price", "pred_return_pct",
    "target_price", "target_date", "vol_surge", "actual_price",
    "actual_return_pct", "direction_hit", "status"
]

def load_history() -> list[dict]:
    if not os.path.exists(HISTORY_FILE):
        return []
    with open(HISTORY_FILE, mode="r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def save_history(rows: list[dict]):
    with open(HISTORY_FILE, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_HEADERS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

def evaluate_and_self_tune(rows: list[dict]) -> list[dict]:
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
                        # For daily breakouts, check intraday peak hit or close; for month, check window peak/close
                        window = hist.loc[:valid_dates[0]]
                        peak_price = float(window["High"].max())
                        close_price = float(hist.loc[valid_dates[0]]["Close"])
                        eval_price = max(peak_price, close_price)

                        entry_price = float(row["entry_price"])
                        actual_ret = ((eval_price - entry_price) / entry_price) * 100
                        pred_ret = float(row["pred_return_pct"])

                        # Consider a WIN if stock moved >= +3% (day) or >= +15% (month) in predicted direction
                        min_win_move = 3.0 if row["horizon"] == "day" else 15.0
                        is_win = actual_ret >= min_win_move

                        row["actual_price"] = f"{eval_price:.2f}"
                        row["actual_return_pct"] = f"{actual_ret:.2f}"
                        row["direction_hit"] = "WIN" if is_win else "LOSS"
                        row["status"] = "EVALUATED"
                        updated = True
            except Exception as e:
                sys.stderr.write(f"Eval skip {ticker}: {e}\n")

    if updated:
        save_history(rows)
        auto_tune_weights(rows)
    return rows

def auto_tune_weights(rows: list[dict]):
    """Automatically adjusts model_weights.json based on recent evaluated outcomes."""
    evaluated = [r for r in rows if r.get("status") == "EVALUATED"]
    if len(evaluated) < 5:
        return

    recent = evaluated[-30:]
    wins = [r for r in recent if r["direction_hit"] == "WIN"]
    losses = [r for r in recent if r["direction_hit"] == "LOSS"]
    win_rate = len(wins) / len(recent)

    avg_pred = sum(float(r["pred_return_pct"]) for r in recent) / len(recent)
    avg_actual = sum(float(r["actual_return_pct"]) for r in recent) / len(recent)

    weights = {
        "min_turnover_cr": 10.0,
        "min_atr_pct": 0.022,
        "min_vol_surge": 1.3,
        "prob_weight": 0.65,
        "vol_weight": 0.35,
        "upside_multiplier": 1.0,
        "min_confidence": 40
    }
    if os.path.exists(WEIGHTS_FILE):
        try:
            with open(WEIGHTS_FILE, "r", encoding="utf-8") as f:
                weights.update(json.load(f))
        except Exception:
            pass

    # 1. Tighten filters if win rate < 45%; relax slightly if > 65%
    if win_rate < 0.45:
        weights["min_vol_surge"] = round(min(weights["min_vol_surge"] + 0.15, 2.5), 2)
        weights["min_confidence"] = min(weights["min_confidence"] + 5, 70)
    elif win_rate > 0.65:
        weights["min_vol_surge"] = round(max(weights["min_vol_surge"] - 0.1, 1.1), 2)
        weights["min_confidence"] = max(weights["min_confidence"] - 3, 35)

    # 2. Shift weight toward volume surge if winning picks had higher volume surges than losing picks
    win_vol = sum(float(r.get("vol_surge") or 1.5) for r in wins) / max(len(wins), 1)
    loss_vol = sum(float(r.get("vol_surge") or 1.5) for r in losses) / max(len(losses), 1)
    if win_vol > loss_vol * 1.15:
        weights["vol_weight"] = round(min(weights["vol_weight"] + 0.05, 0.60), 2)
        weights["prob_weight"] = round(1.0 - weights["vol_weight"], 2)

    # 3. Calibrate upside target multiplier against actual realized gains
    if avg_pred > 0 and avg_actual > 0:
        ratio = max(0.6, min(1.4, avg_actual / avg_pred))
        weights["upside_multiplier"] = round(0.7 * weights["upside_multiplier"] + 0.3 * ratio, 2)

    with open(WEIGHTS_FILE, "w", encoding="utf-8") as f:
        json.dump(weights, f, indent=2)

def write_scorecard(rows: list[dict]):
    evaluated = [r for r in rows if r.get("status") == "EVALUATED"]
    pending = [r for r in rows if r.get("status") == "PENDING"]

    print("\n=== DAILY SELF-LEARNING SCORECARD (OLD RUNS VS ACTUAL) ===")
    if not evaluated:
        print(f"No matured predictions graded yet ({len(pending)} pending next market close).\n")
        return

    wins = sum(1 for r in evaluated if r["direction_hit"] == "WIN")
    win_rate = (wins / len(evaluated)) * 100
    avg_pred = sum(float(r["pred_return_pct"]) for r in evaluated) / len(evaluated)
    avg_actual = sum(float(r["actual_return_pct"]) for r in evaluated) / len(evaluated)

    summary = (
        f"Evaluated: {len(evaluated)} | Breakout Win Rate: {win_rate:.1f}% ({wins}/{len(evaluated)}) | "
        f"Avg Pred: {avg_pred:+.2f}% vs Avg Peak/Actual: {avg_actual:+.2f}% | Pending: {len(pending)}"
    )
    print(summary + "\n")

    with open(SCORECARD_FILE, "w", encoding="utf-8") as f:
        f.write("# AI Market Predictor — Daily Self-Learning Scorecard\n\n")
        f.write(f"**Performance Summary:** {summary}\n\n")
        if os.path.exists(WEIGHTS_FILE):
            with open(WEIGHTS_FILE, "r", encoding="utf-8") as wf:
                f.write(f"**Active Auto-Tuned Weights:** `{wf.read().strip()}`\n\n")
        f.write("| Run Date | Horizon | Symbol | Entry (₹) | Pred % | Actual/Peak (₹) | Actual % | Result |\n")
        f.write("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n")
        for r in reversed(evaluated[-40:]):
            f.write(
                f"| {r['run_date']} | {r['horizon'].upper()} | {r['symbol']} | "
                f"{r['entry_price']} | {r['pred_return_pct']}% | {r['actual_price']} | "
                f"{r['actual_return_pct']}% | **{r['direction_hit']}** |\n"
            )

def get_free_news(symbol: str) -> str:
    try:
        q = urllib.parse.quote(f"{symbol} NSE stock news")
        url = f"https://google.com{q}&hl=en-IN&gl=IN&ceid=IN:en"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            xml_data = resp.read()
        root = ET.fromstring(xml_data)
        titles = [item.find("title").text for item in root.findall(".//item")[:3] if item.find("title") is not None]
        return " | ".join(titles) if titles else "No recent headlines."
    except Exception:
        return "No recent headlines."

def get_cloud_ai_reason(stock: dict, headlines: str) -> str:
    if not groq_key:
        return "Set GROQ_API_KEY secret for AI summary"
    try:
        payload = json.dumps({
            "model": "llama-3.1-8b-instant",
            "messages": [
                {
                    "role": "user",
                    "content": (
                        f"Indian equity analyst: Summarize breakout catalyst for {stock['symbol']} (NSE) in 1 crisp sentence (max 15 words). "
                        f"Est {horizon} move: +{stock['pred_return_pct']}%, Vol surge: {stock.get('vol_surge', 1)}x, RSI: {stock['rsi']}. News: {headlines}"
                    ),
                }
            ],
            "temperature": 0.3,
            "max_tokens": 60,
        }).encode("utf-8")

        req = urllib.request.Request(
            "https://groq.com",
            data=payload,
            headers={
                "Authorization": f"Bearer {groq_key}",
                "Content-Type": "application/json",
                "User-Agent": "Mozilla/5.0"
            },
            method="POST"
        )
        with urllib.request.urlopen(req, timeout=12) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"].strip().replace("\n", " ")
    except Exception as e:
        return f"High-beta momentum ({type(e).__name__})"

# 1. Compare past predictions against actual NSE prices & auto-tune weights
history_rows = load_history()
history_rows = evaluate_and_self_tune(history_rows)
write_scorecard(history_rows)

# 2. Scan today's full NSE universe & generate new predictions
print(f"=== TODAY'S TOP {top_n} HIGH-MOMENTUM PICKS [{horizon.upper()}] ===\n")
proc = subprocess.run(["python3", "engine.py", horizon, top_n], capture_output=True, text=True)
if proc.returncode != 0:
    print("ENGINE ERROR:\n", proc.stderr)
    sys.exit(1)

parsed = json.loads(proc.stdout.strip())
predictions = parsed.get("predictions", [])
if not predictions:
