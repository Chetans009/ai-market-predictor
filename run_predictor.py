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

CSV_HEADERS = [
    "run_date", "horizon", "symbol", "entry_price", "pred_return_pct",
    "target_price", "target_date", "actual_price", "actual_return_pct",
    "direction_hit", "status"
]

def load_history() -> list[dict]:
    if not os.path.exists(HISTORY_FILE):
        return []
    with open(HISTORY_FILE, mode="r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def save_history(rows: list[dict]):
    with open(HISTORY_FILE, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_HEADERS)
        writer.writeheader()
        writer.writerows(rows)

def evaluate_past_predictions(rows: list[dict]) -> list[dict]:
    today_str = datetime.utcnow().strftime("%Y-%m-%d")
    updated = False

    for row in rows:
        if row.get("status") == "PENDING" and row.get("target_date", "") <= today_str:
            ticker = f"{row['symbol']}.NS"
            try:
                hist = yf.Ticker(ticker).history(start=row["run_date"], period="2mo")
                if not hist.empty:
                    # Get closest available trading close on or after target_date
                    hist.index = hist.index.strftime("%Y-%m-%d")
                    valid_dates = [d for d in hist.index if d >= row["target_date"]]
                    if valid_dates:
                        actual_close = float(hist.loc[valid_dates[0]]["Close"])
                        entry_price = float(row["entry_price"])
                        actual_ret = ((actual_close - entry_price) / entry_price) * 100
                        pred_ret = float(row["pred_return_pct"])

                        row["actual_price"] = f"{actual_close:.2f}"
                        row["actual_return_pct"] = f"{actual_ret:.2f}"
                        row["direction_hit"] = "WIN" if (actual_ret > 0 and pred_ret > 0) or (actual_ret < 0 and pred_ret < 0) else "LOSS"
                        row["status"] = "EVALUATED"
                        updated = True
            except Exception as e:
                sys.stderr.write(f"Eval skip {ticker}: {e}\n")

    if updated:
        save_history(rows)
    return rows

def print_and_write_scorecard(rows: list[dict]):
    evaluated = [r for r in rows if r.get("status") == "EVALUATED"]
    pending = [r for r in rows if r.get("status") == "PENDING"]

    print("\n=== MODEL EFFECTIVENESS SCORECARD (OLD RUNS VS ACTUAL) ===")
    if not evaluated:
        print(f"No matured predictions to grade yet ({len(pending)} predictions currently pending target date).\n")
        return

    wins = sum(1 for r in evaluated if r["direction_hit"] == "WIN")
    win_rate = (wins / len(evaluated)) * 100
    avg_pred = sum(float(r["pred_return_pct"]) for r in evaluated) / len(evaluated)
    avg_actual = sum(float(r["actual_return_pct"]) for r in evaluated) / len(evaluated)

    summary = (
        f"Evaluated Picks: {len(evaluated)} | Directional Win Rate: {win_rate:.1f}% ({wins}/{len(evaluated)}) | "
        f"Avg Predicted: {avg_pred:+.2f}% vs Avg Actual: {avg_actual:+.2f}% | Pending: {len(pending)}"
    )
    print(summary + "\n")

    with open(SCORECARD_FILE, "w", encoding="utf-8") as f:
        f.write("# AI Market Predictor — Live Effectiveness Scorecard\n\n")
        f.write(f"**Summary:** {summary}\n\n")
        f.write("| Run Date | Horizon | Symbol | Entry (₹) | Pred % | Actual (₹) | Actual % | Result |\n")
        f.write("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n")
        for r in reversed(evaluated[-30:]):
            f.write(
                f"| {r['run_date']} | {r['horizon'].upper()} | {r['symbol']} | "
                f"{r['entry_price']} | {r['pred_return_pct']}% | {r['actual_price']} | "
                f"{r['actual_return_pct']}% | **{r['direction_hit']}** |\n"
            )

def get_free_news(symbol: str) -> str:
    try:
        q = urllib.parse.quote(f"{symbol} NSE stock news")
        url = f"https://google.com{q}&hl=en-IN&gl=IN&ceid=IN:en".replace("$", "")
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
                        f"Indian equity analyst: Summarize outlook for {stock['symbol']} (NSE) in 1 crisp sentence (max 15 words). "
                        f"Pred {horizon} return: {stock['pred_return_pct']}%, RSI: {stock['rsi']}. News: {headlines}"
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
        return f"Technical momentum signal ({type(e).__name__})"

# 1. Evaluate previous runs first
history_rows = load_history()
history_rows = evaluate_past_predictions(history_rows)
print_and_write_scorecard(history_rows)

# 2. Generate new predictions
print(f"=== NEW CLOUD AI MARKET PREDICTIONS [{horizon.upper()} | TOP {top_n}] ===\n")
proc = subprocess.run(["python3", "engine.py", horizon, top_n], capture_output=True, text=True)
if proc.returncode != 0:
    print("ENGINE ERROR:\n", proc.stderr)
    sys.exit(1)

parsed = json.loads(proc.stdout.strip())
predictions = parsed.get("predictions", [])
if not predictions:
    print("No stock predictions returned. STDERR:\n", proc.stderr)
    sys.exit(0)

today_str = datetime.utcnow().strftime("%Y-%m-%d")
calendar_days = 7 if horizon == "day" else 30
target_date_str = (datetime.utcnow() + timedelta(days=calendar_days)).strftime("%Y-%m-%d")

# Prevent duplicate logging if run multiple times on the same day & horizon
existing_keys = {(r["run_date"], r["horizon"], r["symbol"]) for r in history_rows}

header = f"{'Rank':<5} {'Symbol':<12} {'CMP (₹)':<10} {'Est ('+str(parsed['forward_days'])+'d)':<11} {'Target (₹)':<11} {'RSI':<6} {'Conf':<6} {'Cloud AI Catalyst'}"
print(header)
print("-" * 115)

for idx, s in enumerate(predictions, 1):
    news = get_free_news(s["symbol"])
    reason = get_cloud_ai_reason(s, news)
    ret_str = f"{'+' if s['pred_return_pct'] > 0 else ''}{s['pred_return_pct']}%"
    print(f"{idx:<5} {s['symbol']:<12} {s['price']:<10} {ret_str:<11} {s['target_price']:<11} {s['rsi']:<6} {str(s['confidence'])+'%':<6} {reason}")

    if (today_str, horizon, s["symbol"]) not in existing_keys:
        history_rows.append({
            "run_date": today_str,
            "horizon": horizon,
            "symbol": s["symbol"],
            "entry_price": f"{s['price']:.2f}",
            "pred_return_pct": f"{s['pred_return_pct']:.2f}",
            "target_price": f"{s['target_price']:.2f}",
            "target_date": target_date_str,
            "actual_price": "",
            "actual_return_pct": "",
            "direction_hit": "",
            "status": "PENDING"
        })

save_history(history_rows)
