import os
import sys
import json
import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET
import subprocess

horizon = os.environ.get("HORIZON", "day").lower()
top_n = os.environ.get("TOP_N", "10")
groq_key = os.environ.get("GROQ_API_KEY", "").strip()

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

print(f"\n=== CLOUD AI MARKET PREDICTOR [{horizon.upper()} | TOP {top_n}] ===\n")

proc = subprocess.run(["python3", "engine.py", horizon, top_n], capture_output=True, text=True)
if proc.returncode != 0:
    print("ENGINE ERROR:\n", proc.stderr)
    sys.exit(1)

try:
    parsed = json.loads(proc.stdout.strip())
except Exception as e:
    print("JSON PARSE ERROR:", e, "\nRAW OUTPUT:", proc.stdout, "\nSTDERR:", proc.stderr)
    sys.exit(1)

predictions = parsed.get("predictions", [])
if not predictions:
    print("No stock predictions returned. STDERR log:\n", proc.stderr)
    sys.exit(0)

header = f"{'Rank':<5} {'Symbol':<12} {'CMP (₹)':<10} {'Est ('+str(parsed['forward_days'])+'d)':<11} {'Target (₹)':<11} {'RSI':<6} {'Conf':<6} {'Cloud AI Catalyst'}"
print(header)
print("-" * 115)

for idx, s in enumerate(predictions, 1):
    news = get_free_news(s["symbol"])
    reason = get_cloud_ai_reason(s, news)
    ret_str = f"{'+' if s['pred_return_pct'] > 0 else ''}{s['pred_return_pct']}%"
    print(f"{idx:<5} {s['symbol']:<12} {s['price']:<10} {ret_str:<11} {s['target_price']:<11} {s['rsi']:<6} {str(s['confidence'])+'%':<6} {reason}")
