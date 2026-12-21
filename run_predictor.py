import os, io, csv, json, urllib.request, urllib.parse, warnings
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta
import numpy as np, pandas as pd, yfinance as yf
from sklearn.ensemble import GradientBoostingClassifier

warnings.filterwarnings("ignore")

HORIZON = os.environ.get("HORIZON", "day").lower()
TOP_N = int(os.environ.get("TOP_N", "10"))
GROQ_KEY = os.environ.get("GROQ_API_KEY", "").strip()
EVENT_NAME = os.environ.get("GITHUB_EVENT_NAME", "")

HISTORY_FILE = "predictions_history.csv"
SCORECARD_FILE = "SCORECARD.md"
WEIGHTS_FILE = "model_weights.json"
README_FILE = "README.md"
LATEST_JSON = f"latest_{HORIZON}.json"
CSV_HEADERS = ["run_date", "horizon", "symbol", "entry_price", "pred_return_pct", "target_price", "target_date", "vol_surge", "actual_price", "actual_return_pct", "direction_hit", "status"]
NIFTY500_URL = "https://niftyindices.com"

FALLBACK_UNIVERSE = [
    "SUZLON.NS", "IREDA.NS", "RVNL.NS", "IRFC.NS", "MAZDOCK.NS", "COCHINSHIP.NS",
    "BSE.NS", "CDSL.NS", "ANGELONE.NS", "KAYNES.NS", "DIXON.NS", "TRENT.NS",
    "ETERNAL.NS", "PAYTM.NS", "POLICYBZR.NS", "HAL.NS", "BEL.NS", "BHEL.NS",
    "KPITTECH.NS", "PERSISTENT.NS", "COFORGE.NS", "POLYCAB.NS", "KEI.NS",
    "TATAELXSI.NS", "JIOFIN.NS", "ADANIPOWER.NS", "ADANIGREEN.NS", "NHPC.NS",
    "SJVN.NS", "HUDCO.NS", "NBCC.NS", "NCC.NS", "KALYANKJIL.NS", "TITAGARH.NS",
    "RELIANCE.NS", "INFY.NS", "SBIN.NS", "TMPV.NS", "ADANIENT.NS", "BAJFINANCE.NS",
    "TATAPOWER.NS", "TATASTEEL.NS", "VEDL.NS", "HINDZINC.NS", "NMDC.NS",
    "BANKBARODA.NS", "PNB.NS", "CANBK.NS", "IDFCFIRSTB.NS", "FEDERALBNK.NS"
]

def get_nifty500():
    try:
        req = urllib.request.Request(NIFTY500_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=12) as resp:
            df = pd.read_csv(io.StringIO(resp.read().decode("utf-8", errors="ignore")))
        df.columns = [c.strip() for c in df.columns]
        syms = [f"{s.strip()}.NS" for s in df["Symbol"].dropna().unique() if str(s).strip().isalnum()]
        if len(syms) >= 200:
            return syms[:500]
    except Exception:
        pass
    return FALLBACK_UNIVERSE

def load_weights():
    base = {"min_vol_surge": 1.1, "prob_weight": 0.65, "vol_weight": 0.35, "upside_multiplier": 1.0, "min_confidence": 25}
    if os.path.exists(WEIGHTS_FILE):
        try:
            with open(WEIGHTS_FILE, "r", encoding="utf-8") as f:
                base.update(json.load(f))
        except Exception:
            pass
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
    now_utc = datetime.utcnow()
    today_str = now_utc.strftime("%Y-%m-%d")
    is_manual = (EVENT_NAME == "workflow_dispatch")
    market_closed = (now_utc.hour >= 10) or is_manual
    updated = False

    for r in rows:
        if r.get("status") != "PENDING":
            continue
        t_date = r.get("target_date", "")
        # On manual run or after 3:30 PM IST, grade all pending DAY picks immediately; MONTH picks grade when target_date arrives
        can_eval = (r.get("horizon") == "day" and market_closed) or (t_date <= today_str and market_closed)
        if can_eval:
            try:
                hist = yf.Ticker(f"{r['symbol']}.NS").history(period="1mo")
                if not hist.empty:
                    hist.index = hist.index.strftime("%Y-%m-%d")
                    valid = [d for d in hist.index if d >= r["run_date"]]
                    eval_df = hist.loc[valid] if valid else hist.tail(1)
                    eval_p = max(float(eval_df["High"].max()), float(eval_df["Close"].iloc[-1]))
                    entry_p = float(r["entry_price"])
                    act_ret = ((eval_p - entry_p) / entry_p) * 100
                    win_t = 3.0 if r["horizon"] == "day" else 15.0
                    r["actual_price"], r["actual_return_pct"] = f"{eval_p:.2f}", f"{act_ret:.2f}"
                    r["direction_hit"], r["status"] = ("TRUE (WIN)" if act_ret >= win_t else "MISSED"), "EVALUATED"
                    updated = True
                    print(f"[GRADED] {r['symbol']} ({r['horizon'].upper()}): Entry ₹{entry_p} -> Actual/High ₹{eval_p:.2f} ({act_ret:+.2f}%) => {r['direction_hit']}")
            except Exception as e:
                print(f"[SKIP EVAL] {r['symbol']}: {e}")

    if updated:
        save_history(rows)
        ev = [r for r in rows if r.get("status") == "EVALUATED"][-30:]
        if len(ev) >= 5:
            w = load_weights()
            wr = sum(1 for r in ev if "TRUE" in r["direction_hit"]) / len(ev)
            if wr < 0.45:
                w["min_vol_surge"] = round(min(w["min_vol_surge"] + 0.15, 2.5), 2)
            elif wr > 0.65:
                w["min_vol_surge"] = round(max(w["min_vol_surge"] - 0.1, 1.1), 2)
            with open(WEIGHTS_FILE, "w", encoding="utf-8") as f:
                json.dump(w, f, indent=2)
    return rows

def get_scorecard(rows):
    ev = [r for r in rows if r.get("status") == "EVALUATED"]
    pend = [r for r in rows if r.get("status") == "PENDING"]
    if not ev:
        return f"Pending evaluation: **{len(pend)}** picks awaiting 3:45 PM IST market close."
    wins = sum(1 for r in ev if "TRUE" in r["direction_hit"])
    summary = f"Evaluated: **{len(ev)}** | Came True: **{(wins/len(ev))*100:.1f}%** ({wins}/{len(ev)}) | Pending: **{len(pend)}**"
    with open(SCORECARD_FILE, "w", encoding="utf-8") as f:
        f.write(f"# AI Market Predictor Scorecard\n\n{summary}\n\n| Date | Horizon | Symbol | Entry | Pred % | Actual/High | Actual % | Outcome |\n| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n")
        for r in reversed(ev[-50:]):
            mark = "✅ TRUE" if "TRUE" in r["direction_hit"] else "❌ MISSED"
            f.write(f"| {r['run_date']} | {r['horizon'].upper()} | {r['symbol']} | {r['entry_price']} | {r['pred_return_pct']}% | {r['actual_price']} | {r['actual_return_pct']}% | **{mark}** |\n")
    return summary

def score_df(df, ticker, horizon, weights):
    try:
        df = df.dropna(subset=["Close", "High", "Low", "Volume"]).copy()
        if len(df) < 70:
            return None
        last_close = float(df["Close"].iloc[-1])
        if last_close < 25 or (last_close * float(df["Volume"].tail(20).mean())) < 5e7:
            return None
        df["ret_1d"], df["ret_5d"], df["ret_21d"] = df["Close"].pct_change(1), df["Close"].pct_change(5), df["Close"].pct_change(21)
        tr = np.maximum(df["High"] - df["Low"], np.maximum(abs(df["High"] - df["Close"].shift(1)), abs(df["Low"] - df["Close"].shift(1))))
        df["atr_pct"] = tr.rolling(14).mean() / df["Close"]
        df["sma_20_ratio"] = df["Close"] / df["Close"].rolling(20).mean() - 1
        df["vol_surge"] = df["Volume"] / (df["Volume"].rolling(20).mean() + 1)
        curr_vol, curr_atr = float(df["vol_surge"].iloc[-1]), float(df["atr_pct"].iloc[-1])
        if curr_atr < 0.015:
            return None
        fwd = 1 if horizon == "day" else 21
        df["target"] = ((df["High"].shift(-1) / df["Close"] - 1 >= 0.04) if horizon == "day" else (df["High"].iloc[::-1].rolling(21).max().iloc[::-1].shift(-1) / df["Close"] - 1 >= 0.25)).astype(int)
        cols = ["ret_1d", "ret_5d", "ret_21d", "atr_pct", "sma_20_ratio", "vol_surge"]
        latest, train = df[cols].iloc[-1:].dropna(), df.iloc[:-fwd].dropna(subset=cols + ["target"])
        if latest.empty or len(train) < 45:
            return None
        if train["target"].sum() >= 3:
            clf = GradientBoostingClassifier(n_estimators=50, max_depth=3, learning_rate=0.05, random_state=42).fit(train[cols], train["target"])
            prob = float(clf.predict_proba(latest)[0][1])
        else:
            prob = float(np.clip(curr_atr * 10 + (curr_vol - 1) * 0.2, 0.15, 0.85))
        conf = int(np.clip(prob * 100, 15, 96))
        score = weights["prob_weight"] * prob + weights["vol_weight"] * min(curr_vol / 4.0, 1.0)
        upside = (0.055 + curr_atr * 1.1) if horizon == "day" else (0.35 + curr_atr * 3.5)
        est_ret = round(upside * (0.6 + prob) * weights["upside_multiplier"] * 100, 2)
        return {"symbol": ticker.replace(".NS", ""), "price": round(last_close, 2), "pred_return_pct": est_ret, "target_price": round(last_close * (1 + est_ret / 100), 2), "confidence": conf, "vol_surge": round(curr_vol, 2), "score": round(score, 4)}
    except Exception:
        return None

def get_ai_reason(stock):
    headlines = "Market momentum"
    try:
        q = urllib.parse.quote(f"{stock['symbol']} NSE stock news")
        req = urllib.request.Request(f"https://google.com{q}&hl=en-IN&gl=IN&ceid=IN:en", headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=6) as resp:
            titles = [i.find("title").text for i in ET.fromstring(resp.read()).findall(".//item")[:2] if i.find("title") is not None]
            if titles:
                headlines = " | ".join(titles)
    except Exception:
        pass
    if not GROQ_KEY:
        return "High-beta volume breakout"
    try:
        payload = json.dumps({"model": "llama-3.1-8b-instant", "messages": [{"role": "user", "content": f"Indian stock analyst: 1 crisp sentence (max 12 words) on {stock['symbol']} (NSE), est +{stock['pred_return_pct']}%, vol {stock['vol_surge']}x. News: {headlines}"}], "temperature": 0.3, "max_tokens": 45}).encode("utf-8")
        req = urllib.request.Request("https://groq.com", data=payload, headers={"Authorization": f"Bearer {GROQ_KEY}", "Content-Type": "application/json"}, method="POST")
