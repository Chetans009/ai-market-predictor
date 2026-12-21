import os, json
from datetime import datetime, timedelta
import yfinance as yf
from run_predictor import (
    HORIZON, TOP_N, EVENT_NAME, LATEST_JSON, README_FILE, SCORECARD_FILE,
    load_weights, load_history, save_history, evaluate_and_tune,
    get_nifty_context, get_nifty500, score_df, get_ai_reason
)

def main():
    weights = load_weights()
    rows = evaluate_and_tune(load_history())
    nifty_df, regime_label, regime_mult = get_nifty_context()
    now_utc = datetime.utcnow()
    today_str = now_utc.strftime("%Y-%m-%d")
    now_str = now_utc.strftime("%Y-%m-%d %H:%M")

    if now_utc.hour < 10 or EVENT_NAME == "workflow_dispatch":
        universe = get_nifty500()
        scored = []
        for i in range(0, len(universe), 100):
            batch = universe[i:i + 100]
            raw = yf.download(batch, period="1y", interval="1d", group_by="ticker", progress=False, threads=True)
            if raw is not None and not raw.empty:
                avail = set(raw.columns.get_level_values(0))
                for t in batch:
                    if t in avail:
                        res = score_df(raw[t], t, HORIZON, weights, nifty_df, regime_mult)
                        if res:
                            scored.append(res)
        top_picks = sorted(scored, key=lambda x: x["score"], reverse=True)[:TOP_N]
        t_date = (now_utc + timedelta(days=(0 if HORIZON == "day" else 30))).strftime("%Y-%m-%d")
        existing = {(r["run_date"], r["horizon"], r["symbol"]) for r in rows}
        for s in top_picks:
            s["reason"] = get_ai_reason(s)
            if (today_str, HORIZON, s["symbol"]) not in existing:
                rows.append({
                    "run_date": today_str, "horizon": HORIZON, "symbol": s["symbol"],
                    "entry_price": f"{s['price']:.2f}", "pred_return_pct": f"{s['pred_return_pct']:.2f}",
                    "target_price": f"{s['target_price']:.2f}", "target_date": t_date,
                    "vol_surge": str(s["vol_surge"]), "actual_price": "",
                    "actual_return_pct": "", "direction_hit": "", "status": "PENDING"
                })
        with open(LATEST_JSON, "w", encoding="utf-8") as f:
            json.dump(top_picks, f, indent=2)
        save_history(rows)

    ev = [r for r in rows if r.get("status") == "EVALUATED"]
    pend = [r for r in rows if r.get("status") == "PENDING"]
    wins = sum(1 for r in ev if "TRUE" in r["direction_hit"])
    summary = f"Evaluated: **{len(ev)}** | Came True: **{(wins/len(ev))*100:.1f}%** ({wins}/{len(ev)}) | Pending: **{len(pend)}**" if ev else f"Pending evaluation: **{len(pend)}** picks awaiting 3:45 PM IST close."

    with open(SCORECARD_FILE, "w", encoding="utf-8") as f:
        f.write(f"# AI Market Predictor Scorecard\n\n{summary}\n\n| Date | Horizon | Symbol | Entry | Pred % | Actual/High | Actual % | Outcome |\n| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n")
        for r in reversed(ev[-50:]):
            mark = "✅ TRUE" if "TRUE" in r["direction_hit"] else "❌ MISSED"
            f.write(f"| {r['run_date']} | {r['horizon'].upper()} | {r['symbol']} | {r['entry_price']} | {r['pred_return_pct']}% | {r['actual_price']} | {r['actual_return_pct']}% | **{mark}** |\n")

    md = [f"# NSE AI Market Predictor (Nifty 500 Automated Dashboard)\n*Last updated: **{now_str} UTC** | Market Regime: **{regime_label}***\n\n## 1. Self-Learning Effectiveness Scorecard\n{summary}\n"]
    if ev:
        md.append("## 2. Post-Market Comparison (Which Predictions Came True)\n| Date | Horizon | Symbol | Entry (₹) | Pred % | Actual/High (₹) | Actual % | Result |\n| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
        for r in reversed(ev[-15:]):
            mark = "✅ TRUE" if "TRUE" in r["direction_hit"] else "❌ MISSED"
            md.append(f"| {r['run_date']} | {r['horizon'].upper()} | **{r['symbol']}** | ₹{r['entry_price']} | +{r['pred_return_pct']}% | ₹{r['actual_price']} | {r['actual_return_pct']}% | **{mark}** |")
        md.append("")
    for hk, title in [("day", "3. Top 10 Short-Term Breakout Picks (Day Range)"), ("month", "4. Top 10 Positional Momentum Picks (Month Range)")]:
        md.append(f"## {title}")
        fn = f"latest_{hk}.json"
        if os.path.exists(fn):
            with open(fn, "r", encoding="utf-8") as f:
                items = json.load(f)
            if items:
                md.append("| Rank | Symbol | CMP (₹) | Est. Move | Target (₹) | Alpha vs Nifty | Vol Surge | Conf | AI Catalyst |\n| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
                for i, s in enumerate(items, 1):
                    md.append(f"| {i} | **{s['symbol']}** | ₹{s['price']} | **+{s['pred_return_pct']}%** | ₹{s['target_price']} | {s.get('rs_21d', 0):+.1f}% | {s['vol_surge']}x | {s['confidence']}% | {s.get('reason', '')} |")
                md.append("")
    with open(README_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(md))

main()
