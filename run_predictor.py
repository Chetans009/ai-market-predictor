def get_ai_reason(stock):
    headlines = "Market momentum"
    try:
        q = urllib.parse.quote(f"{stock['symbol']} NSE stock news")
        req = urllib.request.Request(
            f"https://google.com{q}&hl=en-IN&gl=IN&ceid=IN:en",
            headers={"User-Agent": "Mozilla/5.0"}
        )
        with urllib.request.urlopen(req, timeout=6) as resp:
            titles = [
                i.find("title").text
                for i in ET.fromstring(resp.read()).findall(".//item")[:2]
                if i.find("title") is not None
            ]
            if titles:
                headlines = " | ".join(titles)
    except Exception:
        pass
    if not GROQ_KEY:
        return f"RS vs Nifty: {stock['rs_21d']:+.1f}%"
    try:
        payload = json.dumps({
            "model": "llama-3.1-8b-instant",
            "messages": [{
                "role": "user",
                "content": f"Indian stock analyst: 1 crisp sentence (max 12 words) on {stock['symbol']} (NSE), est +{stock['pred_return_pct']}%, alpha vs Nifty {stock['rs_21d']:+.1f}%. News: {headlines}"
            }],
            "temperature": 0.3,
            "max_tokens": 45
        }).encode("utf-8")
        req = urllib.request.Request(
            "https://groq.com",
            data=payload,
            headers={"Authorization": f"Bearer {GROQ_KEY}", "Content-Type": "application/json"},
            method="POST"
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            return json.loads(resp.read().decode("utf-8"))["choices"][0]["message"]["content"].strip().replace("\n", " ").replace("|", "-")
    except Exception:
        return f"RS vs Nifty: {stock['rs_21d']:+.1f}%"

def main():
    weights, rows = load_weights(), evaluate_and_tune(load_history())
    nifty_df, regime_label, regime_mult = get_nifty_context()
    now_utc = datetime.utcnow()
    today_str, now_str = now_utc.strftime("%Y-%m-%d"), now_utc.strftime("%Y-%m-%d %H:%M")

    if now_utc.hour < 10 or EVENT_NAME == "workflow_dispatch":
        universe = get_nifty500()
        scored = []
        for i in range(0, len(universe), 100):
            batch = universe[i:i+100]
            raw = yf.download(batch, period="1y", interval="1d", group_by="ticker", progress=False, threads=True)
            if raw is not None and not raw.empty:
                avail = set(raw.columns.get_level_values(0))
                for t in batch:
                    if t in avail and (res := score_df(raw[t], t, HORIZON, weights, nifty_df, regime_mult)):
                        scored.append(res)
        top_picks = sorted(scored, key=lambda x: x["score"], reverse=True)[:TOP_N]
        t_date = (now_utc + timedelta(days=(0 if HORIZON == "day" else 30))).strftime("%Y-%m-%d")
        existing = {(r["run_date"], r["horizon"], r["symbol"]) for r in rows}
        for idx, s in enumerate(top_picks, 1):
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
    summary = (
        f"Evaluated: **{len(ev)}** | Came True: **{(wins/len(ev))*100:.1f}%** ({wins}/{len(ev)}) | Pending: **{len(pend)}**"
        if ev else f"Pending evaluation: **{len(pend)}** picks awaiting 3:45 PM IST close."
    )

    with open(SCORECARD_FILE, "w", encoding="utf-8") as f:
        f.write(f"# AI Market Predictor Scorecard\n\n{summary}\n\n| Date | Horizon | Symbol | Entry | Pred % | Actual/High | Actual % | Outcome |\n| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n")
        for r in reversed(ev[-50:]):
            mark = "✅ TRUE" if "TRUE" in r["direction_hit"] else "❌ MISSED"
            f.write(f"| {r['run_date']} | {r['horizon'].upper()} | {r['symbol']} | {r['entry_price']} | {r['pred_return_pct']}% | {r['actual_price']} | {r['actual_return_pct']}% | **{mark}** |\n")

    md = [
        "# NSE AI Market Predictor (Nifty 500 Automated Dashboard)",
        f"*Last updated: **{now_str} UTC** | Market Regime: **{regime_label}***\n",
        "## 1. Self-Learning Effectiveness Scorecard",
        f"{summary}\n"
    ]
    if ev:
        md.append("## 2. Post-Market Comparison (Which Predictions Came True)")
        md.append("| Date | Horizon | Symbol | Entry (₹) | Pred % | Actual/High (₹) | Actual % | Result |\n| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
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
