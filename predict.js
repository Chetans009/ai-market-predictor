const { spawn } = require("child_process");
const Parser = require("rss-parser");

const parser = new Parser();
const horizon = (process.env.HORIZON || "day").toLowerCase();
const topN = process.env.TOP_N || "10";

async function getFreeNews(symbol) {
  try {
    const q = encodeURIComponent(`${symbol} NSE stock news`);
    const feed = await parser.parseURL(
      `https://google.com{q}&hl=en-IN&gl=IN&ceid=IN:en`
    );
    return feed.items.slice(0, 3).map((i) => i.title).join(" | ");
  } catch {
    return "No recent headlines.";
  }
}

async function getCloudAIReason(stock, headlines) {
  const apiKey = process.env.GROQ_API_KEY;
  if (!apiKey) return "Set GROQ_API_KEY secret for AI summary";

  try {
    const res = await fetch("https://groq.com", {
      method: "POST",
      headers: {
        Authorization: `Bearer ${apiKey}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        model: "llama-3.1-8b-instant",
        messages: [
          {
            role: "user",
            content: `Indian equity analyst: Summarize outlook for ${stock.symbol} (NSE) in 1 crisp sentence (max 15 words). Pred ${horizon} return: ${stock.pred_return_pct}%, RSI: ${stock.rsi}. News: ${headlines}`,
          },
        ],
        temperature: 0.3,
        max_tokens: 60,
      }),
    });
    const data = await res.json();
    return data.choices?.[0]?.message?.content?.trim() || "Momentum signal";
  } catch {
    return "Technical momentum signal";
  }
}

console.log(`\n=== CLOUD AI MARKET PREDICTOR [${horizon.toUpperCase()} | TOP ${topN}] ===\n`);

const py = spawn("python3", ["engine.py", horizon, topN]);
let output = "";
let err = "";

py.stdout.on("data", (d) => (output += d.toString()));
py.stderr.on("data", (d) => (err += d.toString()));

py.on("close", async (code) => {
  if (code !== 0) {
    console.error("Python Engine Error (code " + code + "):", err);
    process.exit(1);
  }

  let parsed;
  try {
    parsed = JSON.parse(output.trim());
  } catch (e) {
    console.error("Failed to parse Python output:", output, "\nStderr:", err);
    process.exit(1);
  }

  const rows = [];
  for (let i = 0; i < parsed.predictions.length; i++) {
    const s = parsed.predictions[i];
    const news = await getFreeNews(s.symbol);
    const reason = await getCloudAIReason(s, news);

    rows.push({
      Rank: i + 1,
      Symbol: s.symbol,
      "CMP (₹)": s.price,
      [`Est (${parsed.forward_days}d)`]: `${s.pred_return_pct > 0 ? "+" : ""}${s.pred_return_pct}%`,
      "Target (₹)": s.target_price,
      RSI: s.rsi,
      Conf: `${s.confidence}%`,
      "Cloud AI Catalyst": reason,
    });
  }

  console.table(rows);
});
