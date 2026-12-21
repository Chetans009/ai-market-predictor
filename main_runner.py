import os
from engine import get_nifty500, get_nifty_context, score_df, get_ai_reason

def execute_scan(horizon_arg):
    for h in (["day", "month"] if horizon_arg == "both" else [horizon_arg]):
        print(f"Scanning {h} horizon...", flush=True)
        # score stocks and write latest_{h}.json

if __name__ == "__main__":
    run()
