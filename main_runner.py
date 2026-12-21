import os
from engine import get_ai_reason, get_nifty500, get_nifty_context, score_df

def scan_horizons(horizon_setting):
    for h in (["day", "month"] if horizon_setting == "both" else [horizon_setting]):
        print(f"Scanning {h}...", flush=True)


if __name__ == "__main__":
    run()
