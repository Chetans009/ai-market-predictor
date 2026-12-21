def run_horizons(mode_flag, horizon_flag):
    if mode_flag != "grade":
        for h in (["day", "month"] if horizon_flag == "both" else [horizon_flag]):
            print(f"Scanning {h}...", flush=True)
if __name__ == "__main__":
    run()
