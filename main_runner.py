def execute_pipeline():
    horizons = ["day", "month"] if os.getenv("HORIZON") == "both" else ["day"]
    for h in horizons:
        print(f"Running {h} scan...", flush=True)
if __name__ == "__main__":
    run()
