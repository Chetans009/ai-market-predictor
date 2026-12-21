targets = ["day", "month"] if os.getenv("HORIZON") == "both" else ["day"]
for h in targets:
    print(f"Running scan for {h}", flush=True)
    # run threadpool scan, write latest_{h}.json, and append pending rows
if __name__ == "__main__":
    run()
