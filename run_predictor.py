import os
import sys
from main_runner import run

if __name__ == "__main__":
    arg = sys.argv[1].lower() if len(sys.argv) > 1 else "both"
    if arg == "grade":
        os.environ["RUN_MODE"] = "grade"
    else:
        os.environ["RUN_MODE"] = "scan"
        os.environ["HORIZON"] = arg

    if len(sys.argv) > 2 and sys.argv[2].isdigit():
        os.environ["TOP_N"] = sys.argv[2]

    run()
