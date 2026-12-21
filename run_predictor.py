import os
import sys
from main_runner import run


def main():
    args = sys.argv[1:]

    if "--mode" in args:
        idx = args.index("--mode")
        if idx + 1 < len(args):
            os.environ["RUN_MODE"] = args[idx + 1]
    elif "grade" in args:
        os.environ["RUN_MODE"] = "grade"

    if "--horizon" in args:
        idx = args.index("--horizon")
        if idx + 1 < len(args):
            os.environ["HORIZON"] = args[idx + 1]
    elif "month" in args:
        os.environ["HORIZON"] = "month"

    run()


if __name__ == "__main__":
    main()
