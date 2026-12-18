"""Summary of a v2 results file: the worst row of each stage per profile and split, and every non-PASS row.

    python code/scripts/profile_summary.py packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/results.json
"""

import json
import sys


def main(path: str) -> None:
    r = json.load(open(path))
    print("port verdict", r["port_verdict"], r["profile_verdicts"], "default", r["default_profile"])
    for row in r["rows"]:
        margin = None if row["bound"] is None or row["d_device"] is None else row["bound"] - row["d_device"]
        if row["verdict"] != "PASS" or "--all" in sys.argv:
            print(f"{row['verdict']:12s} {row['key']:45s} device {row['device']} bound {row['bound']} margin {margin}")
    print("controls", json.dumps(r["controls"]))


if __name__ == "__main__":
    main(sys.argv[1])
