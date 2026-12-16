"""Recompute paired intervals and round summaries using independent seeds."""
from pathlib import Path
from statistics import mean, stdev
import csv
import json
import sys


def summarize(folder):
    with (folder/"scores.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for domain in ("iid", "shift"):
        d = {(row["method"], int(row["seed"])): float(row["mean"])
             for row in rows if row["domain"] == domain}
        target = mean(d["adaptive", i] for i in range(10))
        for method in ("cyclic","greedy","fixed","shuffled","ungated","oracle"):
            diffs = [d[method,i]-d["adaptive",i] for i in range(10)]
            gain = mean(diffs)
            margin = 2.262*stdev(diffs)/(10**0.5)
            print(domain, method, "gap / 95% CI / percent saved / wins:",
                  *(round(x,4) for x in (gain,gain-margin,gain+margin,100*gain/(gain+target))),
                  sum(v>0 for v in diffs))
    logs = [json.loads((folder/f"trace_{i}.json").read_text(encoding="utf8"))["adaptive"]
            for i in range(10)]
    print("accepted:", [sum(x["accepted"] for x in log) for log in logs])
    print("mean validation cost by round:",
          [round(mean(min(x["candidate"],x["before"]) for x in group)/384,3)
           for group in zip(*logs)])


if __name__ == "__main__":
    summarize(Path(sys.argv[1] if len(sys.argv)>1 else "results"))
