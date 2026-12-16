"""Re-run v1 versus v2. Python 3.12, no downloads. See README for modes."""
import argparse
import csv
import json
from pathlib import Path
import random
from statistics import mean, stdev

import run
import policy

SCENES = [
    ("original",100000,False,98,False),
    ("original_shift",100000,True,196,False),
    ("fresh",900000,False,98,False),
    ("hot",900000,True,98,False),
    ("slow",900000,False,196,False),
    ("both",900000,True,196,False),
    ("aligned",900000,False,98,True),
]


def samples(seed, count, hot=False, aligned=False):
    rng = random.Random(seed)
    for _ in range(count):
        yield run.workload(rng, shift=hot, aligned=aligned)


def rows(seed, count):
    for a,w in samples(seed,count):
        yield (*policy.inspect(a,w), run.evaluate(a,w)[1])


def fit(index):
    offset = 100000 + 1000*index
    fit_data = policy.fit_rows(rows(offset+1,768))
    valid = policy.fit_rows(rows(offset+2,384))
    v1 = json.loads((Path(__file__).parent/"results"/f"trace_{index}.json").read_text())
    old = v1["adaptive"][-1]["tree"]
    tree,log = policy.train(fit_data,valid)
    fixed,_ = policy.train(fit_data,valid,adaptive=False)
    return old,tree,fixed,log


def evaluate(seed, scene, old, tree, fixed):
    name,start,hot,planner,aligned = scene
    # Common random numbers for the 2x2 study. No test observations enter fit().
    test_seed = start + seed*1000 + (4 if name=="original_shift" else 3)
    sums = {}
    certified = probes = cheap_wins = 0
    for a,w in samples(test_seed,768,hot,aligned):
        other,x0 = policy.inspect(a,w,planner,False)
        probes += int(0 < x0[0] < x0[1])
        other,x = policy.inspect(a,w,planner)
        picks = {"cheap": other if x0[0]<=0 else 1,
                 "guard": other if x[0]<=0 else 1,
                 "fixed": policy.choose(fixed,other,x),
                 "v2": policy.choose(tree,other,x),
                 "blind": policy.predict(tree,a,w,98)}
        # Only the simulator uses the actual deployment costs.
        old_x,y = run.evaluate(a,w,shift=(planner==196))
        picks["v1"] = old["actions"][run.leaf(old,old_x)]
        if not 0 < x[0] < x[1]:
            certified += 1
            cheap_wins += int(x[0]<=0)
            assert y[picks["v2"]] == min(y)
        for label,action in picks.items():
            sums.setdefault(label,[]).append(y[action])
        sums.setdefault("oracle",[]).append(min(y))
    record = dict(scene=name, seed=seed, certified=certified, probes=probes, cheap_wins=cheap_wins)
    for label,costs in sums.items():
        record[label] = sum(costs)
        record[label+"_p95"] = run.metrics(costs)[1]
        record[label+"_errors"] = sum(x>y for x,y in zip(costs,sums["oracle"]))
    return record


def summarize(results):
    for name,*_ in SCENES:
        part = [r for r in results if r["scene"]==name]
        def avg(key):
            return mean(r[key] for r in part)
        print(name,"means", {k:round(avg(k)/768,5) for k in
                            ("v1","cheap","guard","fixed","v2","blind","oracle")})
        print("P95, errors, certified %", avg("v1_p95"),avg("v2_p95"),
              sum(r["v1_errors"] for r in part),sum(r["v2_errors"] for r in part),
              round(100*avg("certified")/768,2))
        for ref in ("v1","guard","fixed"):
            diffs = [(row[ref]-row["v2"])/768 for row in part]
            delta = mean(diffs)
            half = 2.262*stdev(diffs)/len(diffs)**0.5
            print(ref, "minus v2 (95% t interval), wins, saving %:",
                  *(round(v,5) for v in (delta,delta-half,delta+half)),
                  sum(d>0 for d in diffs), round(100*delta*768/avg(ref),4))


def main(folder):
    folder.mkdir(parents=True,exist_ok=True)
    results, traces = [], []
    for i in range(10):
        old,new,fixed,trace = fit(i)
        traces.append(trace)
        for scene in SCENES:
            results.append(evaluate(i,scene,old,new,fixed))
    with (folder/"comparison.csv").open("w",encoding="utf8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(results[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    (folder/"policies.json").write_text(json.dumps(traces,separators=(",",":"))+"\n",encoding="utf8")
    summarize(results)
    print("rounds and accepts:", [(len(t),sum(x["accepted"] for x in t)) for t in traces])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=Path("v2_run"))
    main(parser.parse_args().out)
