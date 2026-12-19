"""Replay hidden startup drift. Only the experiment driver sees true costs."""
import argparse
import csv
import json
from pathlib import Path
import random
from statistics import mean, median, stdev
from time import perf_counter_ns

import run
import policy
from online import Controller, plan

ROOT = Path(__file__).resolve().parent
SEEDS = range(10)
# Each episode has 960 rounds. The phase, its length and its noise are hidden.
SCENARIOS = {
    "stable": ((98,),0,False),
    "drift": ((98,196,98),16,False),
    "rapid": ((98,196)*6,16,False),
    "hot": ((98,196,98),16,True),
}
MODES = ("tuned","frozen","slow","passive","periodic","adaptive")
METHODS = ("v2",)+MODES+("known","oracle")


def inputs(seed, scenario):
    levels,noise,hot = SCENARIOS[scenario]
    rng = random.Random(3100000+1000*seed)
    jitter = random.Random(4100000+1000*seed)
    for t in range(960):
        a,w = run.workload(rng,shift=hot)
        level = levels[t*len(levels)//960]
        actual = level+jitter.randint(-noise,noise)
        x,y = run.evaluate(a,w)
        peak = max(max(map(sum,a)),max(map(sum,zip(*a))))
        costs = (y[0],y[1],peak+12+max(0,actual-w))
        yield a,w,level,actual,costs


def play(seed,scenario,v2,events,config):
    controllers = {k:Controller(k) for k in MODES}
    controllers["tuned"] = Controller("tuned",**config)
    values = {m:[] for m in METHODS}
    probes = {m:0 for m in METHODS}
    delays = {m:[] for m in MODES}
    last_level = None
    transition = None
    waiting = set()
    for t,(a,w,level,actual,y) in enumerate(inputs(seed,scenario)):
        if last_level is not None and level != last_level:
            for name in waiting:
                delays[name].append(t-transition)
            transition,waiting = t,set(MODES)
        last_level = level
        actions = {"v2":policy.predict(v2,a,w,98)}
        for name,ctrl in controllers.items():
            before = ctrl.estimate
            gap = ctrl.gap
            j = ctrl.choose(a,w)
            actions[name] = j
            is_probe = ctrl.pending[3]
            ctrl.observe(y[j])  # feedback API sees one number only
            if name in waiting and abs(ctrl.estimate-level) <= 20:
                delays[name].append(t-transition+1)
                waiting.remove(name)
            if name=="tuned" and seed==100 and scenario=="drift":
                events.append(dict(round=t+1,level=level,realized=actual,
                    action=run.ACTIONS[j],window=w,probe=int(is_probe),gap=gap,
                    before=round(before,3),after=round(ctrl.estimate,3),
                    next_gap=ctrl.gap,elapsed=y[j],regret=y[j]-min(y),
                    frozen=0))
        if seed==100 and scenario=="drift":
            events[-1]["frozen"]=y[actions["frozen"]]-min(y)
        # Privileged references are computed separately, after every decision.
        other,cost,base = plan(a,w)
        actions["known"] = 2 if base+max(0,level-w)<cost else other
        actions["oracle"] = y.index(min(y))
        for name,j in actions.items():
            values[name].append(y[j])
    for name in waiting:
        delays[name].append(960-transition)
    for name,c in controllers.items():
        probes[name] = c.probes
    oracle = values["oracle"]
    for name,vals in values.items():
        yield dict(scene=scenario,seed=seed,method=name,total=sum(vals),
                   regret=sum(vals)-sum(oracle),p95=run.metrics(vals)[1],
                   errors=sum(x>y for x,y in zip(vals,oracle)),probes=probes[name],
                   delays=" ".join(map(str,delays.get(name,[]))))


def write_csv(path,rows):
    with path.open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def summarize(rows):
    for scene in SCENARIOS:
        part = [r for r in rows if r["scene"]==scene]
        print(scene, "mean, excess, avg P95, errors, probes, gap vs tuned [95% CI], wins")
        v = [r["total"] for r in part if r["method"]=="tuned"]
        for method in METHODS:
            g = [r for r in part if r["method"]==method]
            gaps = [(r["total"]-a)/960 for r,a in zip(g,v)]
            d = mean(gaps)
            margin = 2.262*stdev(gaps)/(len(gaps)**0.5)
            print(method,round(mean(r["total"] for r in g)/960,4),
                  round(mean(r["regret"] for r in g)/960,4),
                  mean(r["p95"] for r in g),sum(r["errors"] for r in g),
                  sum(r["probes"] for r in g),round(d,4),
                  (round(d-margin,4),round(d+margin,4)),sum(x>0 for x in gaps))


def benchmark(tree,config):
    # Sampling and simulation are outside the timed loop. Alternate order after warmup.
    data = list(inputs(100,"drift"))
    times = {"v2":[],"tuned":[],"frozen":[]}
    for i in range(10):
        order=list(times)
        for name in order[i%3:]+order[:i%3]:
            c = Controller(name,**config) if name!="v2" else None
            total = 0
            start = perf_counter_ns()
            if c is None:
                for a,w,_,_,y in data:
                    total += y[policy.predict(tree,a,w,98)]
            else:
                for a,w,_,_,y in data:
                    j = c.choose(a,w)
                    c.observe(y[j])
                    total += y[j]
            ns = perf_counter_ns()-start
            if i:
                times[name].append(ns/len(data)/1000)
    for name,values in times.items():
        print(name,"microseconds per call, median",round(median(values),3),
              "9 rounds:",[round(v,3) for v in values])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=Path("stream_run"))
    parser.add_argument("--timing",action="store_true")
    args=parser.parse_args()
    trees=[log[-1]["tree"] for log in json.loads((ROOT/"policies.json").read_text())]
    config_file = args.out/"search.json"
    if not config_file.exists():
        config_file = ROOT/"search.json"
    config=json.loads(config_file.read_text())["config"]
    if args.timing:
        benchmark(trees[0],config)
    else:
        args.out.mkdir(exist_ok=True,parents=True)
        events=[]
        results=[r for i in SEEDS for name in SCENARIOS for r in play(i+100,name,trees[i],events,config)]
        write_csv(args.out/"stream_scores.csv",results)
        write_csv(args.out/"feedback.csv",events)
        summarize(results)

