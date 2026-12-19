"""Outer loop. Fit-only proposals, independent validation gate, frozen before test."""
import argparse
from pathlib import Path
import json

from online import Controller, plan
from stream import inputs, SCENARIOS

GAINS = (1,2,3,4)                    # gain divided by 4
HORIZONS = (0,512,256,128,64,32)      # zero disables decay


def episodes(seeds):
    # Only simulator replay owns y. All policies run in isolation on common inputs.
    return [[(plan(a,w),w,y) for a,w,_,_,y in inputs(seed,scene)]
            for seed in seeds for scene in SCENARIOS]


def objective(data,config):
    total = 0
    for episode in data:
        ctrl = Controller("tuned",**config)
        for features,w,y in episode:
            j = ctrl.decide(features,w)
            total += y[j]
            ctrl.observe(y[j])
    return total


def neighbors(config):
    for name,domain in (("gain",GAINS), ("horizon",HORIZONS)):
        k = domain.index(config[name])
        for step in (-1,1):
            if 0 <= k+step < len(domain):
                yield dict(config,**{name:domain[k+step]})


def tune(fit,valid):
    config = {"gain":1,"horizon":0}
    start = config
    current = objective(valid,config)
    tested=set()
    log=[]
    for iteration in range(1,13):
        tested.add(tuple(config.values()))
        options=[p for p in neighbors(config) if tuple(p.values()) not in tested]
        if not options:
            break
        costs = [objective(fit,p) for p in options]
        proposed = options[costs.index(min(costs))]
        tested.add(tuple(proposed.values()))
        candidate = objective(valid,proposed)
        log.append(dict(round=iteration,base=config,options=options,train_costs=costs,
                        proposal=proposed,before=current,candidate=candidate,
                        accept=candidate<current))
        if candidate < current:
            config,current=proposed,candidate
    return dict(initial=start,config=config,trace=log)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=Path("stream_run"))
    args=parser.parse_args()
    result=tune(episodes(range(20,24)),episodes(range(40,44)))
    args.out.mkdir(exist_ok=True,parents=True)
    (args.out/"search.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    for item in result["trace"]:
        print(item["round"],item["proposal"],item["before"]-item["candidate"],item["accept"])
    print(result["config"])
