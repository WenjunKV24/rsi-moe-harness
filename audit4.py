"""Reproduce paired averages, sensitivity and recovery statistics from the release."""
from trial import ROOT, N, SCENARIOS, TEST, new_inputs
from bank import Dispatch, DEFAULT
from statistics import mean, median, stdev
import csv
import json
import sys


def read(name):
    return list(csv.DictReader((ROOT/name).open(encoding="utf8")))


def summarize():
    scores=read("v4_scores.csv")
    active=[r for r in scores if r["scene"] in SCENARIOS]
    def col(method,key="total"):
        selected=[r for r in active if r["method"]==method or
                  (method=="random" and r["method"].startswith("random"))]
        return [mean(float(r[key]) for r in selected if int(r["seed"])==i)
                / (1 if key=="p95" else N) for i in TEST]
    for m in ("v3","random","fixed_order","full","frozen","no_cut","forced_probe","v4"):
        gaps=[u-v for u,v in zip(col(m),col("v4"))]
        ci=2.262*stdev(gaps)/(len(gaps)**.5)
        print(m,"mean, P95, savings, CI, wins",*(round(v,5) for v in
            (mean(col(m)),mean(col(m,"p95")),mean(gaps),mean(gaps)-ci,
             mean(gaps)+ci,sum(d>0 for d in gaps))))
    for fee in (0,.125,.25,.5,1,2,3):
        print("fee",fee,{m:round(mean(col(m,"raw"))+fee*mean(col(m,"checks")),4)
                         for m in ("v3","v4","full","no_cut")})
    savings=mean(col("v3","raw"))-mean(col("v4","raw"))
    print("break-even fee",savings/mean(col("v4","checks")))
    cfg=json.loads((ROOT/"v4_search.json").read_text())["config"]
    for mode,config in (("v3",DEFAULT),("v4",cfg)):
        counts=[]
        for seed in TEST:
            c=Dispatch(config)
            recovered=None
            for i,(a,w,level,_,y) in enumerate(new_inputs(seed,"drift"),1):
                j,_,_=c.choose(a,w)
                if j<3:
                    value=y[j]
                else:
                    from bank import duration,TABLES
                    value=duration(a,TABLES[j-2])+max(0,24-w)
                c.observe(value)
                if i>640 and abs(c.price-level)<=20 and recovered is None:
                    recovered=i-640
            counts.append(recovered)
        print(mode,"return delay (None means censored)",counts,
              "median capped at 320",median(x if x is not None else 320 for x in counts))


if __name__=="__main__":
    if "--verify" in sys.argv:
        for n in ("v4_search.json","v4_scores.csv","v4_steps.csv"):
            if (ROOT/n).read_text(encoding="utf8")!=(ROOT/"v4_run"/n).read_text(encoding="utf8"):
                raise SystemExit("output differs: "+n)
            print("OK",n)
    summarize()
