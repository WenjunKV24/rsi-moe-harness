"""Offline policy edits and isolated online tests. CPython 3.12 standard library."""
from pathlib import Path
from statistics import mean, median, stdev
from time import perf_counter_ns
import argparse
import random
import csv
import json

from bank import duration, TABLES, Dispatch, DEFAULT, features
from stream import inputs, SCENARIOS, write_csv
import run
import online

ROOT=Path(__file__).resolve().parent
LIB=tuple(range(1,len(TABLES)))
FEE=.25
N=960
TRAIN=range(200,203)
VALID=range(300,303)
TEST=range(500,510)
EXTRA=("irregular","persistent")


def new_inputs(seed,scene):
    if scene in SCENARIOS:
        yield from inputs(seed,scene)
        return
    traffic=random.Random(8100000+seed)
    shocks=random.Random(8200000+seed)
    left=0
    for t in range(N):
        if left==0:
            left=shocks.randint(55,230)
            level=shocks.choice((74,125,159,224))
        left-=1
        if scene=="persistent":
            level=180
        a,w=run.workload(traffic)
        actual=level+shocks.randint(-22,22)
        _,y=run.evaluate(a,w)
        base=max(map(sum,zip(*a)))+12
        yield a,w,level,actual,(y[0],y[1],base+max(0,actual-w))


def episode(seed,scene):
    # All table costs are cached only by the experiment driver for repeated replays.
    data=[]
    for a,w,level,actual,y in new_inputs(seed,scene):
        f=features(a,w,LIB)
        assert f[1]==min(y[0],y[1])
        data.append((f,w,y))
    return data


def cost_of(action,features_,observations):
    if action<3:
        return observations[action]
    return features_[4][action-2]


def assess(data,config,freeze=False,trace=None):
    ctrl=Dispatch(config,freeze)
    total=checks=probes=errors=updates=missed=0
    costs=[]
    for step,(f,w,y) in enumerate(data,1):
        before=ctrl.price
        action,scans,probe=ctrl.decide(f,w)
        value=cost_of(action,f,y)
        ctrl.observe(value)
        total+=value
        checks+=scans
        probes+=int(probe)
        updates+=int(action==2)
        errors+=int(value>min(y))
        missed+=int(action!=2 and y[2]<min(y[:2]) and y[2]<value)
        costs.append(value+FEE*scans)
        if trace is not None:
            trace.append(dict(step=step,action=action,checks=scans,probe=int(probe),
                before=round(before,3),after=round(ctrl.price,3),debt=ctrl.debt,
                elapsed=value,charge=FEE*scans))
    return dict(raw=total,checks=checks,total=total+FEE*checks,
                p95=sorted(costs)[(95*len(costs)-1)//100],probes=probes,fluid=updates,
                worse_than_old_oracle=errors,missed=missed)


def objective(data,cfg):
    val=0
    for fragment in data:
        c=Dispatch(cfg)
        for f,w,y in fragment:
            a,k,_=c.decide(f,w)
            cost=cost_of(a,f,y)
            c.observe(cost)
            val+=cost+FEE*k
    return val


def records(ids):
    return [episode(i,scene) for i in ids for scene in SCENARIOS]


def edits(current,axis):
    if axis=="table":
        for k in LIB:
            if k not in current["tables"]:
                yield dict(current,tables=current["tables"]+[k])
    elif axis=="cut":
        for cut in (2,4,8,12,16,24,32,48,64,96):
            yield dict(current,cut=cut)
    elif axis=="smooth":
        yield dict(current,smooth=not current["smooth"])
    else:
        for k in (0,1,2,4,8):
            if k!=current["budget"]:
                yield dict(current,budget=k)


def search():
    train,valid=records(TRAIN),records(VALID)
    cfg=DEFAULT.copy()
    old=objective(valid,cfg)
    log=[]
    def attempt(axis):
        nonlocal cfg,old
        pool=list(edits(cfg,axis))
        costs=[objective(train,p) for p in pool]
        index=costs.index(min(costs))
        proposed=pool[index]
        new=objective(valid,proposed)
        log.append(dict(step=len(log)+1,axis=axis,before=cfg,proposal=proposed,
            n=len(pool),fit_costs=costs,previous=old,candidate=new,accepted=new<old))
        print(axis,proposed,old-new,flush=True)
        if new<old:
            cfg,old=proposed,new
            return True
        return False
    for _ in range(8):
        if not attempt("table"):
            break
    attempt("cut")
    attempt("smooth")
    attempt("budget")
    return dict(config=cfg,trace=log)


def variants(cfg):
    # Every ablation changes one factor at a time relative to V4.
    yield "v3",DEFAULT
    yield "v4",cfg
    yield "no_cut",dict(cfg,cut=0)
    yield "no_tables",dict(cfg,tables=[])
    yield "only_tables",dict(DEFAULT,tables=cfg["tables"])
    yield "no_probe",dict(cfg,budget=0)
    yield "no_smooth",dict(cfg,smooth=False)
    yield "forced_probe",dict(cfg,budget=2)
    for i in range(5):
        ids=random.Random(716+i).sample(LIB,len(cfg["tables"]))
        yield "random"+str(i),dict(cfg,tables=ids)
    yield "fixed_order",dict(cfg,tables=list(LIB[:len(cfg["tables"])]))
    yield "full",dict(cfg,tables=list(LIB))
    yield "frozen",cfg


def evaluation(cfg,out):
    rows=[]
    example=[]
    for i in TEST:
        for scene in (*SCENARIOS,*EXTRA):
            data=episode(i,scene)
            for name,g in variants(cfg):
                trace=example if name=="v4" and scene=="drift" and i==500 else None
                stats=assess(data,g,name=="frozen",trace)
                rows.append(dict(scene=scene,seed=i,method=name,**stats))
    write_csv(out/"v4_scores.csv",rows)
    write_csv(out/"v4_steps.csv",example)
    return rows


def report(rows):
    for scene in ("primary",*SCENARIOS,*EXTRA):
        subset=[r for r in rows if (r["scene"] in SCENARIOS if scene=="primary" else r["scene"]==scene)]
        def column(name,k="total"):
            return [mean(float(r[k])/N for r in subset if r["method"]==name and int(r["seed"])==i) for i in TEST]
        print(scene,"cost, paired saving, 95% CI, wins, mean scans")
        base=column("v4")
        for name in dict.fromkeys(r["method"] for r in rows):
            v=column(name)
            diffs=[x-y for x,y in zip(v,base)]
            err=2.262*stdev(diffs)/len(diffs)**.5
            print(name,*(round(a,5) for a in (mean(v),mean(diffs),mean(diffs)-err,
                        mean(diffs)+err,sum(x>0 for x in diffs),mean(column(name,"checks")))))


def timing(cfg):
    raw=list(new_inputs(500,"drift"))
    # Prepare actual observations outside the timed loop for all legal actions.
    raw=[(a,w,l,t,ob+tuple(duration(a,TABLES[i])+max(0,24-w) for i in LIB)) for a,w,l,t,ob in raw]
    names=["V3","V4","no_tables"]
    times={k:[] for k in names}
    for i in range(10):
        for name in names[i%3:]+names[:i%3]:
            c=online.Controller("tuned",gain=4,horizon=256) if name=="V3" else Dispatch(
                cfg if name=="V4" else dict(cfg,tables=[]))
            start=perf_counter_ns()
            if name=="V3":
                for a,w,_,_,y in raw:
                    j=c.choose(a,w)
                    c.observe(y[j])
            else:
                for a,w,_,_,y in raw:
                    j,_,_=c.choose(a,w)
                    c.observe(y[j])
            dt=(perf_counter_ns()-start)/1000/N
            if i:times[name].append(round(dt,3))
    for name,vals in times.items():
        print(name,median(vals),vals)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("task",choices=("search","test","report","time"))
    parser.add_argument("--out",type=Path,default=Path("v4_run"))
    args=parser.parse_args()
    out=args.out
    out.mkdir(exist_ok=True,parents=True)
    source=out/"v4_search.json"
    if args.task=="search":
        source.write_text(json.dumps(search(),indent=2)+"\n",encoding="utf8")
    else:
        cfg=json.loads((source if source.exists() else ROOT/"v4_search.json").read_text())["config"]
        if args.task=="time":
            timing(cfg)
        elif args.task=="test":
            report(evaluation(cfg,out))
        else:
            with (out/"v4_scores.csv" if (out/"v4_scores.csv").exists() else ROOT/"v4_scores.csv").open() as f:
                report(list(csv.DictReader(f)))
