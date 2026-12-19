"""Finite horizon dispatch policy. No access to future events or true planner costs."""
from itertools import permutations


def catalogue():
    # Canonicalize stage order by row zero. Each stage is a permutation.
    p = list(permutations(range(4)))
    def extend(rows):
        if len(rows)==4:
            yield tuple(tuple(row[k] for row in rows) for k in range(4))
            return
        for row in p:
            if all(all(row[k]!=seen[k] for k in range(4)) for seen in rows):
                yield from extend(rows+[row])
    cyclic = tuple(tuple((k+i)%4 for i in range(4)) for k in range(4))
    yield cyclic
    yield from (t for t in extend([p[0]]) if t!=cyclic)


TABLES = tuple(catalogue())
DEFAULT = {"cut":0, "tables":[], "budget":0, "smooth":False}


def duration(matrix,table):
    a,b,c,d = matrix
    return sum(max(a[i],b[j],c[k],d[l]) for i,j,k,l in table)


def plan(matrix,window):
    """Same observable result as online.plan; specialize the four-port path."""
    if len(matrix)!=4 or window<0:
        raise ValueError("invalid shape or window")
    for row in matrix:
        if len(row)!=4:
            raise ValueError("expected 4x4 counts")
        for v in row:
            if type(v) is not int or v<0:
                raise ValueError("invalid count")
    a,b,c,d=matrix
    peak=max(sum(a),sum(b),sum(c),sum(d),
             a[0]+b[0]+c[0]+d[0],a[1]+b[1]+c[1]+d[1],
             a[2]+b[2]+c[2]+d[2],a[3]+b[3]+c[3]+d[3])
    cyclic=(max(a[0],b[1],c[2],d[3])+max(a[1],b[2],c[3],d[0])
            +max(a[2],b[3],c[0],d[1])+max(a[3],b[0],c[1],d[2]))
    g=max(0,24-window)
    if cyclic<=peak+g:
        return 0,cyclic,peak+12
    edges=[(v,i,j) for i,row in enumerate(matrix) for j,v in enumerate(row) if v]
    edges.sort(reverse=True)
    rows,cols,opened=[0]*4,[0]*4,0
    for v,i,j in edges:
        busy=rows[i]|cols[j]
        bit=(busy+1)&~busy
        if not opened&bit:
            g+=v
            if g>=cyclic:
                return 0,cyclic,peak+12
            opened|=bit
        rows[i]|=bit
        cols[j]|=bit
    return 1,g,peak+12


def features(matrix,window,ids,cut=0):
    """Return deterministic action plans, never the realized time of fluid."""
    action,cost,base=plan(matrix,window)
    overhead=max(0,24-window)
    lower=base-12+overhead
    times={}
    if cost>lower+cut:
        for k in ids:
            times[k]=duration(matrix,TABLES[k])+overhead
    return action,cost,base,lower,times


class Dispatch:
    def __init__(self,config,freeze=False):
        self.tables=tuple(config["tables"])
        if (len(set(self.tables))!=len(self.tables) or
                any(type(k) is not int or not 1<=k<len(TABLES) for k in self.tables)):
            raise ValueError("table indices must be distinct integers in 1..23")
        self.cut=config["cut"]
        if self.cut<0 or config["budget"]<0:
            raise ValueError("negative threshold or budget")
        self.budget=config["budget"]
        self.smooth=config["smooth"]
        self.freeze=freeze
        self.price=98.0
        self.debt=0
        self.pending=None

    def choose(self,matrix,window):
        return self.decide(features(matrix,window,self.tables,self.cut),window)

    def decide(self,model,window):
        if self.pending is not None:
            raise RuntimeError("observe first")
        other,cost,base,lower,times=model
        self.price += (98-self.price)/256
        scan=0
        if cost>lower+self.cut:
            for k in self.tables:
                scan+=1
                if times[k]<cost:
                    cost,other=times[k],2+k
        expected=base+max(0,self.price-window)
        use = expected<cost
        probe=False
        # Debt is potential missed value under the nominal prior, not a label.
        if not use and self.budget and cost>base:
            potential=max(0,cost-base-max(0,98-window))
            if potential:
                self.debt+=potential
                if self.debt >= self.budget*(expected-cost+12):
                    use=probe=True
        action=2 if use else other
        self.pending=(action,base,window)
        return action,scan,probe

    def observe(self,elapsed):
        if self.pending is None:
            raise RuntimeError("no pending decision")
        action,base,window=self.pending
        self.pending=None
        if action!=2 or self.freeze:
            return
        self.debt=0
        observation=window+elapsed-base if elapsed>base else min(self.price,window)
        error=observation-self.price
        # Smooth only small innovations. Censored data never push the estimate up.
        self.price+=0.25*error if self.smooth and abs(error)<=32 else error

