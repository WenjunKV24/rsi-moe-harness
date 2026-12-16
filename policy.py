"""Model-aware dispatch. predict() uses counts and a configured planner cost only."""
from collections import defaultdict

import run as base

FEATURES = ("margin", "uncertainty", "row_size", "peak_pct", "density")


def rank_bound(matrix):
    """Lower bound on barrier time for unsplit, port-disjoint matchings."""
    ports = list(matrix) + list(zip(*matrix))
    ranks = [sorted(port, reverse=True) for port in ports]
    return sum(max(column) for column in zip(*ranks))


def bounds(matrix, startup):
    """Greedy edge colouring. An edge of weight >=h uses a stage <=2*Delta(h)-1."""
    low = rank_bound(matrix)
    return low + startup, 2*low - max(map(max, matrix)) + startup


def first_stage(matrix):
    """Plan just one matching using v1 tie-breaking. Do not execute transfers."""
    remainder = [list(row) for row in matrix]
    used_i,used_j = set(),set()
    edges = [(v,i,j) for i,row in enumerate(matrix) for j,v in enumerate(row) if v]
    for _,i,j in sorted(edges,reverse=True):
        if i not in used_i and j not in used_j:
            used_i.add(i)
            used_j.add(j)
            remainder[i][j] = 0
    return remainder


def inspect(matrix, window, planner=98, probe=True):
    """Read counts and configured costs only. Prefix planning is optional."""
    n = len(matrix)
    if n != 4 or any(len(row) != n for row in matrix):
        raise ValueError("Expected a 4x4 matrix")
    if any(type(v) is not int or v < 0 for row in matrix for v in row):
        raise ValueError("Counts must be non-negative integers")
    if window < 0 or planner < 0:
        raise ValueError("Negative timing parameter")
    peak = max(max(map(sum, matrix)), max(map(sum, zip(*matrix))))
    cyclic = sum(max(matrix[i][(i+k) % n] for i in range(n)) for k in range(n))
    fluid = peak + 12 + max(0, planner-window)
    other = 0 if cyclic <= fluid else 2
    startup = max(0,24-window)
    lower,upper = bounds(matrix,startup)
    target = min(cyclic,fluid)
    if probe and lower < target < upper:
        # The first matched edge is globally largest. The rest form a new graph.
        lo,hi = bounds(first_stage(matrix),startup + max(map(max,matrix)))
        lower,upper = max(lower,lo),min(upper,hi)
    margin = target-lower
    t = max(map(sum, matrix))
    features = (margin, upper-lower, t,
                peak*100//max(1,t), sum(v > 0 for row in matrix for v in row))
    return other, features


def choose(tree, other, features):
    if features[0] <= 0:
        return other
    if features[0] >= features[1]:
        return 1
    decision = tree["actions"][base.leaf(tree, features)]
    return 1 if decision == 1 else other


def predict(tree, matrix, window, planner=98):
    """Return 0 = cyclic, 1 = greedy, 2 = fluid under the declared cost model."""
    return choose(tree, *inspect(matrix, window, planner))


def fit_rows(records):
    """The simulator supplies counterfactual costs only for fitting and validation."""
    rows = []
    for other, x, y in records:
        if 0 < x[0] < x[1]:
            rows.append((x, (y[other], y[1])))
    return rows


def patch(tree, data, feature):
    """Propose a single cost-sensitive split, using the same size limits as v1."""
    groups = defaultdict(list)
    for x, pair in data:
        groups[base.leaf(tree, x)].append((x[feature], pair))
    top = None
    for path, group in groups.items():
        if len(path) >= 5 or len(group) < 24:
            continue
        group.sort(key=lambda z:z[0])
        left = [0,0]
        right = [sum(pair[j] for _, pair in group) for j in range(2)]
        parent = right[tree["actions"][path]]
        for k, (cut, pair) in enumerate(group, 1):
            for j in (0,1):
                left[j] += pair[j]
                right[j] -= pair[j]
            if k < 12 or len(group)-k < 12 or cut == group[k][0]:
                continue
            gain = parent-min(left)-min(right)
            if top is None or gain > top[0]:
                top = (gain, path, cut, left.index(min(left)), right.index(min(right)))
    if not top or top[0] <= 0:
        return tree, None
    gain,path,cut,l,r = top
    new = {key:value.copy() for key,value in tree.items()}
    new["splits"][path] = [feature,cut]
    del new["actions"][path]
    new["actions"].update({path+"L":l, path+"R":r})
    return new, dict(path=path, threshold=cut, left=l, right=r, train_gain=gain)


def train(fit, valid, adaptive=True):
    """Remember unsuccessful features until the tree changes. Never inspect test."""
    tree = {"splits":{}, "actions":{"":1}}
    old = base.score(tree,valid)
    trace, blocked = [], set()
    credit = [0]*len(FEATURES)
    for step in range(base.ROUNDS):
        unused = [j for j in range(len(FEATURES)) if j not in blocked]
        if not unused:
            break
        f = step % len(FEATURES)
        if adaptive:
            if step >= len(FEATURES) and step%2:
                f = max(unused, key=credit.__getitem__)
            else:
                f = min(unused, key=lambda j:(j-f)%len(FEATURES))
        candidate, change = patch(tree,fit,f)
        cost = base.score(candidate,valid)
        win = old-cost
        credit = [c//2 for c in credit]
        credit[f] = max(0,win)
        if win > 0:
            tree = candidate
            blocked.clear()
        elif adaptive:
            blocked.add(f)
        trace.append(dict(round=step+1, feature=FEATURES[f], patch=change,
                          before=old, candidate=cost, accepted=win>0,
                          blocked=sorted(blocked), credit=credit[:], tree=tree))
        old = min(old,cost)
    return tree,trace
