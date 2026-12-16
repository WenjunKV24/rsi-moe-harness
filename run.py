"""Bounded harness self-improvement for synthetic MoE dispatch. Python 3.10+."""
import argparse
import csv
import json
import random
from itertools import permutations
from pathlib import Path
from statistics import mean, stdev

FEATURES = ("tokens", "peak_pct", "density", "window", "pair_pct")
ACTIONS = ("cyclic", "greedy", "fluid")
MODES = ("adaptive", "fixed", "shuffled", "ungated")
ROUNDS = 16
SEEDS = tuple(range(10))
N = 4


def workload(rng, shift=False, aligned=False):
    """Four senders, four receivers. Each row contains exactly t tokens."""
    t = rng.choice((16, 32, 64, 128, 256, 512))
    window = rng.choice((0, 16, 48, 96))
    skew = rng.choice((0, 10, 30, 50, 75, 95))
    hot = rng.randrange(N)
    shared = rng.random() < (0.85 if shift else 0.35)
    order = [(hot+i) % N for i in range(N)]
    if not aligned:
        rng.shuffle(order)
    matrix = []
    for i in range(N):
        dest = hot if shared else order[i]
        row = [0] * N
        for _ in range(t):
            row[dest if rng.randrange(100) < skew else rng.randrange(N)] += 1
        matrix.append(row)
    return matrix, window


def decompose(a):
    """Pad to equal margins and construct a feasible sequence of timed matchings."""
    b = [row[:] for row in a]
    peak = max(max(map(sum, a)), max(map(sum, zip(*a))))
    slack = [peak-sum(c) for c in zip(*a)]
    for row in b:
        deficit = peak - sum(row)
        for j in range(N):
            amount = min(slack[j], deficit)
            row[j] += amount
            slack[j] -= amount
            deficit -= amount
    stages = []
    while sum(b[0]):
        perm = next(p for p in permutations(range(N)) if all(b[i][p[i]] for i in range(N)))
        duration = min(b[i][p] for i,p in enumerate(perm))
        stages.append((perm, duration))
        for i, j in enumerate(perm):
            b[i][j] -= duration
    return stages


def evaluate(a, w, shift=False):
    # Full bipartite fabric, one token per port per tick.
    t = sum(a[0])
    cols = list(map(sum, zip(*a)))
    cells = [(a[i][j], i, j) for i in range(N) for j in range(N) if a[i][j]]
    x = (t, max(cols)*100//t, len(cells), w, max(cells)[0]*100//t)
    cyclic = sum(max(a[i][(i+k) % N] for i in range(N)) for k in range(N))
    # Greedy edge coloring: one nonconflicting matching per barrier.
    todo = sorted(cells, reverse=True)
    greedy = 0
    while todo:
        used_i, used_j, rest = set(), set(), []
        greedy += todo[0][0]
        for edge in todo:
            _, i, j = edge
            if i in used_i or j in used_j:
                rest.append(edge)
            else:
                used_i.add(i)
                used_j.add(j)
        todo = rest
    # Fluid is an idealized preemptible service, NOT a real collective.
    planner = 196 if shift else 98
    y = (cyclic, greedy + max(0, 24-w), sum(dt for _, dt in decompose(a)) + 12 + max(0, planner-w))
    return x, y


def dataset(seed, count, shift=False, aligned=False):
    rng = random.Random(seed)
    return [evaluate(*workload(rng, shift, aligned), shift) for _ in range(count)]


def leaf(tree, x):
    path = ""
    while path not in tree["actions"]:
        f, cut = tree["splits"][path]
        path += "L" if x[f] <= cut else "R"
    return path


def score(tree, data):
    return sum(y[tree["actions"][leaf(tree, x)]] for x, y in data)


def best(rows):
    costs = list(map(sum, zip(*(y for x, y in rows))))
    return min(range(3), key=costs.__getitem__), min(costs)


def propose(tree, train, f):
    """Fit one best two-child patch on the chosen feature across all leaves."""
    groups = {}
    for x, y in train:
        groups.setdefault(leaf(tree, x), []).append((x, y))
    top = None
    for path, rows in groups.items():
        if len(path) >= 5:
            continue
        parent_cost = sum(y[tree["actions"][path]] for x, y in rows)
        ordered = sorted(rows, key=lambda r: r[0][f])
        left, right = [0]*3, list(map(sum, zip(*(y for x, y in rows))))
        for k, (x, y) in enumerate(ordered, 1):
            for j in range(3):
                left[j] += y[j]
                right[j] -= y[j]
            if min(k, len(rows)-k) < 12 or x[f] == ordered[k][0][f]:
                continue
            gain = parent_cost - min(left) - min(right)
            if top is None or gain > top[0]:
                top = (gain, path, x[f], left.index(min(left)), right.index(min(right)))
    if top is None:
        return tree, None
    gain, path, cut, l, r = top
    candidate = {k: v.copy() for k, v in tree.items()}
    candidate["splits"][path] = [f, cut]
    del candidate["actions"][path]
    candidate["actions"].update({path+"L": l, path+"R": r})
    return candidate, dict(path=path, cut=cut, left=ACTIONS[l], right=ACTIONS[r], train_gain=gain)


def improve(train, valid, mode, seed):
    # Never expose test cases to either proposer or gate.
    if mode == "shuffled":
        targets = [y for x, y in train]
        random.Random(seed+80000).shuffle(targets)
        train = [(row[0], y) for row, y in zip(train, targets)]
    tree = {"splits": {}, "actions": {"": 0}}
    current = score(tree, valid)
    credit = [0]*len(FEATURES)
    trace = []
    for i in range(ROUNDS):
        # The proposer itself changes feature priority using previous gate outcomes.
        f = i % len(FEATURES)
        if mode != "fixed" and i >= len(FEATURES) and i % 2:
            f = max(range(len(credit)), key=credit.__getitem__)
        proposal, patch = propose(tree, train, f)
        cost = score(proposal, valid)
        gain = current - cost
        accepted = (bool(patch and patch["train_gain"] > 0) if mode == "ungated" else gain > 0)
        before = credit.copy()
        if mode != "fixed":
            credit = [v//2 for v in credit]
            credit[f] = max(0, gain)
        trace.append(dict(round=i+1, feature=FEATURES[f], patch=patch,
                          before=current, candidate=cost, accepted=accepted,
                          credit_before=before, credit_after=credit,
                          tree=proposal if accepted else tree))
        if accepted:
            tree, current = proposal, cost
    return tree, trace


def metrics(y):
    ordered = sorted(y)
    return round(mean(y), 6), ordered[(95*len(y)-1)//100]


def experiment(seed, aligned=False):
    base = 1000*seed + (0 if aligned else 100000)
    train, valid = dataset(base+1, 768, aligned=aligned), dataset(base+2, 384, aligned=aligned)
    trees, logs = {}, {}
    for mode in MODES:
        trees[mode], logs[mode] = improve(train, valid, mode, seed)
    rows = []
    for shift in (False, True):
        test = dataset(base+3+int(shift), 768, shift, aligned)
        methods = {name: [y[j] for x,y in test] for j,name in enumerate(ACTIONS)}
        methods["oracle"] = [min(y) for x,y in test]
        for name, tree in trees.items():
            methods[name] = [y[tree["actions"][leaf(tree,x)]] for x,y in test]
        for name, times in methods.items():
            avg, p95 = metrics(times)
            rows.append(dict(seed=seed, domain="shift" if shift else "iid",
                             method=name, mean=avg, p95=p95))
    return rows, logs


def run(out, aligned=False):
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in SEEDS:
        scores, logs = experiment(seed, aligned)
        rows.extend(scores)
        (out/f"trace_{seed}.json").write_text(json.dumps(logs, separators=(",", ":"))+"\n", encoding="utf-8")
    with (out/"scores.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for domain in ("iid", "shift"):
        for method in ACTIONS + MODES + ("oracle",):
            part = [r for r in rows if r["method"] == method and r["domain"] == domain]
            avgs = [r["mean"] for r in part]
            print(domain, method, round(mean(avgs),3), round(stdev(avgs),3),
                  round(mean(r["p95"] for r in part),3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--aligned", action="store_true")
    args = parser.parse_args()
    run(args.out, args.aligned)

