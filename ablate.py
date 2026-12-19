"""Separate failure memory and early stopping from credit-based prioritization.

Run python ablate.py to reproduce ablation.csv beside this script.  The three
methods fit on the same examples and share the same 16-proposal budget cap.
The fresh test set is used only after the three policies have been frozen.
"""
import csv
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import compare
import policy
import run

ROOT = Path(__file__).resolve().parent
MODES = ("fixed", "memory", "adaptive")


def memory_rotation(fit, valid):
    """Use V2's failure mask and stopping rule, with cyclic feature priority."""
    tree = {"splits": {}, "actions": {"": 1}}
    cost = run.score(tree, valid)
    blocked = set()
    trace = []
    n = len(policy.FEATURES)
    for step in range(run.ROUNDS):
        available = [j for j in range(n) if j not in blocked]
        if not available:
            break
        # Use the round number, just as policy.train does on exploration rounds.
        feature = min(available, key=lambda j: (j - step) % n)
        candidate, _ = policy.patch(tree, fit, feature)
        proposed = run.score(candidate, valid)
        accepted = proposed < cost
        if accepted:
            tree, cost = candidate, proposed
            blocked.clear()
        else:
            blocked.add(feature)
        trace.append(dict(round=step + 1, feature=policy.FEATURES[feature],
                          accepted=accepted))
    return tree, trace


def evaluate_seed(seed, archived, reference):
    offset = 100000 + 1000 * seed
    fit = policy.fit_rows(compare.rows(offset + 1, 768))
    valid = policy.fit_rows(compare.rows(offset + 2, 384))
    runs = {
        "fixed": policy.train(fit, valid, adaptive=False),
        "memory": memory_rotation(fit, valid),
        "adaptive": policy.train(fit, valid, adaptive=True),
    }
    adaptive_tree, adaptive_trace = runs["adaptive"]
    if adaptive_trace != archived:
        raise ValueError(f"Seed {seed}: adaptive trajectory differs from policies.json")

    # Compute all three costs on each identical matrix and overlap window.
    totals = dict.fromkeys(MODES, 0)
    for other, features, costs in compare.rows(900003 + 1000 * seed, 768):
        for mode, (tree, _) in runs.items():
            totals[mode] += costs[policy.choose(tree, other, features)]
    for mode, column in (("fixed", "fixed"), ("adaptive", "v2")):
        if totals[mode] != int(reference[column]):
            raise ValueError(f"Seed {seed}: {mode} cost differs from comparison.csv")

    for mode, (tree, trace) in runs.items():
        accepted = [x["round"] for x in trace if x["accepted"]]
        yield dict(
            seed=seed, mode=mode, rounds=len(trace), accepts=len(accepted),
            accepted_rounds=" ".join(map(str, accepted)),
            feature_order=" ".join(x["feature"] for x in trace),
            same_tree_as_adaptive=int(tree == adaptive_tree),
            validation_total=run.score(tree, valid),
            fresh_total=totals[mode], fresh_mean=f"{totals[mode] / 768:.6f}",
        )


def main():
    archived = json.loads((ROOT / "policies.json").read_text(encoding="utf-8"))
    with (ROOT / "comparison.csv").open(encoding="utf-8", newline="") as stream:
        fresh = {int(r["seed"]): r for r in csv.DictReader(stream)
                 if r["scene"] == "fresh"}
    rows = [row for seed in range(10)
            for row in evaluate_seed(seed, archived[seed], fresh[seed])]
    with (ROOT / "ablation.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("Verified 10 full V2 trajectories and 20 fresh costs against archived files.")
    for mode in MODES:
        part = [r for r in rows if r["mode"] == mode]
        print(mode, "rounds:", sum(r["rounds"] for r in part),
              "accepts:", sum(r["accepts"] for r in part),
              "identical trees:", sum(r["same_tree_as_adaptive"] for r in part),
              "fresh mean:", round(sum(r["fresh_total"] for r in part) / 7680, 6))
    orders = {(r["seed"], r["mode"]): r["feature_order"] for r in rows}
    changes = sum(orders[i, "memory"] != orders[i, "adaptive"] for i in range(10))
    print("Seeds with a different feature sequence under credit priority:", changes)


if __name__ == "__main__":
    main()
