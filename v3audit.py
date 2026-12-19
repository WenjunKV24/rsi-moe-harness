"""Run python v3audit.py to summarize the archived V3 stream_scores.csv.

Every contrast is left cost minus right cost in ticks per dispatch. Positive
values and "wins" favor the right-hand method. A seed is the independent unit.
The equal-weight comparison averages the four scenes within each seed first.
"""
import csv
from math import sqrt
from pathlib import Path
from statistics import mean, stdev


HERE = Path(__file__).resolve().parent
SCENES = ("stable", "drift", "rapid", "hot")
SEEDS = tuple(range(100, 110))
DISPATCHES = 960
T_CRITICAL = 2.262  # Two-sided 95% t interval, df = 9, as in stream.py.
CONTRASTS = (
    ("v2", "tuned"),
    ("frozen", "tuned"),
    ("slow", "tuned"),
    ("passive", "tuned"),
    ("adaptive", "passive"),
    ("periodic", "passive"),
)


def load_totals(path):
    totals = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["scene"], int(row["seed"]), row["method"]
            if key in totals:
                raise ValueError(f"Duplicate V3 observation: {key}")
            if key[0] not in SCENES or key[1] not in SEEDS:
                raise ValueError(f"Unexpected V3 observation: {key}")
            totals[key] = int(row["total"])
    methods = {method for pair in CONTRASTS for method in pair}
    for scene in SCENES:
        for seed in SEEDS:
            for method in methods:
                if (scene, seed, method) not in totals:
                    raise ValueError(f"Missing result: {scene}, {seed}, {method}")
    return totals


def contrast(totals, scenes, left, right):
    n = len(SEEDS)
    scale = DISPATCHES * len(scenes)
    # Subtract integer totals before converting to ticks. Count exact ties.
    differences = [
        sum(totals[scene, seed, left] - totals[scene, seed, right] for scene in scenes)
        / scale
        for seed in SEEDS
    ]
    gap = mean(differences)
    margin = T_CRITICAL * stdev(differences) / sqrt(n)
    return {
        "scene": "equal_weight" if len(scenes) > 1 else scenes[0],
        "left": left,
        "right": right,
        "paired_seeds": n,
        "dispatches_per_seed": scale,
        "mean_left_minus_right": f"{gap:.8f}",
        "ci95_low": f"{gap - margin:.8f}",
        "ci95_high": f"{gap + margin:.8f}",
        "wins": sum(x > 0 for x in differences),
        "ties": differences.count(0),
        "losses": sum(x < 0 for x in differences),
    }


def main():
    totals = load_totals(HERE / "stream_scores.csv")
    groups = [SCENES] + [(scene,) for scene in SCENES]
    rows = [contrast(totals, group, a, b) for group in groups for a, b in CONTRASTS]
    output = HERE / "v3audit.csv"
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("Left minus right (tick/dispatch). Positive gap = right wins.")
    print("10 paired seeds; four scenes averaged within seed for equal_weight.")
    print("Unadjusted 95% paired t intervals. Wins/ties/losses refer to the right.")
    for r in rows:
        print(f"{r['scene']:12} {r['left']:8} - {r['right']:7} "
              f"{r['mean_left_minus_right']:>12} "
              f"[{r['ci95_low']}, {r['ci95_high']}] "
              f"{r['wins']}/{r['ties']}/{r['losses']}")
    print(f"Wrote {len(rows)} comparisons to {output.name}.")


if __name__ == "__main__":
    main()
