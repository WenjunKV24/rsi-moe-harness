"""Streaming selector. No simulator imports. All times in model ticks."""
from dataclasses import dataclass


def plan(matrix, window):
    """Calculate cyclic and greedy model times plus fluid's non-startup term.

    A message stays in the first stage whose sender and receiver are both free.
    Edges are visited once in the descending order used by run.evaluate().
    Each newly opened stage is charged only for its largest edge.
    """
    if len(matrix) != 4 or any(len(row) != 4 for row in matrix):
        raise ValueError("expected 4x4 counts")
    if window < 0 or any(type(v) is not int or v < 0 for row in matrix for v in row):
        raise ValueError("invalid input")
    peak = max(max(map(sum,matrix)), max(map(sum,zip(*matrix))))
    cyclic = sum(max(matrix[i][(i+k)%4] for i in range(4)) for k in range(4))
    greedy = max(0,24-window)
    rows, cols, opened = [0]*4, [0]*4, 0
    edges = [(v,i,j) for i,row in enumerate(matrix) for j,v in enumerate(row) if v]
    for v,i,j in sorted(edges,reverse=True):
        occupied = rows[i] | cols[j]
        stage = (occupied+1) & ~occupied
        rows[i] |= stage
        cols[j] |= stage
        if not opened & stage:
            greedy += v
            opened |= stage
            if greedy >= cyclic:  # more edges cannot make greedy cheaper
                return 0, cyclic, peak+12
    return (1,greedy,peak+12) if greedy < cyclic else (0,cyclic,peak+12)


@dataclass
class Controller:
    """A delayed-feedback state machine. choose must precede a single observe."""
    mode: str = "adaptive"
    estimate: float = 98.0
    gap: int = 64
    age: int = 0
    changes: int = 0
    pending: tuple = None
    probes: int = 0
    # Learned outer-loop configuration: gain in quarters, expiry horizon in calls.
    gain: int = 1
    horizon: int = 0

    def __post_init__(self):
        if self.mode not in ("tuned","frozen","slow","passive","periodic","adaptive"):
            raise ValueError("unknown mode")

    def choose(self,matrix,window):
        if self.pending is not None:
            raise RuntimeError("missing observation")
        return self.decide(plan(matrix,window),window)

    def decide(self,model,window):
        """Also used for outer-loop search on cached, label-free model features."""
        if self.pending is not None:
            raise RuntimeError("missing observation")
        other,cost,base = model
        if self.mode == "tuned" and self.horizon:
            self.estimate += (98-self.estimate)/self.horizon
        expected = base + max(0,self.estimate-window)
        self.age += 1
        # Probe only on a plausible opportunity. Never force a known dominated choice.
        probe = (self.mode in ("periodic","adaptive") and self.age >= self.gap
                 and base < cost <= expected and expected-cost <= 90)
        action = 2 if expected < cost or probe else other
        self.pending = (action,base,window,probe)
        self.probes += int(probe)
        return action

    def observe(self,elapsed):
        if self.pending is None:
            raise RuntimeError("no pending action")
        action,base,window,probe = self.pending
        self.pending = None
        if action != 2 or self.mode == "frozen":
            return
        self.age = 0
        # Zero exposed startup gives a censored observation S <= window.
        # Project down to that upper bound, never treat the window as a point label.
        value = window+elapsed-base if elapsed > base else min(window,self.estimate)
        error = value-self.estimate
        surprise = abs(error) > 40
        if self.mode == "tuned":
            self.estimate += self.gain/4*error
        elif surprise and self.mode != "slow":
            self.estimate = float(value)
            self.changes += 1
        else:
            self.estimate += 0.25*error
        if self.mode == "adaptive":
            # A miss buys a shorter feedback interval. Stable observations back off.
            if surprise:
                self.gap = 24
            elif self.gap < 128:
                self.gap = min(128,self.gap*2)

