"""Independent checks of the V4 action catalogue, accounting and feedback path."""
from itertools import product
import random
import unittest
from unittest.mock import patch

import bank
import online
import trial


# Cyclic costs 189 and the port lower bound is 185. At W=24, table 1 ties
# the cyclic schedule while tables 3 and 4 both attain the lower bound.
CASE = [[23, 40, 34, 40], [44, 48, 48, 45],
        [21, 14, 10, 20], [17, 21, 48, 20]]


def config(**changes):
    return dict(bank.DEFAULT, **changes)


class TestBank(unittest.TestCase):
    def test_catalogue_is_complete_and_feasible(self):
        self.assertEqual(len(bank.TABLES), 24)
        self.assertEqual(len(set(bank.TABLES)), 24)
        self.assertEqual(tuple(trial.LIB), tuple(range(1, 24)))
        self.assertEqual(bank.TABLES[0], tuple(
            tuple((i + k) % 4 for i in range(4)) for k in range(4)))
        for table in bank.TABLES:
            self.assertEqual([stage[0] for stage in table], list(range(4)))
            for stage in table:
                self.assertEqual(sorted(stage), list(range(4)))
            edges = [(sender, dest) for stage in table
                     for sender, dest in enumerate(stage)]
            self.assertCountEqual(edges, product(range(4), repeat=2))

    def test_duration_and_action_ids(self):
        # Compute stage lengths from the catalogue independent of duration().
        costs = {k: sum(max(CASE[i][j] for i, j in enumerate(stage))
                        for stage in table)
                 for k, table in enumerate(bank.TABLES)}
        self.assertEqual((costs[0], costs[1], costs[3]), (189, 189, 185))
        for window in (22, 24, 96):
            f = bank.features(CASE, window, trial.LIB)
            self.assertEqual(f[1], 189)
            for k in trial.LIB:
                self.assertEqual(trial.cost_of(k+2, f, (0, 0, 0)),
                                 costs[k] + max(0, 24-window))
            self.assertEqual(trial.cost_of(2, f, (0, 0, 237)), 237)

    def test_plan_equals_previous_controller(self):
        rng = random.Random(743)
        matrices = [[[k]*4 for _ in range(4)] for k in (0, 1, 255)]
        matrices += [[[rng.randrange(7) for _ in range(4)] for _ in range(4)]
                     for _ in range(200)]
        for a in matrices:
            for w in (0, 23, 24, 25, 96, 256):
                self.assertEqual(bank.plan(a, w), online.plan(a, w))

    def test_reject_bad_input(self):
        for a, w in [([], 0), (CASE, -1), ([[]]*4, 0),
                     ([[False]*4]*4, 0), ([[-1]*4]*4, 2)]:
            with self.assertRaises(ValueError):
                bank.plan(a, w)

    def test_empty_bank_matches_v3_step_by_step(self):
        before = online.Controller("tuned", gain=4, horizon=256)
        after = bank.Dispatch(config())
        changed = 0
        for a, w, _, _, y in trial.new_inputs(876, "rapid"):
            j = before.choose(a, w)
            self.assertEqual(after.choose(a, w), (j, 0, False))
            before.observe(y[j])
            after.observe(y[j])
            self.assertEqual(before.estimate, after.price)
            changed += int(j == 2)
        self.assertGreater(changed, 0)

    def test_cut_strictness_and_scan_count(self):
        for cut, expected in [(3, (5, 3, False)), (4, (0, 0, False))]:
            ctrl = bank.Dispatch(config(tables=[1, 3, 4], cut=cut))
            with patch.object(bank, "duration", wraps=bank.duration) as evaluate:
                self.assertEqual(ctrl.choose(CASE, 24), expected)
                self.assertEqual(evaluate.call_count, expected[1])

    def test_charges_include_losing_tables_and_skip_filtered_rows(self):
        cached = bank.features(CASE, 24, trial.LIB)
        rows = [(cached, 24, (189, 202, 271))] * trial.N
        for ids, cut, raw, checks in [([1], 0, 189, 1), ([1, 3, 4], 3, 185, 3),
                                      ([1, 3, 4], 4, 189, 0)]:
            cfg = config(tables=ids, cut=cut)
            stats = trial.assess(rows, cfg)
            self.assertEqual(stats["raw"], trial.N*raw)
            self.assertEqual(stats["checks"], trial.N*checks)
            expected = raw + trial.FEE*checks
            self.assertEqual(stats["total"], trial.N*expected)
            self.assertEqual(stats["p95"], expected)
            self.assertEqual(trial.objective([rows], cfg), stats["total"])

    def test_cached_replay_matches_direct_selection(self):
        data = list(trial.new_inputs(928, "irregular"))[:240]
        cached = [bank.features(a, w, trial.LIB) for a, w, *_ in data]
        for cfg in [config(tables=[4, 14, 17, 18, 13], cut=8),
                    config(tables=[7, 2], cut=2, smooth=True, budget=2),
                    config(tables=list(trial.LIB))]:
            live, replay = bank.Dispatch(cfg), bank.Dispatch(cfg)
            for (a, w, _, _, y), f in zip(data, cached):
                decision = live.choose(a, w)
                self.assertEqual(decision, replay.decide(f, w))
                action = decision[0]
                elapsed = trial.cost_of(action, f, y)
                live.observe(elapsed)
                replay.observe(elapsed)
                self.assertEqual((live.price, live.debt), (replay.price, replay.debt))

    def test_observation_order_and_no_simulator_access(self):
        ctrl = bank.Dispatch(config(tables=[3]))
        with self.assertRaises(RuntimeError):
            ctrl.observe(0)
        with patch("run.evaluate", side_effect=AssertionError), \
             patch("run.decompose", side_effect=AssertionError):
            self.assertEqual(ctrl.choose(CASE, 24)[0], 5)
            with self.assertRaises(RuntimeError):
                ctrl.choose(CASE, 24)
            ctrl.observe(185)
        self.assertEqual(ctrl.price, 98)
        with self.assertRaises(RuntimeError):
            ctrl.observe(185)

    def test_chosen_feedback_changes_future_actions_only(self):
        a, b = bank.Dispatch(config()), bank.Dispatch(config())
        for c in (a, b):
            self.assertEqual(c.decide((0, 350, 100, 88, {}), 0)[0], 2)
        a.observe(198)
        b.observe(296)
        self.assertEqual((a.price, b.price), (98, 196))
        decision = (0, 250, 100, 88, {})
        self.assertEqual(a.decide(decision, 0)[0], 2)
        self.assertEqual(b.decide(decision, 0)[0], 0)
        old = b.price
        b.observe(250)
        self.assertEqual(b.price, old)

    def test_censored_observations_and_freeze(self):
        c = bank.Dispatch(config())
        model = (1, 300, 100, 88, {})
        for window in (80, 120):
            self.assertEqual(c.decide(model, window)[0], 2)
            pre = c.price
            c.observe(100)
            self.assertEqual(c.price, min(pre, window))
        locked = bank.Dispatch(config(), freeze=True)
        self.assertEqual(locked.decide(model, 0)[0], 2)
        locked.observe(296)
        self.assertEqual(locked.price, 98)

    def test_opportunity_debt_is_cleared_by_observed_probe(self):
        c = bank.Dispatch(config(budget=2))
        c.decide((0, 400, 100, 88, {}), 0)
        c.observe(296)
        for _ in range(20):
            action, _, probe = c.decide((0, 230, 100, 88, {}), 0)
            if probe:
                self.assertEqual(action, 2)
                c.observe(198)
                self.assertEqual((c.price, c.debt), (98, 0))
                break
            self.assertEqual(action, 0)
            self.assertGreater(c.debt, 0)
            c.observe(230)
        else:
            self.fail("a sequence of plausible opportunities should trigger a probe")


if __name__ == "__main__":
    unittest.main()
