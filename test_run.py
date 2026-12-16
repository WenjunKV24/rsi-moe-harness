import unittest
import random
import run as r


class TestLoop(unittest.TestCase):
    def test_matchings_are_feasible(self):
        rng = random.Random(123)
        for _ in range(100):
            a, w = r.workload(rng)
            sent = [[0]*4 for i in range(4)]
            stages = r.decompose(a)
            for perm, dt in stages:
                self.assertEqual(sorted(perm), list(range(4)))
                for i,j in enumerate(perm):
                    sent[i][j] += dt
            self.assertTrue(all(sent[i][j] >= a[i][j] for i in range(4) for j in range(4)))
            lower = max(max(map(sum,a)), max(map(sum,zip(*a))))
            self.assertEqual(sum(dt for _,dt in stages), lower)
            self.assertGreaterEqual(min(r.evaluate(a,w)[1]),lower)

    def test_hand_case(self):
        # One hot bipartite permutation spanning all even offsets.
        a = [[0]*4 for _ in range(4)]
        for i,j in enumerate((0, 3, 2, 1)):
            a[i][j] = 64
        self.assertEqual(r.evaluate(a,48)[1], (128,64,126))
        self.assertEqual(r.evaluate(a,0)[1], (128,88,174))

    def test_replay_and_rollback(self):
        train, valid = r.dataset(100001,768), r.dataset(100002,384)
        tree, log = r.improve(train,valid,"adaptive",0)
        prev = {"splits": {}, "actions": {"": 0}}
        for step in log:
            self.assertEqual(step["before"], r.score(prev, valid))
            candidate, patch = r.propose(prev,train,r.FEATURES.index(step["feature"]))
            self.assertEqual(patch, step["patch"])
            self.assertEqual(r.score(candidate,valid), step["candidate"])
            accept = step["candidate"] < step["before"]
            self.assertEqual(accept, step["accepted"])
            self.assertEqual(step["tree"], candidate if accept else prev)
            prev = step["tree"]
        self.assertEqual(prev,tree)
        self.assertEqual([x["round"] for x in log if x["accepted"]], [1,2,3,5])
        self.assertEqual(log[3]["candidate"]-log[3]["before"],17)

    def test_credit_changes_search(self):
        train,valid = r.dataset(100001,768), r.dataset(100002,384)
        a = r.improve(train,valid,"adaptive",0)[1]
        b = r.improve(train,valid,"fixed",0)[1]
        self.assertEqual(a[5]["feature"], "pair_pct")
        self.assertEqual(b[5]["feature"], "tokens")
        self.assertEqual(a[4]["credit_after"], a[5]["credit_before"])

    def test_repeatable(self):
        self.assertEqual(r.dataset(23,20), r.dataset(23,20))
        self.assertNotEqual(r.dataset(23,20), r.dataset(24,20))


if __name__ == "__main__":
    unittest.main()
