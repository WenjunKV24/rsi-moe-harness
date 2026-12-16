import random
import unittest
from unittest.mock import patch

import policy
import run


class TestPolicy(unittest.TestCase):
    def test_bounds(self):
        rng = random.Random(24)
        for _ in range(1200):
            a = [[rng.randrange(8) for j in range(4)] for i in range(4)]
            w = rng.choice([0,16,48,96])
            g = run.evaluate(a,w)[1][1]
            lo,hi = policy.bounds(a,max(0,24-w))
            self.assertTrue(lo <= g <= hi)
            rest = policy.first_stage(a)
            l2,h2 = policy.bounds(rest,max(0,24-w)+max(map(max,a)))
            self.assertTrue(l2 <= g <= h2)

    def test_certificates(self):
        rng = random.Random(43)
        for hot in [True,False]:
            for _ in range(500):
                a,w = run.workload(rng,hot)
                other,x = policy.inspect(a,w,196 if hot else 98)
                y = run.evaluate(a,w,hot)[1]
                if x[0] <= 0 or x[0] >= x[1]:
                    self.assertEqual(y[policy.choose(None,other,x)],min(y))

    def test_no_oracle(self):
        a = [[0,1,2,3],[4,3,1,2],[5,3,0,0],[2,2,3,4]]
        with patch("run.evaluate",side_effect=AssertionError), patch("run.decompose",side_effect=AssertionError):
            self.assertIn(policy.predict({"splits":{},"actions":{"":1}},a,16),range(3))

    def test_uniform_and_empty(self):
        for k in [0,1,50]:
            self.assertEqual(policy.predict(None,[[k]*4 for _ in range(4)],0),0)
        with self.assertRaises(ValueError):
            policy.inspect([[1]],0)

    def test_learning_and_failure_memory(self):
        fit = [((k,30,32,150,16), (10,20) if k <= 10 else (30,20))
               for k in range(1,21) for _ in range(2)]
        tree,log = policy.train(fit,fit)
        self.assertEqual(tree["splits"][""],[0,10])
        self.assertTrue(log[0]["accepted"])
        self.assertEqual(log[-1]["blocked"],list(range(5)))
        self.assertEqual(len(log),6)
        failed,log = policy.train(fit,[(x,(b,a)) for x,(a,b) in fit])
        self.assertEqual(failed["splits"],{})
        self.assertEqual(len(log),5)
        self.assertFalse(any(t["accepted"] for t in log))


if __name__ == "__main__":
    unittest.main()
