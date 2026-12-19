import random
import unittest
from unittest.mock import patch

import run
from online import Controller, plan
from tune import neighbors, tune


class TestStreaming(unittest.TestCase):
    def test_bitsets_vs_reference(self):
        rng=random.Random(329)
        for _ in range(2000):
            a=[[rng.randrange(7) for _ in range(4)] for _ in range(4)]
            if not sum(a[0]):
                a[0][0]=1
            w=rng.randrange(97)
            j,cost,b=plan(a,w)
            y=run.evaluate(a,w)[1]
            self.assertEqual(cost,min(y[0],y[1]))
            self.assertEqual(cost,y[j])
            self.assertEqual(b+max(0,98-w),y[2])

    def test_all_actions_commit_before_feedback(self):
        a=[[12]*4 for _ in range(4)]
        c=Controller("tuned")
        with self.assertRaises(RuntimeError): c.observe(1)
        with patch("run.evaluate",side_effect=AssertionError):
            self.assertEqual(c.choose(a,0),0)
            with self.assertRaises(RuntimeError): c.choose(a,0)
            c.observe(900)
        self.assertEqual(c.estimate,98)
        self.assertIsNone(c.pending)

    def test_censoring(self):
        c=Controller("tuned",gain=4)
        self.assertEqual(c.decide((0,200,76),96),2)
        c.observe(76)
        self.assertEqual(c.estimate,96)
        c.estimate=80
        c.decide((0,200,76),96)
        c.observe(76)
        self.assertEqual(c.estimate,80)

    def test_prefix_and_identifiability(self):
        c=Controller("tuned",gain=2)
        d=Controller("tuned",gain=2)
        for _ in range(4):
            self.assertEqual(c.decide((0,20,18),0),d.decide((0,20,18),0))
            c.observe(20)
            d.observe(20)
        self.assertEqual(c.estimate,d.estimate)
        self.assertEqual(c.decide((0,600,100),0),2)
        self.assertEqual(d.decide((0,600,100),0),2)
        c.observe(198)
        d.observe(296)
        self.assertEqual((c.estimate,d.estimate),(98,147))
        self.assertNotEqual(c.decide((0,225,100),0),d.decide((0,225,100),0))

    def test_search_gate(self):
        result=tune([[((0,20,18),0,(20,30,116))]],[[((0,20,18),0,(20,30,116))]])
        self.assertEqual(result["initial"],result["config"])
        self.assertFalse(any(r["accept"] for r in result["trace"]))
        self.assertEqual(len(result["trace"]),len(list(neighbors(result["initial"]))))

    def test_exact_when_startup_is_known(self):
        rng=random.Random(10)
        c=Controller("frozen")
        for _ in range(300):
            a,w=run.workload(rng)
            j=c.choose(a,w)
            _,y=run.evaluate(a,w)
            self.assertEqual(y[j],min(y))
            c.observe(y[j])


if __name__=="__main__":
    unittest.main()
