"""Small checks for the toy cell and the rule-induction learner."""
import unittest

from env import INITIAL, State, step
from learner import LookupBaseline, SymbolicWorldModel


class EnvTests(unittest.TestCase):
    def test_arrive_fills_queue_until_cap(self):
        s = INITIAL
        s = step(s, "arrive")
        self.assertEqual(s.queue, 1)
        s = step(step(step(s, "arrive"), "arrive"), "arrive")
        self.assertEqual(s.queue, 3)

    def test_complete_breaks_at_wear_limit(self):
        running = State("running", 0, 0, 2, 0)
        down = step(running, "complete", regime="A")
        self.assertEqual(down.machine, "down")
        self.assertEqual(down.wear, 3)
        earlier = step(State("running", 0, 0, 1, 0), "complete", regime="B")
        self.assertEqual(earlier.machine, "down")
        self.assertEqual(earlier.wear, 2)


class LearnerTests(unittest.TestCase):
    def test_symbolic_model_generalizes_unseen_arrive(self):
        swm = SymbolicWorldModel()
        s = INITIAL
        for _ in range(2):
            s2 = step(s, "arrive")
            swm.observe(s.as_dict(), "arrive", s2.as_dict())
            s = s2
        unseen = State("idle", 2, 0, 0, 0)
        self.assertEqual(swm.predict(unseen.as_dict(), "arrive")["queue"], 3)

    def test_lookup_predicts_no_change_when_unseen(self):
        lut = LookupBaseline()
        s = INITIAL.as_dict()
        lut.observe(s, "arrive", step(INITIAL, "arrive").as_dict())
        unseen = State("idle", 2, 0, 0, 0).as_dict()
        self.assertEqual(lut.predict(unseen, "arrive"), unseen)


if __name__ == "__main__":
    unittest.main()
