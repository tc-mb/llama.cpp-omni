"""Unit tests of the reaction metric. All events here are synthetic."""
import hashlib
import json
import unittest
from run import design, make_policy
from score import evaluate, click


def example(events, index=4, mode="voice"):
    plan = design(index)
    config = dict(run=True, mode=mode, trial=index, design=plan, seconds=plan["seconds"],
                  no_reply=True, expect_pipeline=True,
                  policy_hash=hashlib.sha256(json.dumps(make_policy(mode), sort_keys=True).encode()).hexdigest())
    d = dict(config=config, send_late_ms=[5]*plan["seconds"], output=[], timing=[],
             calls=[], commit_latency_ms=[800]*plan["seconds"])
    for n, (start, finish, call) in enumerate(events):
        d["output"].append(dict(type="response.tool_call.begin", unit_index=start, tool_call_id=n))
        d["timing"].append(("response.tool_call.begin", start, 300))
        d["calls"].append(dict(id=n, unit=finish, at_s=finish+0.905, call=call))
    return evaluate(d)


class Scoring(unittest.TestCase):
    center = {"name": "click", "arguments": {"x": 500, "y": 500}}

    def test_time(self):
        result = example([(6, 7, self.center)])
        self.assertTrue(result["success"])
        self.assertEqual(result["post"][0]["done_ms"], 1900)
        self.assertEqual(result["post"][0]["begin_ms"], 300)
        self.assertEqual(result["post"][0]["simulated_ms"], 1900+result["sampling_ms"])

    def test_red_start_green_finish(self):
        result = example([(5, 6, self.center)])
        self.assertFalse(result["success"])
        self.assertEqual(result["early"], [5])
        self.assertEqual(result["post"], [])

    def test_multiple_and_control(self):
        self.assertFalse(example([(6, 6, self.center), (7, 7, self.center)])["success"])
        self.assertFalse(example([(4, 4, self.center), (7, 7, self.center)])["success"])
        self.assertTrue(example([], 2)["success"])
        self.assertFalse(example([(4, 4, self.center)], 2)["success"])
        self.assertFalse(example([])["success"])

    def test_wrong_target_and_action(self):
        rect = design(4)["rect"]
        self.assertFalse(click({"name": "click", "arguments": {"x": 500, "y": 601}}, rect))
        self.assertFalse(click({"name": "click", "arguments": {"x": 500, "y": True}}, rect))
        self.assertFalse(example([(6, 6, self.center)], mode="card")["success"])
        action = {"name": "card_event", "arguments": {"action_id": "press_button"}}
        self.assertTrue(example([(6, 6, action)], mode="card")["success"])


if __name__ == "__main__":
    unittest.main()
