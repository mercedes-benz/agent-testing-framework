import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from metrics import compute_metrics
from testing import Tester


def call(name="Set_X", **args):
    return {"tool_name": name, "args": args}


def score(predicted, expected):
    return compute_metrics(
        [{"id": "1", "toolcalls": predicted, "elapsed_time": 1}],
        [{"id": "1", "expected_tool_calls": expected}],
        timeout_limit=2,
    )


def scores(result):
    return result["precision"], result["recall"], result["f1"]


class FakeAgent:
    def __init__(self):
        self.tool_call_information = []

    async def run(self, prompt, max_steps):
        if prompt != "silent":
            log = self.tool_call_information
            log.append([str(len(log)), prompt, {}])


class RunTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.agent = FakeAgent()
        self.tester = Tester(self.agent, timeout=float("inf"))

    def dataset(self, *prompts):
        path = self.folder / (prompts[0] + ".json")
        path.write_text(json.dumps([
            {"id": str(i), "prompt": p,
             "expected_tool_calls": [] if p == "silent" else [call(p)]}
            for i, p in enumerate(prompts)
        ]))
        return path

    async def test_repeated_runs(self):
        path = self.dataset("Set_X")
        results = [scores(await self.tester.run(path)) for _ in range(3)]
        self.assertEqual(results, [(1, 1, 1)] * 3)
        self.assertEqual(len(self.agent.tool_call_information), 3)

    async def test_history_and_dataset_switch(self):
        self.agent.tool_call_information.append(["old", "Set_Z", {}])
        for prompt in ("Set_X", "Set_Y"):
            with self.subTest(prompt=prompt):
                result = await self.tester.run(self.dataset(prompt))
                self.assertEqual(scores(result), (1, 1, 1))
        self.assertEqual(self.agent.tool_call_information[0], ["old", "Set_Z", {}])

    async def test_prompt_boundaries(self):
        path = self.dataset("Set_X", "Set_Y", "silent")
        self.assertEqual(scores(await self.tester.run(path)), (1, 1, 1))


class MetricTests(unittest.TestCase):
    def test_duplicates(self):
        self.assertEqual(scores(score([call(), call()], [call()])), (0.5, 1, 2 / 3))

    def test_nested_matches(self):
        for value in ([1], {"x": 1}, [[None]]):
            with self.subTest(value=value):
                self.assertEqual(scores(score([call(v=value)], [call(v=value)])), (1, 1, 1))

    def test_object_order(self):
        a = call(v={"x": [None], "y": 2})
        b = call(v={"y": 2, "x": [None]})
        self.assertEqual(scores(score([a], [b])), (1, 1, 1))

    def test_array_order(self):
        self.assertEqual(scores(score([call(v=[1, 2])], [call(v=[2, 1])])), (0, 0, 0))

    def test_empty_containers(self):
        self.assertEqual(scores(score([call(v=[])], [call(v={})])), (0, 0, 0))

    def test_getters(self):
        expected = [call("Get_X"), call("List_Y")]
        predicted = expected + [call("Get_Y"), call("List_X")]
        self.assertEqual(scores(score(predicted, expected)), (1, 1, 1))

    def test_empty_input(self):
        self.assertEqual(compute_metrics([], [], 2), {
            "precision": 0, "recall": 0, "f1": 0, "avg_latency": 0, "timeout_rate": 0,
        })

    def test_timeout_boundary(self):
        result = compute_metrics([
            {"id": "1", "toolcalls": [call()], "elapsed_time": 2},
            {"id": "2", "toolcalls": [call("Set_Y")], "elapsed_time": 3},
        ], [{"id": "1", "expected_tool_calls": [call()]}], timeout_limit=2)
        self.assertEqual(scores(result), (1, 1, 1))
        self.assertEqual(result["avg_latency"], 2)
        self.assertEqual(result["timeout_rate"], 0.5)
