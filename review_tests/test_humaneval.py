"""Offline regressions for the mas-topology HumanEval runner."""
import contextlib
import importlib.util
import io
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock


RUNNER = Path(__file__).resolve().parents[1] / "tasks/mas-topology/edits/run_humaneval.py"
spec = importlib.util.spec_from_file_location("run_humaneval", RUNNER)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)

CHECK = "def check(candidate):\n    assert candidate(-2) == 9\n"


class HumanEval(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.output = Path(work.name)

    def write(self, name, source):
        path = self.output / name
        path.write_text(source, encoding="utf-8")
        return path

    def run_problem(self):
        problem = dict(task_id="HumanEval/0", prompt="def answer(x):\n    pass",
                       test=CHECK, entry_point="answer")
        log = io.StringIO()
        with (
            mock.patch.object(sys, "argv", ["runner", "--timeout", "5"]),
            mock.patch.object(runner, "load_problems", return_value=[problem]),
            mock.patch.object(runner, "run_macnet", return_value=True) as generate,
            mock.patch.object(runner, "find_warehouse_dir", return_value=self.output),
            mock.patch.object(runner, "run_test", wraps=runner.run_test) as evaluate,
            contextlib.redirect_stdout(log),
        ):
            runner.main()
        generate.assert_called_once()
        evaluate.assert_called_once()
        self.assertEqual(evaluate.call_args.kwargs["timeout"], 5)
        self.assertIn("provisional until recalibration", log.getvalue())
        return log.getvalue()

    def test_module_preserves_dependencies(self):
        self.write("main.py", "class Decoy:\n    def answer(self, x): return 0")
        self.write("adjust.py", "DELTA = 1")
        self.write("unrelated.py", "raise RuntimeError('do not concatenate files')")
        self.write("solution.py", """
from __future__ import annotations
import math
from adjust import DELTA

def decorate(fn):
    return lambda x: fn(x) + DELTA

@decorate
def answer(x: int):
    return helper(x)

def helper(x):
    return math.fabs(x) * 4

if __name__ == "__main__":
    raise RuntimeError("example only")
""")
        self.assertIn("pass_at_1=1.0000 passed=1 total=1", self.run_problem())

    def test_fail_once_even_with_second_correct_solution(self):
        self.write("main.py", "def check(candidate): pass\ndef answer(x): return 0")
        self.write("alternate.py", "def answer(x): return 9")
        with mock.patch.dict(os.environ, {"PYTHONOPTIMIZE": "1"}):
            self.assertIn("pass_at_1=0.0000 passed=0 total=1", self.run_problem())

    def test_exit_or_missing_definition_cannot_pass(self):
        for source in ("raise SystemExit(0)\ndef answer(x): return 9",
                       "def answer(x): raise SystemExit(0)",
                       "class Decoy:\n    def answer(x): return 9",
                       "def answer(x): return missing_helper(x)"):
            with self.subTest(source=source):
                module = self.write("main.py", source)
                self.assertFalse(runner.run_test(module, CHECK, "answer"))

    def test_timeout_is_failure(self):
        module = self.write("solution.py", "answer = lambda x: 9")
        self.assertEqual(runner.find_solution_module(self.output, "answer"), module)
        with mock.patch.object(runner.subprocess, "run",
                               side_effect=runner.subprocess.TimeoutExpired("python", 1)) as run:
            self.assertFalse(runner.run_test(module, CHECK, "answer", timeout=1))
        run.assert_called_once()
        self.assertEqual(run.call_args.kwargs["timeout"], 1)


if __name__ == "__main__":
    unittest.main()
