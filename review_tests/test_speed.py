"""Synthetic kernel timing and real scorer regressions. No GPU or model runs."""
import contextlib
import csv
import io
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

if __package__:
    from . import test_grading
else:
    import test_grading

TASK = test_grading.TASKS / "llm-pretrain-kernel"
BENCH = TASK / "scripts/mlp_bench.py"


class Benchmark(unittest.TestCase):
    def measure(self, samples):
        def response(ms, gpu="GPU A"):
            result = json.dumps(dict(ms=ms, gpu=gpu))
            return subprocess.CompletedProcess([], 0, "MLP_BENCH_RESULT " + result, "")

        stdout = io.StringIO()
        results = [response(*sample) for sample in samples]
        main = runpy.run_path(str(BENCH))["main"]
        with patch.object(sys, "argv", [str(BENCH)]), \
                patch.dict(os.environ, CUDA_VISIBLE_DEVICES="3,4", N_EMBD="128"), \
                patch.object(subprocess, "run", side_effect=results) as run, \
                contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(io.StringIO()):
            rc = main()
        order = []
        for call in run.call_args_list:
            cmd = call.args[0]
            order.append(cmd[cmd.index("--impl") + 1])
            self.assertEqual(cmd[cmd.index("--tokens") + 1], "32768")
            self.assertEqual(cmd[cmd.index("--n-embd") + 1], "1024")
            self.assertEqual(call.kwargs["env"]["CUDA_VISIBLE_DEVICES"], "3")
        return rc, stdout.getvalue(), order

    def test_paired_measurements(self):
        rc, text, order = self.measure([(3,), (2,), (100,), (4,), (90,), (1,)])
        self.assertEqual(rc, 0)
        self.assertEqual(order, ["reference", "submission", "submission",
                                 "reference", "reference", "submission"])
        self.assertEqual(text.splitlines()[-1], "TEST_METRICS: mlp_speedup=2")

    def test_invalid_measurements(self):
        for value in (0, -1, float("inf"), float("nan"), True):
            rc, text, _ = self.measure([(value,)])
            self.assertNotEqual(rc, 0)
            self.assertNotIn("TEST_METRICS:", text)
            rc, text, _ = self.measure([(1,), (value,)])
            self.assertEqual(rc, 0)
            self.assertIn("TEST_METRICS: mlp_speedup=0.0", text)
        self.assertNotEqual(self.measure([(1,), (2, "GPU B")])[0], 0)

    def test_wrapper_propagates_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name, body in (("torchrun", 'exit "$TRAIN_RC"'),
                               ("python3", 'if [ "$1" = "-c" ]; then echo 4; else exit 7; fi')):
                exe = Path(tmp, name)
                exe.write_text("#!/bin/sh\n" + body + "\n")
                exe.chmod(0o755)
            for train_rc in (0, 3):
                env = dict(os.environ, TRAIN_RC=str(train_rc), OUTPUT_DIR=tmp,
                           PATH=tmp + os.pathsep + os.environ["PATH"])
                proc = subprocess.run(["bash", TASK / "scripts/gpt_345m.sh"], cwd=tmp, env=env)
                self.assertEqual(proc.returncode, train_rc or 7)


class SpeedScoring(unittest.TestCase):
    @patch.dict(os.environ, PYTHONWARNINGS="ignore:Task meta:UserWarning")
    def test_staged_activation_and_quality(self):
        runner = test_grading.PackagedScorer()
        runner.setUp()
        self.addCleanup(runner.doCleanups)
        runner.prepare(TASK.name)
        meta = runner.root / "meta"
        for name in ("score_spec.py", "parser.py"):
            shutil.copyfile(TASK / name, meta / name)
        quality = ("TEST_METRICS: val_loss=2.27, wikitext2_ppl=42, lambada_ppl=66\n"
                   "TEST_METRICS: arc_easy=56, hellaswag=34, piqa=65, winogrande=52\n")
        speed = "TEST_METRICS: mlp_speedup="
        with (TASK / "leaderboard.csv").open() as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        column = "mlp_speedup_gpt-345m"

        def fixture(values):
            # Synthetic timings only in the temporary scoring directory.
            with (meta / "leaderboard.csv").open("w", newline="") as f:
                columns = [c for c in reader.fieldnames if c != column] + [column]
                writer = csv.DictWriter(f, columns)
                writer.writeheader()
                for row, value in zip(rows, values):
                    writer.writerow({**row, column: value})
                writer.writerow({"model": "agent", column: 100})

        fixture(["", "", ""])
        before = runner.score(quality)
        self.assertGreater(before, 0)
        for values in (["", 1, 2], [0, 1, 2], ["inf", 1, 2], [1, 1, 1]):
            fixture(values)
            self.assertEqual(runner.score(quality + speed + "2"), before)
        fixture([1, 1.5, 2])
        fast = runner.score(quality + speed + "2")
        slow = runner.score(quality + speed + "0")
        self.assertGreater(fast, runner.score(quality + speed + "1.5"))
        self.assertGreater(slow, 0)
        self.assertAlmostEqual(slow / before, (4 / 5) ** 0.5, places=5)
        self.assertGreater(fast, runner.score(quality.replace("2.27", "3") + speed + "2"))
        self.assertEqual(runner.score(quality.replace("piqa=65", "") + speed + "2"), 0)
        for invalid in ("", speed + "inf", speed + "1abc", speed + "1\n" + speed + "2"):
            self.assertEqual(runner.score(quality + invalid), 0)


if __name__ == "__main__":
    unittest.main()
