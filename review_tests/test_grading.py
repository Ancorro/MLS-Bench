"""Small, offline review regressions. No models are trained or downloaded.

Run python review_tests/test_grading.py from a Linux checkout with Python 3.11+,
NumPy and PyTorch. Source checks read the checkout. Packaged score commands
use the committed tree (or MLS_TEST_REF), even with a sparse checkout.
"""
from __future__ import annotations

import ast
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest


ROOT = Path(__file__).resolve().parents[1]
TASKS = ROOT / "tasks"
REF = os.environ.get("MLS_TEST_REF", "HEAD")
REPO = Path(os.environ.get("MLS_TEST_REPO", ROOT))


def functions(path, **scope):
    """Load definitions only. The budget scripts normally run models on import."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    exec(compile(tree, str(path), "exec"), scope)
    return types.SimpleNamespace(**scope)


class ParameterBudget(unittest.TestCase):
    def test_offline(self):
        import torch
        for variant in ("continuous", "adroit", "off2on"):
            with self.subTest(variant=variant):
                algo = types.SimpleNamespace(net=torch.nn.Linear(4, 4))
                algo.first_weight = algo.net.weight[0, 0]
                factory = lambda **kwargs: algo
                module = types.SimpleNamespace(OfflineAlgorithm=factory, OfflineOnlineAlgorithm=factory)
                check = functions(TASKS / f"rl-offline-{variant}/budget_check.py",
                                  torch=torch, state_dim=4, action_dim=4, max_action=1)
                check.count_params.__globals__["load_module"] = lambda *args: module
                self.assertEqual(check.count_params("example"), 20)
                algo.second = torch.nn.Linear(4, 4, bias=False)
                algo.second.weight = algo.net.weight
                algo.offset_view = algo.net.weight[2]
                self.assertEqual(check.count_params("example"), 20)
                algo.scale = torch.ones(3, requires_grad=True)
                algo.scale_alias = algo.scale
                self.assertEqual(check.count_params("example"), 23)
                algo = types.SimpleNamespace(matrix=torch.zeros(4, 4, requires_grad=True))
                algo.z_scalar = algo.matrix[0, 0]
                algo.z_row = algo.matrix[1]
                self.assertEqual(check.count_params("example"), 16)
                matrix = torch.arange(16.).reshape(4, 4).requires_grad_()
                algo = types.SimpleNamespace(matrix=matrix, first=matrix[0, 0], row=matrix[1])
                self.assertEqual(check.count_params("example"), 16)
                algo = types.SimpleNamespace(matrix=matrix, transpose=matrix.T, lower=matrix[1:])
                self.assertEqual(check.count_params("example"), 16)
                algo = types.SimpleNamespace(left=matrix[:, :2], right=matrix[:, 1:3])
                self.assertEqual(check.count_params("example"), 12)
                algo = types.SimpleNamespace(left=matrix[:, ::2], right=matrix[:, 1::2])
                self.assertEqual(check.count_params("example"), 16)
                # Two separate registered parameters can share a storage allocation.
                raw = torch.zeros(8)
                algo = types.SimpleNamespace(left=torch.nn.Parameter(raw[:4]),
                                             right=torch.nn.Parameter(raw[4:]))
                self.assertEqual(check.count_params("example"), 8)

    def test_nested_market_models(self):
        import torch
        for variant in ("stock-prediction", "graph-stock", "concept-drift"):
            with self.subTest(variant=variant):
                check = functions(TASKS / f"quant-{variant}/budget_check.py", torch=torch)
                layer = torch.nn.Linear(1, 2)
                for net in (layer, [layer], {"net": layer}, torch.nn.ModuleList([layer])):
                    self.assertEqual(check.count_torch_params(types.SimpleNamespace(net=net)), 4)
                nested = [layer, {"again": (layer, layer.weight)}]
                nested.append(nested)
                model = types.SimpleNamespace(net=nested, extra=torch.nn.Parameter(torch.zeros(3)))
                self.assertEqual(check.count_torch_params(model), 7)
                wrapper = torch.nn.Module()
                wrapper.extra_layers = [layer]
                self.assertEqual(check.count_torch_params(wrapper), 4)
                self.assertEqual(check.count_torch_params(types.SimpleNamespace()), 0)


class OutputValidation(unittest.TestCase):
    def test_labels(self):
        path = TASKS / "ml-clustering-algorithm/edits/custom_template.py"
        import numpy as np
        import base64
        model = types.SimpleNamespace(fit=lambda x: None)
        check = functions(path, np=np, os=types.SimpleNamespace(environ={"ENV": "test"}),
                          CustomClustering=lambda **kw: model)
        check.main.__globals__["_load_input"] = lambda *args: (np.zeros((2, 1)), 2)
        def run(values):
            model.predict = lambda x: values
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                check.main()
            payload = out.getvalue().split(" labels=")[1].splitlines()[0]
            return np.frombuffer(base64.b64decode(payload), dtype=np.int64).tolist()
        for values in (np.array([1.1, 2.2], object), [1+2j, 1+3j], [np.nan, 2],
                       [1, np.inf], [0, 1.5], np.array([0, 2**63], np.uint64),
                       [0., float(2**63)], np.array([1, 2**70], object), [1]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                run(values)
        for values in ([-1, 0], [-1., 0.], np.array([-1, 0], object)):
            self.assertEqual(run(values), [-1, 0])
        self.assertEqual(run([2**53 + 1, 0.]), [2**53 + 1, 0])
        self.assertEqual(run(np.array([-2**63, 2**63-1], np.int64)), [-2**63, 2**63-1])


class PackagedScorer(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def prepare(self, task):
        # Extract just the trusted scoring code and metadata, never the datasets.
        path = f"harbor/tasks-docker/mls-bench__{task}/tests"
        paths = ["score_task.py", "meta/parser.py", "meta/config.json",
                 "meta/leaderboard.csv", "meta/score_spec.py", "meta/task_id",
                 "mlsbench_src/mlsbench/__init__.py", "mlsbench_src/mlsbench/agent/parsers.py",
                 "mlsbench_src/mlsbench/agent/leaderboard.py", "mlsbench_src/mlsbench/scoring/*.py"]
        data = subprocess.check_output(["git", "archive", "--format=zip", f"{REF}:{path}", *paths], cwd=REPO)
        import zipfile
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            archive.extractall(self.root)
        self.config = json.loads((self.root / "meta/config.json").read_bytes())

    def score(self, text, rc=0, alter=None):
        with tempfile.TemporaryDirectory(dir=self.root) as tmp:
            out = Path(tmp)
            summary = []
            for i, cmd in enumerate(self.config["test_cmds"]):
                logs = []
                for seed in self.config.get("seeds", [42]):
                    path = out / f"{i}-{seed}.log"
                    path.write_text(text)
                    logs.append(dict(seed=seed, rc=rc, log=str(path), elapsed=0.1))
                summary.append(dict(label=cmd["label"], logs=logs))
            if alter:
                alter(summary)
            (out / "eval_summary.json").write_text(json.dumps(summary))
            env = dict(os.environ, PYTHONPATH=str(self.root / "mlsbench_src"), PYTHONUTF8="1")
            subprocess.run([sys.executable, "-B", "score_task.py", "score", "--task-meta", "meta",
                            "--out-dir", tmp, "--reward-out", str(out / "reward.txt")],
                           cwd=self.root, env=env, check=True, timeout=20)
            if (out / "score_error.txt").exists():
                self.assertNotIn("import failed", (out / "score_error.txt").read_text())
            return float((out / "reward.txt").read_text())

    def test_perplexity(self):
        self.prepare("llm-ptq-algorithm")
        def metrics(ppl, ref="4.9072", delta="-0.1072"):
            return f"TEST_METRICS: wikitext2_ppl={ppl} fp16_ppl={ref} degradation={delta} quant_time=10.0"
        self.assertGreater(self.score(metrics("4.8")), 0)
        for raw in (metrics("-1.0000", delta="-5.9072"), metrics("0.99"), metrics("1", "0"),
                    metrics("nan"), metrics("1e400"), metrics("4.8", "inf"), metrics("4.8", delta="nan")):
            with self.subTest(raw=raw):
                self.assertEqual(self.score(raw), 0)

    def test_completion(self):
        self.prepare("rl-offline-continuous")
        text = "Evaluation at step 5000, D4RL score: 95.000\n"
        self.assertGreater(self.score(text), 0)
        for rc in (1, 124, None, False, "0"):
            with self.subTest(rc=rc):
                self.assertEqual(self.score(text + "crash\n", rc), 0)
        for alter in (lambda rows: rows.pop(), lambda rows: rows.append(rows[0]),
                      lambda rows: rows[0]["logs"][0].update(rc=1),
                      lambda rows: rows[0]["logs"][0].pop("rc"),
                      lambda rows: rows[0]["logs"][0].update(seed=7),
                      lambda rows: rows[0]["logs"][0].pop("log"),
                      lambda rows: rows[0]["logs"].clear()):
            self.assertEqual(self.score(text, alter=alter), 0)

    def test_missing_metric_with_clean_exit(self):
        self.prepare("rl-value-discrete")

        def fill(rows, replacement=None, blank_seed=False):
            for row, score in zip(rows, (500, 250, -75)):
                for log in row["logs"]:
                    text = f"Eval episodic_return: {score}"
                    if log["seed"] == 456:
                        if blank_seed:
                            text = ""
                        elif row["label"] == "lunarlander-v2" and replacement is not None:
                            text = replacement
                    Path(log["log"]).write_text(text)

        full = self.score("", alter=fill)
        low = self.score("", alter=lambda rows: fill(rows, "Eval episodic_return: -200"))
        self.assertGreater(full, low)
        self.assertGreater(low, 0)
        for bad in ("", "Eval episodic_return: nan", "Eval episodic_return: malformed"):
            with self.subTest(bad=bad):
                self.assertEqual(self.score("", alter=lambda rows: fill(rows, bad)), 0)
        self.assertEqual(self.score("", alter=lambda rows: fill(rows, blank_seed=True)), 0)

        # A successful setup command need not produce a scored metric.
        self.config["test_cmds"].append({"label": "setup", "cmd": "scripts/setup.sh"})
        (self.root / "meta/config.json").write_text(json.dumps(self.config))
        self.assertEqual(self.score("", alter=fill), full)

    def test_every_seed_required(self):
        self.prepare("rl-offline-continuous")
        self.config["seeds"] = [42, 43]
        (self.root / "meta/config.json").write_text(json.dumps(self.config))
        text = "D4RL score: 95.000"
        self.assertGreater(self.score(text), 0)
        self.assertEqual(self.score(text, alter=lambda rows: rows[0]["logs"].pop()), 0)
        self.assertEqual(self.score(text, alter=lambda rows: rows[0]["logs"][1].update(rc=1)), 0)


if __name__ == "__main__":
    unittest.main()
