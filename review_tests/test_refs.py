"""Offline reference regressions. Requires Bash, NumPy, NetworkX and PyTorch."""

import io
import json
import os
from pathlib import Path
import runpy
import shlex
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import warnings
import zipfile

import torch


ROOT = Path(__file__).resolve().parents[1]
DLM = ROOT / "tasks/dlm-dkv-policy"
GRAPH = ROOT / "tasks/graph-generation"


def references(task):
    """Apply each configured reference's real replacement to the fixed harness."""
    config = json.loads((task / "config.json").read_bytes())
    template = task / "edits/custom_template.py"
    for name, baseline in config["baselines"].items():
        op, = runpy.run_path(str(task / baseline["edit_ops"]))["OPS"]
        lines = template.read_text(encoding="utf-8").splitlines(keepends=True)
        lines[op["start_line"] - 1:op["end_line"]] = [op["content"]]
        scope = {"__file__": str(template)}
        with warnings.catch_warnings():
            exec(compile("".join(lines), str(template), "exec"), scope)
        yield name, types.SimpleNamespace(**scope)


class GraphPacking(unittest.TestCase):
    def test_configured_samplers(self):
        # Only nodes 1 and 4 are connected. The predicted mask also keeps
        # isolated node 3. The second graph has no active nodes.
        edges = torch.full((2, 5, 5), -100.)
        edges[0, 1, 4] = edges[0, 4, 1] = 100.
        nodes = torch.full((2, 5), -100.)
        nodes[0, [1, 3, 4]] = 100.
        for name, module in references(GRAPH):
            with self.subTest(name=name), patch.object(torch.optim, "Adam"):
                model = module.GraphGenerator(max_nodes=5, hidden_dim=8, n_layers=1,
                                              n_diffusion_steps=1, n_refine_steps=1)
                module._validated_graphs(*model.sample(2, "cpu"), 2, 5)
                if name == "graphvae":
                    model.decode = lambda z: edges
                    model.node_pred.forward = lambda z: nodes
                elif name == "gran":
                    model._forward = lambda adj: (edges, nodes)
                elif name == "digress":
                    model.denoiser.forward = lambda adj, t: (edges, nodes)
                else:
                    self.fail(f"Missing mask fixture for {name}")
                result = model.sample(2, "cpu")
                first, empty = module._validated_graphs(*result, 2, 5)
                n = 2 if name == "gran" else 3
                self.assertEqual(len(first), n)
                self.assertEqual(list(first.edges()), [(0, n - 1)])
                self.assertEqual(len(empty), 2)
                self.assertEqual(empty.number_of_edges(), 0)

    def test_distinct_outputs_for_shared_seed_directory(self):
        commands = json.loads((GRAPH / "config.json").read_bytes())["test_cmds"]
        with tempfile.TemporaryDirectory() as tmp, warnings.catch_warnings():
            save = runpy.run_path(str(GRAPH / "edits/custom_template.py"))["_save_samples"]
            for i, command in enumerate(commands, 2):
                save(tmp, command["label"], torch.zeros(1, i, i), torch.tensor([i]))
            for i, command in enumerate(commands, 2):
                path = Path(tmp, command["label"], "generated_graphs.pt")
                saved = torch.load(path, weights_only=True)
                self.assertEqual(saved["gen_counts"].tolist(), [i])
                self.assertEqual(saved["gen_adjs"].shape, (1, i, i))

    def test_invalid_samples(self):
        with warnings.catch_warnings():
            validate = runpy.run_path(str(GRAPH / "edits/custom_template.py"))["_validated_graphs"]
        valid = torch.tensor([[[0., 1, 0], [1, 0, 0], [0, 0, 0]]])
        for adj, n in [(valid.flip((1, 2)), 2), (valid, 2.5), (valid, 1), (valid, 4),
                       (valid.triu(), 2), (valid + torch.eye(3), 2), (valid / 2, 2)]:
            with self.subTest(n=n, adj=adj), self.assertRaises(ValueError):
                validate(adj, torch.tensor([n]), 1, 3)


class CachePolicy(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "dllm_cache").mkdir()
        self.enterContext(patch.object(sys, "path", sys.path.copy()))
        self.enterContext(patch.dict(os.environ, DLLM_CACHE_DIR=tmp.name))
        self.harness = runpy.run_path(str(DLM / "edits/custom_template.py"))

    def test_math_and_numeric_choices(self):
        score = self.harness["_score_prediction"]
        example = {"answer": r"\boxed{0} then \boxed{\frac{1}{\sqrt{2}}}"}
        self.assertEqual(score("math", r"\boxed{\frac{1}{\sqrt{2}}}", example), 1)
        self.assertEqual(score("math", r"\boxed{\frac{3}{\sqrt{2}}}", example), 0)
        self.assertEqual(score("math", "2", example), 0)
        rows = [{"choices": {"label": labels, "text": ["x", "y", "z"]},
                 "answerKey": key, "question": "?"}
                for labels, key in [(["3", "1", "2"], "1"), (["A", "B", "C"], "B")]]
        datasets = types.SimpleNamespace(load_dataset=lambda *a, **kw: rows)
        with patch.dict(sys.modules, datasets=datasets):
            numeric, letters = self.harness["_load_benchmark_examples"]("lm_eval")
        self.assertEqual(numeric["prompt"], letters["prompt"])
        self.assertEqual(score("lm_eval", "B", numeric), 1)
        self.assertEqual(score("lm_eval", "A", numeric), 0)

    def test_packaged_adapter_paths(self):
        policies = dict(references(DLM))
        self.assertEqual([name for name, h in policies.items()
                          if h._needs_active_query_model(h.DLMRefreshPolicy())], ["d2cache"])
        self.assertEqual([name for name, h in policies.items()
                          if h._needs_tracked_window_model(h.DLMRefreshPolicy())], ["elastic_cache"])
        for provider in ("docker", "daytona", "modal"):
            with self.subTest(provider=provider):
                self.check_provider(provider)

    def check_provider(self, provider):
        path = f"harbor/tasks-{provider}/mls-bench__dlm-dkv-policy/tests"
        ref = os.environ.get("MLS_TEST_REF", "HEAD")
        data = subprocess.check_output(
            ["git", "archive", "--format=zip", f"{ref}:{path}", "test.sh", "score_task.py",
             "meta/config.json", "meta/leaderboard.csv", "meta/package_envs.json", "meta/third_party"],
            cwd=os.environ.get("MLS_TEST_REPO", ROOT))
        root = self.root / provider
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            archive.extractall(root)
        self.assertIn("export MLSBENCH_VERIFIER_PYTHON=", (root / "test.sh").read_text())
        verifier = runpy.run_path(str(root / "score_task.py"))
        meta = root / "meta"
        staged = verifier["_build_eval_task_dir"](meta)
        self.addCleanup(shutil.rmtree, staged)
        for command in json.loads((meta / "config.json").read_bytes())["test_cmds"]:
            env = verifier["_eval_env"](task_meta=meta, workspace_root=root, out_dir=root,
                                        pkg_dir=root / command["package"], tc=command, seed=42, threads=1)
            # Capture the actual script's environment in place of launching an 8B model.
            script = (DLM / command["cmd"]).read_text()
            probe = (
                f"export MLSBENCH_TASK_DIR={shlex.quote(env['MLSBENCH_TASK_DIR'])}\n"
                f"export MLSBENCH_VERIFIER_PYTHON={shlex.quote(sys.executable)}\n"
                'python3() { printf "%s" "$MLSBENCH_TASK_DIR"; }\n' + script
            )
            result = subprocess.check_output(["bash", "-s"], input=probe.encode(), env=env).decode()
            self.assertEqual(result, "/workspace/_task")
        # Harbor links /workspace/_task to the staged copy in the verifier.
        with patch.dict(os.environ, MLSBENCH_TASK_DIR=str(staged)):
            task = self.harness["_task_dir"]()
            self.assertFalse((task / "config.json").exists())
            self.assertFalse((task / "leaderboard.csv").exists())
            for adapter in ("d2cache/src/models/llada", "elastic_cache/llada/model"):
                for file in ("modeling_llada.py", "configuration_llada.py"):
                    rel = Path("third_party/official_dlm_cache_baselines") / adapter / file
                    self.assertEqual((task / rel).read_bytes(), (DLM / rel).read_bytes())


if __name__ == "__main__":
    unittest.main()
