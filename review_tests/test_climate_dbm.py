"""Offline regression checks for the fixed climate objective and five-call sampler."""

import ast
import csv
import json
import os
from pathlib import Path
import runpy
import subprocess
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
CLIMATE = ROOT / "tasks/ai4sci-climate-emulation"
DBM = ROOT / "tasks/cv-dbm-sampler"


def baselines(task):
    return json.loads((task / "config.json").read_bytes())["baselines"]


def edit_content(path):
    op, = runpy.run_path(str(path))["OPS"]
    return op["content"]


def models(task, filename):
    with (task / filename).open(encoding="utf-8", newline="") as file:
        return {row["model"] for row in csv.DictReader(file)}


class Climate(unittest.TestCase):
    def test_imports_capacity_and_anchors(self):
        template = (CLIMATE / "edits/custom_template.py").read_text(encoding="utf-8")
        original = torch.nn.MSELoss
        counts = {}
        for name, config in baselines(CLIMATE).items():
            with self.subTest(model=name):
                op, = runpy.run_path(str(CLIMATE / config["edit_ops"]))["OPS"]
                lines = template.splitlines()
                lines[op["start_line"] - 1:op["end_line"]] = op["content"].splitlines()
                ns = {"__name__": "budget_check"}
                exec("\n".join(lines), ns)
                # Shape-only tensors avoid allocating the reference networks.
                with torch.device("meta"):
                    net = ns["Custom"](556, 368)
                    counts[name] = sum(p.numel() for p in net.parameters())
                    self.assertEqual(net(torch.empty(1, 556)).shape, (1, 368))
                self.assertIs(torch.nn.MSELoss, original)

        self.assertEqual(counts["dual_mlp"], 8_209_120)  # original two HSR networks
        self.assertEqual(max(counts.values()), 14_062_636)
        self.assertEqual(models(CLIMATE, "leaderboard.csv"), {"baseline:cnn", "baseline:ed"})
        self.assertEqual(models(CLIMATE, "excluded_references.csv"), {"baseline:hsr", "baseline:unet"})

    def test_train_and_validation_loss_ignore_a_replaced_module(self):
        template = CLIMATE / "edits/custom_template.py"
        tree = ast.parse(template.read_bytes())
        main = next(n for n in tree.body if getattr(n, "name", None) == "_main")
        # Evaluate just the actual loss statements, without loading data or training.
        assignments = [n for n in ast.walk(main)
                       if (isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "loss")
                       or (isinstance(n, ast.AugAssign) and ast.unparse(n.target) == "val_loss")]
        ns = runpy.run_path(str(template))
        ns.update(predictions=torch.tensor([1., 4.]), targets=torch.tensor([0., 1.]), val_loss=0.)
        with patch.object(torch.nn, "MSELoss", side_effect=AssertionError("rebound loss")):
            exec(compile(ast.Module(assignments, []), str(template), "exec"), ns)
        self.assertEqual(ns["loss"].item(), 5.)
        self.assertEqual(ns["val_loss"], 5.)


class Sampler(unittest.TestCase):
    def test_call_limit(self):
        # Use the real guarded wrapper and time grid, with scalar data and a fake denoiser.
        path = ("harbor/tasks-docker/mls-bench__cv-dbm-sampler/tests/meta/pristine/"
                "dbim-codebase/ddbm/karras_diffusion.py")
        ref = os.environ.get("MLS_TEST_REF", "HEAD")
        source = subprocess.check_output(["git", "show", f"{ref}:{path}"],
                                         cwd=os.environ.get("MLS_TEST_REPO", ROOT))
        tree = ast.parse(source)
        keep = {"karras_sample", "get_sigmas_uniform", "NoiseSchedule", "VPNoiseSchedule",
                "I2SBNoiseSchedule", "ddbm_simulate", "get_d"}
        tree.body = [n for n in tree.body if getattr(n, "name", None) in keep]
        ns = dict(torch=torch, np=np, dist=SimpleNamespace(get_rank=lambda: 1),
                  tqdm=lambda x, **kw: x, append_dims=lambda x, ndim: x,
                  BatchedSeedGenerator=lambda seed: SimpleNamespace(randn_like=torch.zeros_like),
                  sample_heun=None, sample_ground_truth=None, sample_dbim_high_order=None)
        exec(compile(tree, path, "exec"), ns)
        x = torch.zeros(1)
        denoise = Mock(return_value=(None, x, None))
        diffusion = SimpleNamespace(t_min=0.01, t_max=1., noise_schedule=ns["VPNoiseSchedule"](),
                                    bridge_sample=lambda *args: x, denoise=denoise)

        def sample():
            # Pinned sample.sh translates a DBIM budget of 5 to four steps.
            return ns["karras_sample"](diffusion, None, x, None, steps=4, sampler="dbim",
                                       device="cpu", model_kwargs={})

        template = runpy.run_path(str(DBM / "edits/custom_template.py"))["_TEMPLATE"]
        self.assertIn("actual number of denoiser calls", template)
        self.assertNotIn("nfe = len(ts) - 1", template)
        self.assertEqual(set(baselines(DBM)), {"dbim", "dbim_high_order", "ecsi"})
        for name, config in baselines(DBM).items():
            with self.subTest(model=name):
                body = edit_content(DBM / config["edit_ops"])
                self.assertEqual(body.splitlines()[:11], template.splitlines()[:11])
                exec(body, ns)
                denoise.reset_mock()
                result = sample()
                self.assertEqual(denoise.call_count, 5)
                self.assertEqual(result[2], denoise.call_count)

                reference = ns["sample_dbim"]

                def underreport(*args, **kwargs):
                    result = list(reference(*args, **kwargs))
                    self.assertEqual(result[2], 5)
                    result[2] = 4
                    return tuple(result)

                ns["sample_dbim"] = underreport
                denoise.reset_mock()
                with patch.object(ns["dist"], "get_rank", return_value=0), patch("builtins.print") as log:
                    result = sample()
                self.assertEqual(denoise.call_count, 5)
                self.assertEqual(result[2], denoise.call_count)
                log.assert_any_call("ACTUAL_NFE: 5 / EXPECTED_NFE: 5")

        def short_sampler(denoiser, diffusion, x, ts, **kwargs):
            prediction = denoiser(x, ts[0])
            return prediction, [], 5, [], ts, None

        ns["sample_dbim"] = short_sampler
        denoise.reset_mock()
        self.assertEqual(sample()[2], 1)
        self.assertEqual(denoise.call_count, 1)

        # The historical reference is separate. Even its own edit cannot get a sixth call.
        self.assertNotIn("baseline:ddbm", models(DBM, "leaderboard.csv"))
        self.assertEqual(models(DBM, "excluded_references.csv"), {"baseline:ddbm"})
        exec(edit_content(DBM / "edits/ddbm_edit.py"), ns)
        denoise.reset_mock()
        with self.assertRaisesRegex(RuntimeError, "NFE_BUDGET_EXCEEDED: used 6"):
            sample()
        self.assertEqual(denoise.call_count, 5)


if __name__ == "__main__":
    unittest.main()
