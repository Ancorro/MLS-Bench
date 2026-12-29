"""Exercise the fixed vector evaluation loops without MuJoCo or training."""
import ast
import json
from pathlib import Path
import runpy
from types import SimpleNamespace
import unittest

import numpy as np


TASKS = Path(__file__).resolve().parents[1] / "tasks"


class AutoReset:
    def __init__(self):
        self.steps = []
        self.seeds = []

    def seed(self, value):
        self.seeds.append(value)

    def reset(self):
        self.steps.append(0)

    def step(self, action):
        self.steps[-1] += 1
        t = self.steps[-1]
        if len(self.steps) == 1:
            # One early terminal, one exactly at the cap, one never done.
            rewards = [7 if t == 1 else 99, 4 if t == 1000 else 1, 2]
            done = [t == 1, t == 1000, False]
        else:
            # Explicit reset starts fresh episodes. Stop as soon as all finish.
            rewards = [-3 if t == 1 else np.nan, 1, 2]
            done = [t == 1, t == 2, t == 2]
        return None, np.array(rewards), np.array(done), {}


def evaluation_loop(path, baseline):
    """Apply the reference edits, then omit only model inference in each step."""
    lines = (path / "edits/custom_template.py").read_text(encoding="utf-8").splitlines(True)
    if "edit_ops" in baseline:
        for op in runpy.run_path(str(path / baseline["edit_ops"]))["OPS"]:
            if op["file"].endswith(".py"):
                lines[op["start_line"] - 1:op["end_line"]] = op["content"].splitlines(True)
    tree = ast.parse("".join(lines))
    episodes, = (n for n in ast.walk(tree) if isinstance(n, ast.For)
                 and ast.unparse(n.iter) == "range(args.num_episodes)")
    steps, = (n for n in episodes.body if isinstance(n, (ast.For, ast.While)))
    start = next(i for i, n in enumerate(steps.body) if isinstance(n, ast.Assign)
                 and ast.unparse(n.value).startswith("env_eval.step("))
    # Retain the sampler's actual action count and final rounding expression.
    counts = [n for n in steps.body[:start] if isinstance(n, ast.AugAssign)
              and ast.unparse(n.target) == "n_act_samples"]
    steps.body = counts + steps.body[start:]
    nfe = [n for n in ast.walk(tree) if isinstance(n, ast.Assign)
           and ast.unparse(n.targets[0]) == "measured_nfe"]
    return compile(ast.Module([episodes, *nfe], type_ignores=[]), str(path), "exec")


class VectorReturns(unittest.TestCase):
    def test_first_episode_per_slot(self):
        for task in ("guidance", "policy", "sampling-method"):
            path = TASKS / f"robo-diffusion-{task}"
            config = json.loads((path / "config.json").read_bytes())
            for name, baseline in config["baselines"].items():
                with self.subTest(task=task, baseline=name):
                    env = AutoReset()
                    scope = dict(np=np, args=SimpleNamespace(seed=42, num_envs=3, num_episodes=2),
                                 env_eval=env, episode_rewards=[], act=None, sampled_act=None,
                                 print=lambda *args: None, n_act_samples=0, _nfe_calls=[10021])
                    exec(evaluation_loop(path, baseline), scope)
                    self.assertEqual(env.steps, [1000, 2])
                    self.assertEqual(env.seeds, [42, 45])
                    np.testing.assert_array_equal(scope["episode_rewards"],
                                                  [[7, 1003, 2000], [-3, 2, 4]])
                    if task == "sampling-method":
                        self.assertEqual(scope["n_act_samples"], 1002)
                        self.assertEqual(scope["measured_nfe"], 11)  # ceil(10021 / 1002)


if __name__ == "__main__":
    unittest.main()
