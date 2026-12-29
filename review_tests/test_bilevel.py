"""Tiny synthetic hyper-cleaning regressions. No downloads or training."""
import contextlib
import io
from pathlib import Path
import runpy
import sys
import tempfile
import types
import unittest
from unittest import mock

import torch


TEMPLATE = (Path(__file__).resolve().parents[1] / "tasks/optimization-bilevel"
            / "edits/custom_template.py")


def load_driver():
    torchvision = types.ModuleType("torchvision")
    torchvision.datasets = None
    with mock.patch.dict(sys.modules, {"torchvision": torchvision, "hypergrad": None}), \
            mock.patch.object(sys, "path", sys.path.copy()):
        return runpy.run_path(str(TEMPLATE))["run_hyperclean"].__globals__


class HypercleanSelection(unittest.TestCase):
    def setUp(self):
        self.driver = load_driver()
        split = self.driver["HypercleanSplit"]
        train = split(torch.zeros(2, 784), torch.tensor([0, 1]), polluted=True, rho=0.5)
        train.clean[0] = 1
        self.val = split(torch.ones(1, 784), torch.tensor([1]))
        self.test = split(torch.zeros(1, 784), torch.tensor([0]))
        self.driver["load_hyperclean_splits"] = lambda *_: (train, self.val, self.test)
        self.driver["HYPERCLEAN_HPARAMS"] = {"outer_itr": 3, "eval_interval": 2}

    def run_case(self, update):
        events = []
        forward = self.driver["yforward"]

        def observed(params, data, net):
            if data is self.test.data:
                events.append("test")
            if data is self.val.data:
                events.append("validation")
            return forward(params, data, net)

        def algorithm(state, *_):
            events.append(state["step"])
            self.assertNotIn("test", state)
            self.assertIsNone(state["train"].clean)
            # Neither self-reported performance nor in-place edits may change selection.
            state["val_accuracy"] = 100.0 if state["step"] else 0.0
            state["val_loss"] = -state["step"]
            state["val"].clean_target.zero_()
            state["val"].data.zero_()
            with torch.no_grad():
                update(state)
            return state

        self.driver.update(algorithm=algorithm, yforward=observed)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()) as log:
            metrics = self.driver["run_hyperclean"](42, "linear", Path(tmp), "test", torch.device("cpu"))
        progress = [line for line in log.getvalue().splitlines() if line.startswith("TRAIN_METRICS")]
        self.assertEqual(len(progress), 2)
        for line in progress:
            self.assertNotRegex(line, "test_accuracy|f1_score|cleaner_")
        return events, metrics

    def test_model_and_cleaner_are_snapshotted_before_later_updates(self):
        def update(state):
            weight, bias = state["model"].parameters()
            weight.zero_()
            bias.zero_()
            # First checkpoint wins on validation but loses on test.
            bias[int(state["step"] == 0)] = 1
            state["x"].copy_(torch.tensor([1., -1.]) if state["step"] == 0 else torch.tensor([-1., 1.]))

        events, metrics = self.run_case(update)
        self.assertEqual(events, [0, "validation", 1, 2, "validation", "test"])
        self.assertEqual(metrics["best_step"], 0)
        self.assertEqual(metrics["val_accuracy"], 100)
        self.assertEqual(metrics["test_accuracy"], 0)
        self.assertEqual(metrics["f1_score"], 100)

    def test_later_checkpoint_can_replace_the_first(self):
        def update(state):
            weight, bias = state["model"].parameters()
            weight.zero_()
            bias.zero_()
            bias[int(state["step"] > 0)] = 1

        _, metrics = self.run_case(update)
        self.assertEqual(metrics["best_step"], 2)
        self.assertEqual(metrics["val_accuracy"], 100)
        self.assertEqual(metrics["test_accuracy"], 0)

    def test_history_and_outer_ties_ignore_test_and_cleaner(self):
        wrong = [torch.zeros(10, 784), torch.zeros(10)]
        winner = [wrong[0], torch.tensor([0., 1.] + [0.] * 8)]
        tied = [wrong[0].clone(), wrong[1]]
        tied[0][1, 0] = 1  # Also perfect on validation, better on test.

        def update(state):
            if state["step"] == 0:
                state["params_history"] = [wrong, winner, tied]
                state["x"].fill_(-1)
            else:
                winner[1].zero_()
                state["params_history"] = [tied]
                state["x"].copy_(torch.tensor([1., -1.]))

        events, metrics = self.run_case(update)
        self.assertEqual(events, [0, "validation", "validation", "validation", 1, 2, "validation", "test"])
        self.assertEqual(metrics["best_step"], 0)
        self.assertEqual(metrics["val_accuracy"], 100)
        self.assertEqual(metrics["test_accuracy"], 0)
        self.assertEqual(metrics["f1_score"], 0)

    def test_history_rejects_empty_or_wrong_shape(self):
        for history in ([], [[torch.zeros(10)]]):
            with self.subTest(history=history), self.assertRaises(ValueError):
                self.run_case(lambda state: state.update(params_history=history))

    def test_repeated_runs_report_all_selected_checkpoint_metrics(self):
        first = dict(test_accuracy=90., f1_score=70., cleaner_precision=.8, cleaner_recall=.6)
        second = dict(test_accuracy=80., f1_score=60., cleaner_precision=.6, cleaner_recall=.5)
        for records in ([first, first], [first, second]):
            with self.subTest(records=records):
                summary = self.driver["aggregate_metric_dicts"](records)
                for key in first:
                    expected = sum(record[key] for record in records) / len(records)
                    self.assertEqual(summary[key], expected)
                    self.assertEqual(summary[key + "_mean"], expected)


if __name__ == "__main__":
    unittest.main()
