"""Offline regressions for loss functions. No data or training required."""
import ast
from pathlib import Path
import re
import runpy
import unittest

import torch
from torch import nn
from torch.utils.data import TensorDataset

TASKS = Path(__file__).resolve().parents[1] / "tasks"


def reference(task, name):
    """Load the actual baseline edit and model definitions without torchvision."""
    edits = TASKS / task / "edits"
    op, = runpy.run_path(str(edits / f"{name}.edit.py"))["OPS"]
    template = edits / "custom_template.py"
    lines = template.read_text(encoding="utf-8").splitlines(keepends=True)
    lines[op["start_line"] - 1:op["end_line"]] = [op["content"]]
    tree = ast.parse("".join(lines))
    tree.body = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))]
    scope = dict(torch=torch, nn=nn)
    exec(compile(tree, str(template), "exec"), scope)
    return scope


class GradientSurgery(unittest.TestCase):
    def test_only_backbone_gradients_are_projected(self):
        criterion = reference("cv-multitask-loss", "pcgrad")["MultiTaskLoss"]()
        for sign, expected in [(-1, [0.5, 1.5]), (1, [2.0, 1.0])]:
            with self.subTest(sign=sign):
                shared = nn.Parameter(torch.ones(2))
                fine = nn.Parameter(torch.tensor(2.0))
                coarse = nn.Parameter(torch.tensor(3.0))
                # The two backbone gradients are (1, 0) and (sign, 1).
                # Large head gradients would distort the projection norms.
                fine_loss = shared[0] + 20 * fine
                coarse_loss = sign * shared[0] + shared[1] + 100 * coarse
                total = criterion(fine_loss, coarse_loss, 0, 1)
                torch.testing.assert_close(total, fine_loss + coarse_loss)
                total.backward()
                torch.testing.assert_close(shared.grad, torch.tensor(expected))
                self.assertEqual(fine.grad.item(), 20)
                self.assertEqual(coarse.grad.item(), 100)

    def test_disjoint_heads(self):
        criterion = reference("cv-multitask-loss", "pcgrad")["MultiTaskLoss"]()
        a, b = nn.Parameter(torch.tensor(1.0)), nn.Parameter(torch.tensor(-3.0))
        criterion(a.square(), b.square(), 0, 1).backward()
        self.assertEqual(a.grad.item(), 2)
        self.assertEqual(b.grad.item(), -6)


class Regularization(unittest.TestCase):
    def test_all_and_only_convolution_weights(self):
        ref = reference("dl-regularization", "orthogonal_reg")
        # Meta tensors test the real architectures' gradient connectivity
        # without allocating the weights or computing large matrix products.
        for arch, n_convs, missed_by_legacy in (
            ("resnet56", 57, 2), ("vgg16bn", 13, 13), ("mobilenetv2", 52, 0),
        ):
            with self.subTest(arch=arch), torch.device("meta"):
                model = ref["build_model"](arch, 10 if arch == "mobilenetv2" else 100)
                weights = {m.weight for m in model.modules() if isinstance(m, nn.Conv2d)}
                self.assertEqual(len(weights), n_convs)
                legacy = {p for name, p in model.named_parameters()
                          if "conv" in name and "weight" in name and p.dim() == 4}
                self.assertEqual(len(weights - legacy), missed_by_legacy)
                penalty = ref["compute_regularization"](model, None, torch.empty(0), None, {})
                penalty.backward()
                self.assertEqual({p for p in model.parameters() if p.grad is not None}, weights)


class FederatedEvaluation(unittest.TestCase):
    def test_reject_legacy_sequence_logs_only(self):
        path = TASKS / "ml-federated-aggregation/parser.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        tree.body = [n for n in tree.body if isinstance(n, ast.ClassDef)]
        scope = dict(OutputParser=object, ParseResult=dict, re=re)
        exec(compile(tree, str(path), "exec"), scope)
        parse = scope["Parser"]().parse
        legacy = "TEST_METRICS test_accuracy=0.436 test_loss=0.0243 best_accuracy=0.436"
        self.assertEqual(parse("shakespeare", legacy)["metrics"], {})
        self.assertIn("test_loss_cifar10", parse("cifar10", legacy)["metrics"])
        current = "TEST_METRICS test_accuracy=0.45 test_loss=1.8 best_accuracy=0.46 loss_unit=per_target"
        self.assertEqual(parse("shakespeare", current)["metrics"]["test_loss_shakespeare"], 1.8)

    def test_mean_per_target_including_partial_batch(self):
        path = TASKS / "ml-federated-aggregation/edits/custom_template.py"
        evaluate = runpy.run_path(str(path))["evaluate_global_model"]
        for n_targets in (1, 80):
            with self.subTest(n_targets=n_targets):
                logits = torch.tensor([[2., -1.], [0., 1.], [3., -2.]])
                targets = torch.tensor([0, 1, 1])
                if n_targets > 1:
                    logits = logits[:, None, :].repeat(1, n_targets, 1)
                    targets = targets[:, None].repeat(1, n_targets)
                    targets[0, 0] = 1
                loss_fn = nn.CrossEntropyLoss()
                loss, accuracy = evaluate(nn.Identity(), TensorDataset(logits, targets),
                                          loss_fn, "cpu", batch_size=2)
                expected = loss_fn(logits.reshape(-1, 2), targets.flatten())
                self.assertAlmostEqual(loss, expected.item(), places=6)
                correct = (logits.argmax(-1) == targets).sum().item()
                self.assertEqual(accuracy, correct / targets.numel())


if __name__ == "__main__":
    unittest.main()
