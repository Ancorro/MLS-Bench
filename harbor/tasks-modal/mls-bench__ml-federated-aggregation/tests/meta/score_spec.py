"""Score spec for ml-federated-aggregation."""
import warnings

from mlsbench.scoring.dsl import *

# Every old test sequence had exactly 80 targets. The old evaluator
# weighted each mean by sequences, then divided by characters. Convert
# the rounded historical losses once in leaderboard.csv to keep the
# continuous scorer in per-character units (rounding uncertainty 0.004):
# FedAvg 0.0243 * 80, FedProx 0.0245 * 80, SCAFFOLD 0.0244 * 80.
# These provisional anchors still reflect the old partition. Replace
# all Shakespeare cells in place with seed-42 measurements on the held-out
# tail, set is_final=true, and remove this warning. New losses need no scaling.
warnings.warn(
    "Provisional Shakespeare calibration uses historical accuracy and "
    "unit-converted loss. Rerun FedAvg, FedProx and SCAFFOLD on the held-out "
    "tail before comparing scores.",
    RuntimeWarning,
)

# Score accuracy after the final round only. best_accuracy uses checkpoint
# selection on the test set and would double count final accuracy on some runs.

term("test_accuracy_cifar10",
    col("test_accuracy_cifar10").higher().id()
    .bounded_power(bound=1.0))

term("test_loss_cifar10",
    col("test_loss_cifar10").lower().id()
    .bounded_power(bound=0.0))

term("test_accuracy_shakespeare",
    col("test_accuracy_shakespeare").higher().id()
    .bounded_power(bound=1.0))

term("test_loss_shakespeare",
    col("test_loss_shakespeare").lower().id()
    .bounded_power(bound=0.0))

term("test_accuracy_femnist",
    col("test_accuracy_femnist").higher().id()
    .bounded_power(bound=1.0))

term("test_loss_femnist",
    col("test_loss_femnist").lower().id()
    .bounded_power(bound=0.0))

setting("cifar10", weighted_mean(
    ("test_accuracy_cifar10", 1.0),
    ("test_loss_cifar10", 1.0),
))
setting("shakespeare", weighted_mean(
    ("test_accuracy_shakespeare", 1.0),
    ("test_loss_shakespeare", 1.0),
))
setting("femnist", weighted_mean(
    ("test_accuracy_femnist", 1.0),
    ("test_loss_femnist", 1.0),
))

task(gmean("cifar10", "shakespeare", "femnist"))
