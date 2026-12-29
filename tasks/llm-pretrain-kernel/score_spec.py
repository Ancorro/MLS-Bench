"""Score spec for llm-pretrain-kernel.

Reference baseline: relu_sq_torch (seed=42)
  val_loss=2.2736, wikitext2_ppl=42.81, lambada_ppl=67.05,
  arc_easy=55.43, hellaswag=33.84
"""
import math
from pathlib import Path

from mlsbench.scoring.anchors import BaselineAnchors
from mlsbench.scoring.dsl import *


def speed_calibrated():
    # Use the scorer's actual selected rows. Agent runs, partial coverage and
    # failed benchmarks must never switch the objective or set the scale.
    anchors = BaselineAnchors(Path(__file__).resolve().parent)
    expected = {"baseline:relu_sq_torch", "baseline:triton_gelu",
                "baseline:triton_relu_sq_fused"}
    speed = anchors.get("mlp_speedup_gpt-345m")
    return (set(anchors.baseline_names()) == expected
            and speed is not None and len(speed.values) == len(expected)
            and all(math.isfinite(x) and x > 0 for x in speed.values)
            and speed.best > speed.worst)


term("val_loss",
    col("val_loss_gpt-345m").lower().id()
    .bounded_power(bound=0.0))

term("wikitext2_ppl",
    col("wikitext2_ppl_gpt-345m").lower().id()
    .bounded_power(bound=1.0))

term("lambada_ppl",
    col("lambada_ppl_gpt-345m").lower().id()
    .bounded_power(bound=1.0))

term("arc_easy",
    col("arc_easy_lm-eval-345m").higher().id()
    .bounded_power(bound=100.0))

term("hellaswag",
    col("hellaswag_lm-eval-345m").higher().id()
    .bounded_power(bound=100.0))

term("piqa",
    col("piqa_lm-eval-345m").higher().id()
    .bounded_power(bound=100.0))

term("winogrande",
    col("winogrande_lm-eval-345m").higher().id()
    .bounded_power(bound=100.0))

pretrain_terms = [
    ("val_loss", 2.0),
    ("wikitext2_ppl", 1.0),
    ("lambada_ppl", 1.0),
]
if speed_calibrated():
    term("mlp_speedup", col("mlp_speedup_gpt-345m").higher().log().sigmoid())
    pretrain_terms.append(("mlp_speedup", 1.0))

setting("gpt-345m", weighted_mean(*pretrain_terms))

setting("lm-eval-345m", weighted_mean(
    ("arc_easy", 1.0),
    ("hellaswag", 1.0),
    ("piqa", 1.0),
    ("winogrande", 1.0),
))

task(gmean("gpt-345m", "lm-eval-345m"))
