"""Task-specific output parser for nanoGPT LLM pretraining tasks.

Handles combined train+eval output from nanoGPT custom_pretrain.py:
- Training feedback: TRAIN_METRICS: step=N, train_loss=L, val_loss=V
- Final metric: TEST_METRICS: val_loss=X.XXXX
Metrics are keyed by model size label, e.g. val_loss_gpt-124m.
"""

import math
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from mlsbench.agent.parsers import OutputParser, ParseResult


class Parser(OutputParser):
    """Parser for nanoGPT LLM pretraining tasks."""

    def parse(self, cmd_label: str, raw_output: str) -> ParseResult:
        feedback_parts = []
        metrics: dict = {}

        train_feedback = self._parse_train_metrics(raw_output)
        if train_feedback:
            feedback_parts.append(train_feedback)

        eval_feedback, eval_metrics = self._parse_test_metrics(raw_output, cmd_label)
        if eval_feedback:
            feedback_parts.append(eval_feedback)
        metrics.update(eval_metrics)

        feedback = "\n".join(feedback_parts) if feedback_parts else raw_output
        return ParseResult(feedback=feedback, metrics=metrics)

    def _parse_train_metrics(self, output: str) -> str:
        lines = [l.strip() for l in output.splitlines() if l.strip().startswith("TRAIN_METRICS:")]
        if not lines:
            return ""
        return "Training metrics (last steps):\n" + "\n".join(lines[-5:])

    def _parse_test_metrics(self, output: str, cmd_label: str) -> tuple[str, dict]:
        metrics: dict = {}
        speed_lines = []

        for line in output.splitlines():
            if "TEST_METRICS:" not in line:
                continue
            if "mlp_speedup=" in line:
                speed_lines.append(line.strip())
            pairs = re.findall(r"(\w+)=([\d.]+(?:e[+-]?\d+)?|nan|inf|-inf)", line, re.IGNORECASE)
            for key, raw in pairs:
                if key == "mlp_speedup":
                    continue
                val = float(raw.lower())
                metric_key = f"{key}_{cmd_label}"
                metrics[metric_key] = val
        # The fixed benchmark emits one standalone result. Do not credit
        # duplicate reports, nonfinite values, or numeric prefixes of junk.
        if cmd_label == "gpt-345m" and len(speed_lines) == 1:
            match = re.fullmatch(
                r"TEST_METRICS:\s*mlp_speedup=(\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)",
                speed_lines[0],
            )
            if match and math.isfinite(float(match[1])):
                metrics[f"mlp_speedup_{cmd_label}"] = float(match[1])
        parts = [f"{k}={v:.4f}" for k, v in metrics.items()]
        feedback = f"Final metrics ({cmd_label}): " + ", ".join(parts) if parts else ""

        return feedback, metrics
