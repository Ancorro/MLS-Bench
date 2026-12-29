"""Task-specific output parser for LLM post-training quantization task.

Handles output from custom_ptq.py:
- Training feedback: TRAIN_METRICS: fp16_perplexity=P, quant_time=T, total_quant_error=E
- Final metric: TEST_METRICS: wikitext2_ppl=P, fp16_ppl=P, degradation=D, quant_time=T

Primary metric: wikitext2_ppl (lower is better)
"""

import math
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from mlsbench.agent.parsers import OutputParser, ParseResult


class Parser(OutputParser):
    """Parser for LLM PTQ task."""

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
        lines = [l.strip() for l in output.splitlines()
                 if l.strip().startswith("TRAIN_METRICS:")]
        if not lines:
            return ""
        return "Training metrics:\n" + "\n".join(lines[-5:])

    def _parse_test_metrics(self, output: str, cmd_label: str) -> tuple[str, dict]:
        lines = [line.strip() for line in output.splitlines()
                 if line.strip().startswith("TEST_METRICS:")]
        if len(lines) != 1:
            return "Expected one final quantization result.", {}

        fields = {}
        for token in lines[0].split()[1:]:
            key, sep, value = token.rstrip(",").partition("=")
            if not sep or key in fields or not re.fullmatch(
                r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", value
            ):
                return "Malformed quantization result.", {}
            fields[key] = float(value)
        if not all(math.isfinite(v) for v in fields.values()):
            return "Nonfinite quantization result.", {}
        if any(fields.get(key, 0) < 1 for key in ("wikitext2_ppl", "fp16_ppl")):
            return "Both perplexities must be at least one.", {}
        if "degradation" not in fields or fields.get("quant_time", 0) < 0:
            return "Missing degradation or invalid quantization time.", {}

        # Degradation is a signed difference. A lower perplexity is valid.
        metrics = {f"{key}_{cmd_label}": val for key, val in fields.items()}
        parts = [f"{key}={val:.4f}" for key, val in metrics.items()]
        return f"Final metrics ({cmd_label}): " + ", ".join(parts), metrics
