"""Task-specific output parser."""
import math
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from mlsbench.agent.parsers import OutputParser, ParseResult

class Parser(OutputParser):
    def parse(self, cmd_label: str, raw_output: str) -> ParseResult:
        feedback_parts = []
        metrics: dict = {}

        # Parse training metrics
        for line in raw_output.splitlines():
            if "TRAIN_METRICS" in line:
                feedback_parts.append(line.strip())

        env_name = cmd_label.replace("train_", "")
        score_key = f"{env_name}_normalized_score"
        for line in raw_output.splitlines():
            line = line.strip()
            if line.startswith("EVAL_METRICS "):
                feedback_parts.append(line)
                metrics.pop(score_key, None)
                match = re.search(r"\snormalized_score=(\S+)", line)
                if match:
                    try:
                        score = float(match.group(1))
                    except ValueError:
                        continue
                    if math.isfinite(score):
                        metrics[score_key] = score
            elif line.startswith("NFE_METRICS "):
                feedback_parts.append(line)
                steps_key = f"{env_name}_sampling_steps"
                metrics.pop(steps_key, None)
                match = re.fullmatch(r"NFE_METRICS\s+sampling_steps=([1-9]\d*)", line)
                if match:
                    metrics[steps_key] = int(match.group(1))

        feedback = "\n".join(feedback_parts[-10:]) if feedback_parts else raw_output
        return ParseResult(feedback=feedback, metrics=metrics)
