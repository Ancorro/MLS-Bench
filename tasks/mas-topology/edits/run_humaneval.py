"""HumanEval benchmark runner for the mas-topology task.

For each HumanEval problem (subset):
1. Format the prompt and call MacNet via run_with_topology.py
2. Find the generated module defining the requested function in WareHouse
3. Run unit tests with a timeout
4. Report pass/fail per problem and overall pass@1
"""
import argparse
import ast
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys


def load_problems(data_path, subset_step=5):
    """Load HumanEval problems from JSONL, taking every subset_step-th problem."""
    problems = []
    with open(data_path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i % subset_step == 0:
                problems.append(json.loads(line.strip()))
    return problems


def find_warehouse_dir(name):
    """Find the WareHouse directory for the given project name."""
    warehouse = "./WareHouse"
    if not os.path.exists(warehouse):
        return None
    # Exact match first
    exact = os.path.join(warehouse, name)
    if os.path.isdir(exact):
        return exact
    # Prefix match
    for d in sorted(os.listdir(warehouse)):
        if d.startswith(name):
            return os.path.join(warehouse, d)
    return None


def find_solution_module(warehouse_dir, entry_point):
    """Select one module before testing. Ignore nested functions and methods."""
    files = sorted((p for p in Path(warehouse_dir).glob("*.py") if p.is_file()),
                   key=lambda path: (path.name != "main.py", path.name))
    for path in files:
        try:
            tree = ast.parse(path.read_bytes(), filename=str(path))
        except (SyntaxError, UnicodeDecodeError, OSError):
            continue
        if any(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
               and node.name == entry_point for node in tree.body):
            return path

    # An alias or lambda may also export the requested callable. Never
    # concatenate unrelated files or retry a failing module.
    if files and (len(files) == 1 or files[0].name == "main.py"):
        return files[0]
    return None


# Keep the problem's check in a separate namespace. Import the complete
# solution (including decorators and helpers) without running its CLI.
_TEST_DRIVER = """
import json, os, runpy, sys
def evaluate():
    path, entry_point, test, done = json.load(sys.stdin)
    checks = {}
    exec(test, checks)
    sys.path.insert(0, os.path.dirname(path))
    solution = runpy.run_path(path)
    candidate = solution[entry_point]
    if not callable(candidate):
        raise TypeError("Entry point must be callable")
    checks["check"](candidate)
    print(done)

evaluate()
"""


def run_test(module_path, test, entry_point, timeout=10):
    """Run one isolated check. An early exit(0) is not a passing test."""
    done = secrets.token_hex(16)
    payload = json.dumps([os.path.abspath(module_path), entry_point, test, done])
    try:
        result = subprocess.run(
            [sys.executable, "-I", "-B", "-c", _TEST_DRIVER],
            input=payload.encode("utf-8"),
            capture_output=True,
            timeout=timeout,
        )
        return result.returncode == 0 and done.encode() in result.stdout
    except (OSError, subprocess.TimeoutExpired):
        return False


def run_macnet(task_prompt, name, node_num, timeout=300):
    """Call MacNet via run_with_topology.py subprocess.

    Returns True if MacNet completed successfully.
    """
    cmd = [
        sys.executable, "run_with_topology.py",
        "--task", task_prompt,
        "--name", name,
        "--node_num", str(node_num),
    ]
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            timeout=timeout,
            env={**os.environ, "NODE_NUM": str(node_num)},
        )
        if result.returncode != 0:
            stderr = result.stderr.decode("utf-8", errors="replace")[-500:]
            print(f"  MacNet failed (rc={result.returncode}): {stderr}", file=sys.stderr)
            return False
        return True
    except subprocess.TimeoutExpired:
        print(f"  MacNet timed out after {timeout}s", file=sys.stderr)
        return False
    except Exception as e:
        print(f"  MacNet error: {e}", file=sys.stderr)
        return False


def main():
    parser = argparse.ArgumentParser(description="Run HumanEval benchmark via MacNet")
    parser.add_argument("--node_num", type=int, default=4, help="Number of agent nodes")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--data_path", type=str,
                        default=os.environ.get("HUMANEVAL_PATH", "/root/HumanEval.jsonl"),
                        help="Path to HumanEval JSONL file (env: HUMANEVAL_PATH)")
    parser.add_argument("--subset_step", type=int, default=5,
                        help="Take every N-th problem (default 5 = 33 problems)")
    parser.add_argument("--timeout", type=int, default=10,
                        help="Timeout in seconds for each test execution")
    parser.add_argument("--macnet_timeout", type=int, default=300,
                        help="Timeout in seconds for each MacNet call")
    args = parser.parse_args()

    problems = load_problems(args.data_path, args.subset_step)
    print("HumanEval runs complete modules. Scores using historical function-only "
          "baselines are provisional until recalibration.")
    print(f"Loaded {len(problems)} HumanEval problems (every {args.subset_step}th)")
    print(f"Node count: {args.node_num}, Seed: {args.seed}")
    print("=" * 60)

    passed = 0
    total = len(problems)

    for idx, problem in enumerate(problems):
        task_id = problem["task_id"]  # e.g., "HumanEval/0"
        prompt = problem["prompt"]
        test = problem["test"]
        entry_point = problem["entry_point"]

        # Sanitize name for filesystem
        problem_num = task_id.split("/")[-1]
        project_name = f"HumanEval_{problem_num}_{args.seed}"

        print(f"\n[{idx+1}/{total}] {task_id}: {entry_point}")

        # Format task prompt for MacNet
        task_prompt = f"Implement the following Python function:\n\n{prompt}"

        # Run MacNet
        success = run_macnet(task_prompt, project_name, args.node_num,
                             timeout=args.macnet_timeout)

        if not success:
            print(f"PROBLEM {task_id}: FAIL (MacNet error)")
            continue

        # Find warehouse output
        warehouse_dir = find_warehouse_dir(project_name)
        if warehouse_dir is None:
            print(f"PROBLEM {task_id}: FAIL (no output directory)")
            continue

        module = find_solution_module(warehouse_dir, entry_point)
        test_passed = module is not None and run_test(
            module, test, entry_point, timeout=args.timeout
        )

        if test_passed:
            passed += 1
            print(f"PROBLEM {task_id}: PASS")
        else:
            print(f"PROBLEM {task_id}: FAIL")

    # Final metrics
    pass_at_1 = passed / total if total > 0 else 0.0
    print("\n" + "=" * 60)
    print(f"TEST_METRICS pass_at_1={pass_at_1:.4f} passed={passed} total={total}")


if __name__ == "__main__":
    main()
