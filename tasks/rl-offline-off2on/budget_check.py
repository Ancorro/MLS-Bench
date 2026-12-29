"""Parameter budget check for rl-offline-off2on (standalone).

Run by tools.py before training: python /workspace/_task/budget_check.py
Imports each baseline, instantiates models, counts params, and
asserts the agent's model doesn't exceed 1.05x the largest baseline.
"""
import importlib.util
import json
import os
import sys
import tempfile

import torch

TASK_DIR = "/workspace/_task"
WORKSPACE_FILE = "/workspace/CORL/algorithms/finetune/custom_finetune.py"

# -- Env dimensions (no gym/d4rl needed) --
ENV_DIMS = {
    # env_label: (state_dim, action_dim, max_action)
    "pen-cloned-v1": (45, 24, 1.0),
    "hammer-cloned-v1": (46, 26, 1.0),
    "hammer-expert-v1": (46, 26, 1.0),
}
env_label = os.environ.get("ENV", "pen-cloned-v1")
state_dim, action_dim, max_action = ENV_DIMS.get(env_label, (45, 24, 1.0))


def load_module(path, name=None):
    name = name or f"_mod_{id(path)}"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def apply_ops(lines, ops, filename):
    result = list(lines)
    sorted_ops = sorted(
        [o for o in ops if o.get("file") == filename],
        key=lambda o: -o.get("start_line", o.get("after_line", 0)),
    )
    for op in sorted_ops:
        if op["op"] == "replace":
            s, e = op["start_line"] - 1, op["end_line"]
            result[s:e] = op["content"].splitlines()
        elif op["op"] == "insert":
            after = op["after_line"]
            result[after:after] = op["content"].splitlines()
        elif op["op"] == "delete":
            s, e = op["start_line"] - 1, op["end_line"]
            del result[s:e]
    return result


def count_params(module_path):
    """Import module, instantiate OfflineOnlineAlgorithm, return total trainable param count."""
    mod = load_module(module_path, f"_check_{id(module_path)}")
    algo = mod.OfflineOnlineAlgorithm(
        state_dim=state_dim,
        action_dim=action_dim,
        max_action=max_action,
        replay_buffer=None,
        device="cpu",
    )
    # Visit registered parameters first. A standalone view (even one at a
    # nonzero offset) must neither hide a whole matrix nor add a second charge.
    attrs = [getattr(algo, name, None) for name in dir(algo)]
    modules = [value for value in attrs if isinstance(value, torch.nn.Module)]
    if isinstance(algo, torch.nn.Module):
        modules.append(algo)
    params = {id(p): p for module in modules for p in module.parameters()}
    params.update((id(p), p) for p in attrs if isinstance(p, torch.nn.Parameter))
    tensors = [t for t in attrs if isinstance(t, torch.Tensor) and t.requires_grad]
    # A reshape can make _base point to an unexposed flat tensor. Count
    # the union of the actual storage locations, regardless of visit order.
    by_storage = {}
    for tensor in [*params.values(), *tensors]:
        if tensor.numel():
            key = (tensor.device, tensor.untyped_storage().data_ptr(), tensor.element_size())
            by_storage.setdefault(key, {})[id(tensor)] = tensor

    total = 0
    for views in by_storage.values():
        # Merge contiguous ranges without allocating a mask. This covers
        # most parameters, including tied weights and disjoint flat slices.
        ranges = []
        strided = []
        for tensor in views.values():
            start = tensor.storage_offset()
            if tensor.is_contiguous():
                ranges.append((start, start + tensor.numel()))
            else:
                strided.append(tensor)
        merged = []
        for start, end in sorted(ranges):
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end))
            else:
                merged.append((start, end))
        total += sum(end - start for start, end in merged)
        # Strided views can overlap partially or interleave. Ignore those
        # already covered, then mark only the elements of the remaining views.
        pending = []
        for tensor in strided:
            start = tensor.storage_offset()
            end = start + 1 + sum((n - 1) * s for n, s in zip(tensor.shape, tensor.stride()))
            if not any(lo <= start and end <= hi for lo, hi in merged):
                pending.append((start, end, tensor))
        if pending:
            lo = min(start for start, _, _ in pending)
            hi = max(end for _, end, _ in pending)
            used = torch.zeros(hi - lo, dtype=torch.bool, device="cpu")
            for start, _, tensor in pending:
                used.as_strided(tensor.shape, tensor.stride(), start - lo).fill_(True)
            for start, end in merged:
                if start < hi and end > lo:
                    used[max(start, lo) - lo:min(end, hi) - lo] = False
            total += int(used.count_nonzero())
    return total


# -- Get template content --
mid_edit = load_module(os.path.join(TASK_DIR, "edits", "mid_edit.py"), "_mid_edit")
config = json.loads(open(os.path.join(TASK_DIR, "config.json")).read())
editable_file = None
for f in config.get("files", []):
    if f.get("edit"):
        editable_file = f["filename"]
        break

template_content = None
for op in mid_edit.OPS:
    if op.get("op") == "create" and op.get("file") == editable_file:
        template_content = op["content"]
        break

assert template_content, f"No template found for {editable_file}"
template_lines = template_content.splitlines()

# -- Count params for each baseline --
baseline_params = {}
for bl_name, bl_cfg in config.get("baselines", {}).items():
    edit_path = os.path.join(TASK_DIR, bl_cfg["edit_ops"])
    if not os.path.exists(edit_path):
        continue
    bl_mod = load_module(edit_path, f"_bl_{bl_name}")
    ops = getattr(bl_mod, "OPS", [])
    modified_lines = apply_ops(template_lines, ops, editable_file)
    modified_code = "\n".join(modified_lines)

    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
        f.write(modified_code)
        tmp_path = f.name
    try:
        params = count_params(tmp_path)
        baseline_params[bl_name] = params
        print(f"  baseline {bl_name}: {params} params")
    except Exception as e:
        print(f"  baseline {bl_name}: ERROR ({e})")
    finally:
        os.unlink(tmp_path)

if not baseline_params:
    sys.exit("Cannot establish the parameter budget: no baseline could be evaluated.")

max_baseline = max(baseline_params.values())
max_name = max(baseline_params, key=baseline_params.get)
budget = int(max_baseline * 1.05)

# -- Count params for agent's version --
agent_params = count_params(WORKSPACE_FILE)
print(f"\n  agent model: {agent_params} params")
print(f"  budget: {budget} (1.05 x {max_name}={max_baseline})")
print(f"  env={env_label}, state_dim={state_dim}, action_dim={action_dim}")

if agent_params > budget:
    print(f"\nFAILED: {agent_params} > {budget}", file=sys.stderr)
    sys.exit(1)

print("\nPASSED")
