"""PCGrad baseline (Yu et al., NeurIPS 2020).

Projects conflicting task gradients to reduce interference between tasks.
When two task gradients conflict (negative cosine similarity), each is
projected onto the normal plane of the other.

Adapted to the MultiTaskLoss interface: uses torch.autograd.grad to compute
per-task gradients inside forward, performs conflict resolution, and returns
a surrogate whose backward pass applies the corrected gradients.

Reference: Yu et al., "Gradient Surgery for Multi-Task Learning"
(NeurIPS 2020)

Ops ordered bottom-to-top for line stability.
"""

_FILE = "pytorch-vision/custom_mtl.py"

_CONTENT = """\
class MultiTaskLoss(nn.Module):
    \"\"\"PCGrad: Gradient Surgery for Multi-Task Learning (Yu et al., 2020).

    Projects conflicting task gradients onto the normal plane of the
    other when their cosine similarity is negative, reducing gradient
    interference between tasks.
    \"\"\"

    def __init__(self, num_tasks=2):
        super().__init__()

    @staticmethod
    def _parameters_for(loss):
        # Follow both loss graphs. Hold nodes themselves so Python cannot
        # reuse their object ids while we traverse skip connections.
        params, seen = [], set()
        pending = [loss.grad_fn]
        while pending:
            node = pending.pop()
            if node is None or node in seen:
                continue
            seen.add(node)
            param = getattr(node, "variable", None)
            if param is not None and param.requires_grad:
                params.append(param)
            pending.extend(child for child, _ in node.next_functions)
        return params

    def forward(self, fine_loss, coarse_loss, epoch, total_epochs):
        total = fine_loss + coarse_loss
        params = self._parameters_for(total)
        if not params:
            return total

        fine = torch.autograd.grad(fine_loss, params, retain_graph=True, allow_unused=True)
        coarse = torch.autograd.grad(coarse_loss, params, allow_unused=True)

        # A missing gradient means this parameter is specific to one head.
        # Its magnitude must not affect the direction of the shared update.
        shared = []
        surrogate = total.new_zeros(())
        for p, a, b in zip(params, fine, coarse):
            if a is not None and b is not None:
                shared.append((p, a, b))
            elif a is not None or b is not None:
                surrogate = surrogate + (p * (a if a is not None else b)).sum()

        if shared:
            g0 = torch.cat([a.flatten() for _, a, _ in shared])
            g1 = torch.cat([b.flatten() for _, _, b in shared])
            dot = torch.dot(g0, g1)
            if dot < 0:
                # Both projections use the original gradients.
                g0_proj = g0 - (dot / (torch.dot(g1, g1) + 1e-12)) * g1
                g1_proj = g1 - (dot / (torch.dot(g0, g0) + 1e-12)) * g0
                g0, g1 = g0_proj, g1_proj

            offset = 0
            combined = g0 + g1
            for p, _, _ in shared:
                chunk = combined[offset:offset + p.numel()].view_as(p)
                surrogate = surrogate + (p * chunk).sum()
                offset += p.numel()

        # Log the actual sum of losses while differentiating the surrogate.
        return total.detach() + (surrogate - surrogate.detach())
"""

OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 195,
        "end_line": 216,
        "content": _CONTENT,
    },
]
