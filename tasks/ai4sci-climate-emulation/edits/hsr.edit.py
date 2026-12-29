"""Capacity-matched, fixed-loss control for the former ClimSim HSR baseline.

Retain both four-layer networks and average their predictions. Both networks
learn under the scaffold's mean squared error. The original HSR likelihood and
its historical results do not apply to this comparison.
"""

_FILE = "ClimSim/custom_emulator.py"

_CONTENT = """\
class _MLP(nn.Module):
    \"\"\"One MLP head: `layers` x (Linear -> LayerNorm -> Dropout -> ReLU) + Linear.\"\"\"
    def __init__(self, in_dim, out_dim, hidden=1024, layers=4, dropout=0.0):
        super().__init__()
        blocks = []
        prev = in_dim
        for _ in range(layers):
            blocks += [nn.Linear(prev, hidden), nn.LayerNorm(hidden), nn.Dropout(dropout), nn.ReLU()]
            prev = hidden
        blocks.append(nn.Linear(prev, out_dim))
        self.net = nn.Sequential(*blocks)

    def forward(self, x):
        return self.net(x)


class Custom(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.left = _MLP(input_dim, output_dim)
        self.right = _MLP(input_dim, output_dim)

    def forward(self, x):
        return 0.5 * (self.left(x) + self.right(x))
"""

OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 86,
        "end_line": 118,
        "content": _CONTENT,
    },
]
