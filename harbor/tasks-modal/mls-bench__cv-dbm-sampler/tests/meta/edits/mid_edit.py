from pathlib import Path
try:
    from .custom_template import _TEMPLATE
except ImportError:
    import sys
    sys.path.append(str(Path(__file__).parent))
    from custom_template import _TEMPLATE

_FILE = "dbim-codebase/ddbm/karras_diffusion.py"

OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 448,
        "end_line": 518,
        "content": _TEMPLATE,
    },
    # The package pre-edit installs the guarded denoiser at lines 275–288.
    # Use its counter for both the output filename and the parser. Keep the
    # protected signature and editable line numbers unchanged.
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 303,
        "end_line": 303,
        "content": "        _nfe_counter[0],\n",
    },
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 298,
        "end_line": 298,
        "content": '        print(f"ACTUAL_NFE: {_nfe_counter[0]} / EXPECTED_NFE: {_nfe_budget}")\n',
    },
]
