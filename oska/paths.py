"""Where the external 3D dependencies live.

The reconstruction, segmentation and rendering stacks are not importable from the agent's own
environment: SAM 3D Objects pins numpy 1.26 and torch 2.5 (open3d), and `bpy` 4.3 is built for
Python 3.11. Every use is a subprocess against an interpreter named here. An interpreter is named
directly rather than through an activated environment, because non-interactive shells do not
activate one.

Every path is set by an environment variable of the same name:

- `SAM3D_REPO`: a checkout of SAM 3D Objects with its checkpoints under `checkpoints/hf/`
  (default: `third_party/sam-3d-objects` under the repository root);
- `SAM3D_PYTHON`: the interpreter of the environment that runs SAM 3D Objects and `bpy`;
- `SAM3_PYTHON`: the interpreter of the environment that runs SAM 3 through `transformers`.

Existence is checked at resolution time, and the error names the dependency, so a missing
environment is reported as such rather than as a missing file inside it.
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

_DEFAULTS = {
    "SAM3D_REPO": str(ROOT / "third_party" / "sam-3d-objects"),
    "SAM3D_PYTHON": None,
    "SAM3_PYTHON": None,
}


def path(name):
    """Resolve one dependency path. An environment variable of the same name wins."""
    if name not in _DEFAULTS:
        raise KeyError(f"{name} is not a known dependency path; known: {sorted(_DEFAULTS)}")
    value = os.environ.get(name) or _DEFAULTS[name]
    if value is None:
        raise FileNotFoundError(f"{name} is not set. Set the {name} environment variable (see README.md).")
    resolved = Path(value)
    if not resolved.exists():
        raise FileNotFoundError(
            f"{name} does not exist at {resolved}. Set the {name} environment variable to "
            f"where it lives on this machine."
        )
    return resolved
