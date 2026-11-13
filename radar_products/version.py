"""Software version for the radar plotter (audit F-07).

Resolution order:
1. ``PLOTTER_VERSION`` environment variable -- baked into the Docker
   image at build time via the ``GIT_COMMIT`` build arg.
2. ``git describe`` when a ``.git`` checkout is available (manual renders).
3. ``FALLBACK_VERSION`` -- the commit this tree was cut from; update it on
   every release commit so a baked image always reports its own version.
"""

import os
import subprocess

FALLBACK_VERSION = "6077620"


def get_version():
    env = os.environ.get("PLOTTER_VERSION", "").strip()
    if env:
        return env
    try:
        out = subprocess.check_output(
            ["git", "describe", "--tags", "--dirty", "--always"],
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            text=True, stderr=subprocess.DEVNULL, timeout=5,
        ).strip()
        if out:
            return out
    except Exception:
        pass
    return FALLBACK_VERSION
