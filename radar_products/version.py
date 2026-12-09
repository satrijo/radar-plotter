"""Software version for the radar plotter (audit F-07).

Resolution order:
1. ``PLOTTER_VERSION`` environment variable -- baked into the Docker
   image at build time via the ``GIT_COMMIT`` build arg.
2. ``git describe`` when a ``.git`` checkout is available (manual renders).
3. ``FALLBACK_VERSION`` -- the commit this tree was cut from; update it on
   every release commit so a baked image always reports its own version.

A baked value of ``"unknown"`` is treated as unset: it is the Dockerfile
default when the image was built without ``--build-arg GIT_COMMIT``, and
must never reach a panel stamp or a manifest (9 Dec 2026: six panels
stamped "unknown" from image ``61bfddb`` for exactly this reason).
"""

import os
import subprocess

FALLBACK_VERSION = "c940f06"


def get_version():
    env = os.environ.get("PLOTTER_VERSION", "").strip()
    if env and env.lower() != "unknown":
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
