"""The evaluate-change loop: ``uv run python -m loop`` from a clean ``main``.

A top-level package beside the Agent's: the Agent package never imports it, and
it uses only the standard library. ``run(world, limits)`` is the seam; the
world (:mod:`loop.world`) is its one port for every side effect except git.
"""

from loop.orchestration import Limits, PreflightError, RunResult, StopReason, run

__all__ = ["Limits", "PreflightError", "RunResult", "StopReason", "run"]
