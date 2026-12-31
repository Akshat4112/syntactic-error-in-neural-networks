"""Compatibility entry point: legacy raw human-study evaluation is blocked."""
from .human_study import HUMAN_BLOCK


class evaluation:
    """Retained import surface, with fail-closed construction.

    The historical path read participant files and exported per-row results
    before confirming provenance. No file or model access occurs here.
    """

    def __init__(self, project_root=None):
        raise PermissionError(HUMAN_BLOCK)
