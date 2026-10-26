import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

CLEAN_PROVENANCE = {"git_commit": "abc", "git_dirty": False, "config_hash": "h1", "source_hash": "s1"}


@pytest.fixture(autouse=True)
def clean_provenance(monkeypatch):
    """Use so freeze/holdout tests do not depend on this checkout's git state; tests of the guard
    itself override robustness.provenance."""
    from vrp.analysis import robustness
    monkeypatch.setattr(robustness, "provenance", lambda: dict(CLEAN_PROVENANCE))


@pytest.fixture(autouse=True)
def stub_inputs_hash(monkeypatch):
    """Use so freeze/holdout tests never hash the real data/ directory; tests of inputs_hash itself
    call monkeypatch.undo() first."""
    from vrp.analysis import robustness
    monkeypatch.setattr(robustness, "inputs_hash", lambda *a, **k: "0" * 64)
