"""Tests for the test graphs in `protomol.examples`, against their golden JSON."""

from pathlib import Path

import pytest

import protomol as pm
from protomol import examples

_DATA = Path(__file__).parent / "data" / "examples"
_NAMES = ["species", "abstraction_ts", "stereoisomerization_ts"]


@pytest.mark.parametrize("name", _NAMES)
def test_matches_golden_json(name: str) -> None:
    """Each example's JSON matches its golden file (tests/data/examples/<name>.json)."""
    golden = (_DATA / f"{name}.json").read_text().rstrip("\n")
    assert pm.to_json(getattr(examples, name)()) == golden


@pytest.mark.parametrize("name", _NAMES)
def test_is_workflow_ready(name: str) -> None:
    """Every LS of each example is determined."""
    assert pm.is_determined(getattr(examples, name)())
