"""The TS test fixture: saddle points from the RGD1 import (`data/ts_points.json`).

Each point is in the TS's atom order: its reaction graph without parities and its
geometry. The `why` of each point says which rule it tests.
"""

import json
from functools import cache
from pathlib import Path

import autogeom as ag
import pytest

import protomol as pm

_PATH = Path(__file__).parent / "data" / "ts_points.json"


@cache
def _points() -> dict[str, dict]:
    return {p["name"]: p for p in json.loads(_PATH.read_text())}


FIXTURE_NAMES = tuple(_points())
# The fixture's points for a sweep: the commit hook runs MR_3080_0, CI all of them
FIXTURE_PARAMS = [
    pytest.param(name, marks=[] if name == "MR_3080_0" else [pytest.mark.slow])
    for name in FIXTURE_NAMES
]


def ts_graph(name: str) -> pm.ReactionGraph:
    """The reaction graph of a fixture point, without parities."""
    graph = pm.from_json(json.dumps(_points()[name]["graph"]))
    assert isinstance(graph, pm.ReactionGraph)
    return graph


def ts_geometry(name: str) -> ag.Geometry:
    """The TS geometry of a fixture point (Å), atom i on atom i of its graph."""
    point = _points()[name]
    graph = ts_graph(name)
    return ag.Geometry(
        symbols=point["symbols"],
        coordinates=point["coordinates"],
        charge=graph.charge,
        spin=graph.spin,
    )
