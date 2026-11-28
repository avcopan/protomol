"""Tests for flexibility and the symmetry number (Phase 4, P83-P90).

Atom indices are those of `from_smiles`; a TS's are its reactants'.
"""

import pytest

import protomol as pm


@pytest.mark.parametrize(
    ("smiles", "rings"),
    [
        ("CC", []),
        ("C1CC1", [(0, 1, 2)]),
        ("C1CCCCC1", [(0, 1, 2, 3, 4, 5)]),
        ("C1CCC(C)C1", [(0, 1, 2, 3, 5)]),  # cycle order, not sorted atoms
        # naphthalene: two 6-rings sharing the C3-C8 fusion bond
        ("c1ccc2ccccc2c1", [(0, 1, 2, 3, 8, 9), (3, 4, 5, 6, 7, 8)]),
    ],
)
def test_rings(smiles: str, rings: list[tuple[int, ...]]) -> None:
    """A minimum cycle basis, each ring from its lowest atom, any graph type (P85)."""
    gra = pm.from_smiles(smiles)
    assert pm.rings(gra) == rings
    assert pm.rings(pm.without_stereo(gra)) == rings


def test_rings_of_a_cyclic_ts() -> None:
    """A TS's rings are its condensed graph's: a 1,4 H shift has a 5-ring."""
    (ts,) = pm.ts_graphs(pm.from_smiles("[CH2]CCO"), pm.from_smiles("CCC[O]"))
    (h,) = set(ts.breaking[0]) & set(ts.forming[0])  # the transferred H
    (ring,) = pm.rings(ts)
    assert len(ring) == 5
    assert h in ring
    assert pm.rings(pm.reactants(ts)) == []


def test_reacting_core() -> None:
    """The atoms CREST holds: the changing bonds' atoms, else the changing site's."""
    sn2, _ = pm.ts_graphs(pm.from_smiles("CBr.[I-]"), pm.from_smiles("CI.[Br-]"))
    assert pm.reacting_core(sn2) == frozenset({0, 1, 2})
    assert pm.reacting_core(pm.without_stereo(sn2)) == frozenset({0, 1, 2})
    rotation = pm.examples.stereoisomerization_ts()
    assert pm.reacting_core(rotation) == frozenset({1, 2})  # the twisting bond's ends
    assert pm.reacting_core(pm.examples.abstraction_ts()) == frozenset({0, 2, 3})
    with pytest.raises(TypeError, match="takes a reaction graph"):
        pm.reacting_core(pm.from_smiles("CC"))  # ty: ignore[invalid-argument-type]
