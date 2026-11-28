"""Tests for flexibility and the symmetry number (Phase 4, P83-P90).

Atom indices are those of `from_smiles`; a TS's are its reactants'.
"""

import itertools

import pytest
from pydantic import ValidationError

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


@pytest.mark.parametrize(
    ("smiles", "rotors"),
    [
        ("CC", [((0, 1), (5, 6, 7))]),
        ("CO", [((0, 1), (5,))]),  # the OH's H turns
        ("Cc1ccccc1", [((1, 0), (7, 8, 9))]),  # the CH3 is the smaller side
        ("CC#CC", [((0, 3), (7, 8, 9))]),  # one axis across the linear chain
        ("C", []),
        ("C=C", []),  # a PlanarBond holds it
        ("c1ccccc1", []),
        ("C1CCCCC1", []),  # ring bonds: rigid
        ("C=C=C", []),  # the chain AtropBond holds the chain
        ("C#C", []),  # no neighbour beyond the chain's ends
        # examples.species(): 2 CH3, the OH, and C1-C3 (7 atoms a side: C3's turns)
        (
            "C[C@@H](O)/C=C/C",
            [
                ((1, 0), (6, 7, 8)),
                ((1, 2), (10,)),
                ((1, 3), (4, 5, 11, 12, 13, 14, 15)),
                ((4, 5), (13, 14, 15)),
            ],
        ),
    ],
)
def test_rotors(
    smiles: str, rotors: list[tuple[tuple[int, int], tuple[int, ...]]]
) -> None:
    """A bond with no bond LS, in no ring, with no linear end (P86)."""
    expected = [pm.Rotor(axis=axis, top=top) for axis, top in rotors]
    assert pm.rotors(pm.from_smiles(smiles)) == expected


def test_rotors_held_by_an_atrop_bond() -> None:
    """An AtropBond on a single bond holds its torsion (P9): butadiene's C1-C2."""
    gra = pm.from_smiles("C=CC=C")
    assert [r.axis for r in pm.rotors(gra)] == [(1, 2)]
    held = pm.with_stereo(gra, pm.AtropBond(atoms=(0, 6, 1, 2, 3, 7), parity=1))
    assert pm.rotors(held) == []


def test_rotors_at_a_ts() -> None:
    """The CH3 next to the core, and one C···O torsion through the transferred H."""
    ts = pm.examples.abstraction_ts()
    assert pm.rotors(ts) == [
        pm.Rotor(axis=(0, 1), top=(6, 7, 8)),
        pm.Rotor(axis=(0, 2), top=(9,)),
    ]
    assert pm.rotors(pm.low_t(ts)) == pm.rotors(ts)  # the ts slots don't matter
    (bare,) = pm.ts_graphs(pm.from_smiles("CC.[OH]"), pm.from_smiles("C[CH2].O"))
    assert pm.rotors(bare) == pm.rotors(ts)
    # the rotation's twisting bond is held at the TS (its AtropBond); the CH3 turns
    rotation = pm.examples.stereoisomerization_ts()
    assert pm.rotors(rotation) == [pm.Rotor(axis=(2, 3), top=(8, 9, 10))]


def test_rotors_cyclic_ts() -> None:
    """A ring of the condensed graph is rigid: the 1,4 H shift's ring bonds turn not."""
    (ts,) = pm.ts_graphs(pm.from_smiles("[CH2]CCO"), pm.from_smiles("CCC[O]"))
    (ring,) = pm.rings(ts)
    ring_bonds = {frozenset(p) for p in itertools.pairwise((*ring, ring[0]))}
    assert all(frozenset(r.axis) not in ring_bonds for r in pm.rotors(ts))


def test_rotors_take_stereo_graphs_only() -> None:
    """A plain graph gets its sites from a scheme first (P83)."""
    gra = pm.without_stereo(pm.from_smiles("CC"))
    with pytest.raises(TypeError, match=r"rotors\(low_t\(g\)\)"):
        pm.rotors(gra)  # ty: ignore[invalid-argument-type]
    assert pm.rotors(pm.low_t(gra)) == [pm.Rotor(axis=(0, 1), top=(5, 6, 7))]


def test_rotor_model() -> None:
    """A frozen model with sorted tops, round-tripping through JSON (P63)."""
    rotor = pm.Rotor(axis=(0, 1), top=(7, 5, 6))
    assert rotor.top == (5, 6, 7)
    assert pm.Rotor.model_validate_json(rotor.model_dump_json()) == rotor
    with pytest.raises(ValidationError):
        pm.Rotor(axis=(0, 1), top=(5,), symmetry=3)  # ty: ignore[unknown-argument]


@pytest.mark.parametrize(
    ("smiles", "centers"),
    [
        ("N", []),  # low-T NH3: its Tetrahedral holds it (P9)
        ("[CH3]", [0]),
        ("[CH2]C", [0]),  # the radical C, not the CH3
        ("C[NH]C", []),  # an aminyl N has two neighbours
        ("C=C", []),
        ("C", []),
        ("[CH2+]C", []),  # a carbocation: no lone pair, no radical
        ("C=C[CH2]", []),  # allyl: the radical C is a planar bond's end
    ],
)
def test_umbrellas(smiles: str, centers: list[int]) -> None:
    """Three-neighbour lone-pair N, P, As and radical C left flexible (P87)."""
    assert [u.center for u in pm.umbrellas(pm.from_smiles(smiles))] == centers


def test_umbrella_high_t_amine() -> None:
    """With NH3's Tetrahedral removed (high-T), its inversion is an umbrella."""
    nh3 = pm.remove_stereo(pm.from_smiles("N"), 0)
    assert pm.umbrellas(nh3) == [pm.Umbrella(center=0, neighbors=(1, 2, 3))]
    pn = pm.remove_stereo(pm.from_smiles("CP(C)C"), 1)
    assert [u.center for u in pm.umbrellas(pn)] == [1]


def test_umbrellas_at_a_ts() -> None:
    """The condensed graph's neighbours count: the abstracting C has four."""
    assert pm.umbrellas(pm.examples.abstraction_ts()) == []
    with pytest.raises(TypeError, match=r"umbrellas\(low_t\(g\)\)"):
        pm.umbrellas(pm.without_stereo(pm.from_smiles("[CH3]")))  # ty: ignore[invalid-argument-type]


def test_umbrella_model() -> None:
    """A frozen model with sorted neighbours, round-tripping through JSON (P63)."""
    umbrella = pm.Umbrella(center=0, neighbors=(3, 1, 2))
    assert umbrella.neighbors == (1, 2, 3)
    assert pm.Umbrella.model_validate_json(umbrella.model_dump_json()) == umbrella


@pytest.mark.parametrize(
    ("smiles", "sigma"),
    [
        ("C", 12),
        ("CC", 18),  # 6 external x 3 rotor
        ("N", 3),  # low-T: pyramidal
        ("c1ccccc1", 12),  # fully held ring
        ("C1CC1", 6),  # a 3-ring passes
        ("C=C", 4),
        ("C=C=C", 4),  # D2d: the chain AtropBond counts (P89)
        ("C=C=C=C", 4),  # D2h: the chain PlanarBond
        ("CC#CC", 18),
        ("[CH3]", 6),  # its umbrella counts the inversion (P87)
        ("OO", 2),
    ],
)
def test_symmetry_number(smiles: str, sigma: int) -> None:
    """The stereo-preserving automorphisms, chain LS included (P89)."""
    assert pm.symmetry_number(pm.from_smiles(smiles)) == sigma


def test_symmetry_number_high_t_nh3() -> None:
    """Without its Tetrahedral, NH3 counts its inversion: 6."""
    assert pm.symmetry_number(pm.remove_stereo(pm.from_smiles("N"), 0)) == 6


@pytest.mark.filterwarnings("ignore::UserWarning")  # deduplicate drops chain LS
def test_symmetry_number_stereoisomers() -> None:
    """An undetermined LS raises; the meso form and the dl pair differ (P89)."""
    gra = pm.from_smiles("CC(O)C(O)C")
    with pytest.raises(pm.GraphError, match="stereoisomers"):
        pm.symmetry_number(gra)
    assert sorted(pm.symmetry_number(g) for g in pm.stereoisomers(gra)) == [9, 18, 18]
    # 2,3-pentadiene: a chiral allene axis (C2), with two CH3 rotors
    assert {
        pm.symmetry_number(g) for g in pm.stereoisomers(pm.from_smiles("CC=C=CC"))
    } == {18}


@pytest.mark.parametrize("smiles", ["C1CCC1", "C1CCCCC1", "C1=CCC1"])
def test_symmetry_number_refuses_flexible_rings(smiles: str) -> None:
    """A ring of 4 or more atoms with a bond no LS holds is refused (P90)."""
    with pytest.raises(pm.GraphError, match="open question 25"):
        pm.symmetry_number(pm.from_smiles(smiles))


def test_symmetry_number_at_a_ts() -> None:
    """A TS's automorphisms keep its change slots too.

    The abstraction TS has only its CH3 rotor (3): swapping C0's two H inverts the
    centre's determined slots, a reflection. The twisted TS of the rotation is chiral,
    with its CH3 rotor (3).
    """
    assert pm.symmetry_number(pm.examples.abstraction_ts()) == 3
    assert pm.symmetry_number(pm.examples.stereoisomerization_ts()) == 3
    with pytest.raises(TypeError, match=r"symmetry_number\(low_t\(g\)\)"):
        pm.symmetry_number(pm.without_stereo(pm.from_smiles("C")))  # ty: ignore[invalid-argument-type]
