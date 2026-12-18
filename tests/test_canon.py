"""Tests for canonical_form and canonical_json.

The back-end's numbering doesn't see a chain LS (allenes, cumulenes); protomol breaks
the tie (P92).
"""

import random
from typing import Any, Literal, cast

import pytest

import protomol as pm

from .test_compare import CHAIN_PARAMS, _mirror_ts, chain_configurations

# A union: canonical_form, canonical_json and relabel take one (P59)
type Graph = pm.AnyGraph


def _but2ene_rotation_ts(parity: Literal[1, -1]) -> pm.StereoReactionGraph:
    """(Z) → (E) but-2-ene through a twisted TS: an axis whose ends swap by symmetry."""
    g = pm.reaction_graph(pm.from_smiles(r"C/C=C\C"), pm.from_smiles(r"C/C=C/C"))
    (change,) = g.stereo_changes
    z = cast("pm.PlanarBond", change.reactant)
    twist = pm.AtropBond(atoms=z.atoms, parity=parity)
    return pm.with_stereo(
        g, pm.StereoChange(reactant=z, product=change.product, ts=twist)
    )


HARD_CASES: dict[str, Graph] = {
    "species": pm.examples.species(),
    "abstraction_ts": pm.examples.abstraction_ts(),
    "stereoisomerization_ts": pm.examples.stereoisomerization_ts(),
    "meso_butanediol": pm.from_smiles("C[C@@H](O)[C@@H](O)C"),
    "cis_cyclohexanediol": pm.from_smiles("O[C@H]1CCCC[C@H]1O"),
    "trans_cyclohexanediol": pm.from_smiles("O[C@H]1CCCC[C@@H]1O"),
    "but2ene_rotation_ts": _but2ene_rotation_ts(1),
    "disconnected": pm.from_smiles("CC.[OH]"),
    # Two fragments that differ only in charge: the numbering can't tell them apart
    "ion_pair": pm.from_smiles("[CH3+].[CH3-]"),
    "ion_pair_with_stereo": pm.from_smiles("F[C@H](Cl)[CH2+].F[C@@H](Cl)[CH2-]"),
    "species_no_stereo": pm.without_stereo(pm.examples.species()),
    "abstraction_ts_no_stereo": pm.without_stereo(pm.examples.abstraction_ts()),
}


def _shuffled(gra: Graph, rng: random.Random) -> Graph:
    atom_map = list(range(len(gra.symbols)))
    rng.shuffle(atom_map)
    return pm.relabel(gra, atom_map)


@pytest.mark.parametrize("name", HARD_CASES)
def test_canonical_json_is_invariant_under_relabelling(name: str) -> None:
    """20 random relabellings give the same canonical JSON."""
    gra = HARD_CASES[name]
    expected = pm.canonical_json(gra)
    rng = random.Random(name)  # noqa: S311
    for _ in range(20):
        assert pm.canonical_json(_shuffled(gra, rng)) == expected


@pytest.mark.parametrize("name", HARD_CASES)
def test_atom_map_relabels_to_canonical(name: str) -> None:
    """`canonical == relabel(gra, atom_map)`, and canonicalizing is idempotent."""
    gra = _shuffled(HARD_CASES[name], random.Random(name))  # noqa: S311
    canonical, atom_map = pm.canonical_form(gra)
    assert sorted(atom_map) == list(range(len(gra.symbols)))
    assert canonical == pm.relabel(gra, atom_map)
    assert pm.canonical_json(gra) == pm.to_json(canonical)
    # Canonical twice is canonical once
    assert pm.canonical_form(canonical)[0] == canonical


@pytest.mark.parametrize(("smiles", "two", "chiral"), CHAIN_PARAMS)
def test_chain_ls_canonical_json(smiles: str, two: bool, chiral: bool) -> None:  # noqa: FBT001
    """Verify: one JSON per configuration under relabelling; two iff distinct (P92)."""
    del chiral
    rng = random.Random(smiles)  # noqa: S311
    jsons = set()
    for gra in chain_configurations(smiles):
        expected = pm.canonical_json(gra)
        for _ in range(20):
            assert pm.canonical_json(_shuffled(gra, rng)) == expected
        canonical, _ = pm.canonical_form(_shuffled(gra, rng))
        assert pm.canonical_form(canonical)[0] == canonical
        jsons.add(expected)
    assert len(jsons) == (2 if two else 1)


@pytest.mark.parametrize("smiles", ["C=C=C", "CC=C=CC", "CC=C=C=CC"])
def test_chain_ls_in_a_stereo_change(smiles: str) -> None:
    """A chain LS in a change slot (one configuration to the other) is seen too."""
    first, second = chain_configurations(smiles)
    gra = pm.reaction_graph(first, second)
    rng = random.Random(smiles)  # noqa: S311
    expected = pm.canonical_json(gra)
    for _ in range(20):
        assert pm.canonical_json(_shuffled(gra, rng)) == expected


def test_equal_smiles_spellings_give_equal_json() -> None:
    """Different SMILES of one stereoisomer give one canonical JSON."""
    # Each group is one stereoisomer (checked with RDKit's canonical SMILES)
    spellings = [
        (  # meso-butane-2,3-diol
            "C[C@@H](O)[C@@H](O)C",
            "C[C@H](O)[C@H](O)C",
            "O[C@@H](C)[C@H](O)C",
            "O[C@H](C)[C@@H](O)C",
        ),
        ("O[C@H]1CCCC[C@H]1O", "O[C@@H]1CCCC[C@@H]1O"),  # cis-cyclohexane-1,2-diol
        ("C[C@@H](O)/C=C/C", "C/C=C/[C@@H](C)O"),  # (R,E)-pent-3-en-2-ol
    ]
    for group in spellings:
        jsons = {pm.canonical_json(pm.from_smiles(s)) for s in group}
        assert len(jsons) == 1, group


@pytest.mark.parametrize(
    ("first", "second"),
    [
        # Enantiomers
        (pm.from_smiles("C[C@@H](O)/C=C/C"), pm.from_smiles("C[C@H](O)/C=C/C")),
        (pm.from_smiles("C[C@@H](O)[C@H](O)C"), pm.from_smiles("C[C@H](O)[C@@H](O)C")),
        (pm.from_smiles("O[C@H]1CCCC[C@@H]1O"), pm.from_smiles("O[C@@H]1CCCC[C@H]1O")),
        # Diastereomers
        (pm.from_smiles("C[C@@H](O)[C@H](O)C"), pm.from_smiles("C[C@@H](O)[C@@H](O)C")),
        (pm.from_smiles("O[C@H]1CCCC[C@@H]1O"), pm.from_smiles("O[C@H]1CCCC[C@H]1O")),
        (pm.from_smiles("C[C@@H](O)/C=C/C"), pm.from_smiles(r"C[C@@H](O)/C=C\C")),
        # Determined and undetermined
        (pm.from_smiles("C[C@@H](O)/C=C/C"), pm.from_smiles("CC(O)/C=C/C")),
        # A TS and its mirror image (the twist inverted)
        (pm.examples.stereoisomerization_ts(), _mirror_ts()),
        # A reaction and its reverse (breaking and forming swap), with or without stereo
        (pm.examples.abstraction_ts(), pm.reverse(pm.examples.abstraction_ts())),
        (
            pm.without_stereo(pm.examples.abstraction_ts()),
            pm.without_stereo(pm.reverse(pm.examples.abstraction_ts())),
        ),
    ],
)
def test_stereoisomers_differ(first: Graph, second: Graph) -> None:
    """Distinct graphs differ: stereoisomers, mirror-image TSs, a reaction's reverse."""
    assert pm.canonical_json(first) != pm.canonical_json(second)


def test_fragment_order_does_not_count_in_the_canonical_json() -> None:
    """CH3+ + CH3- is one species whichever fragment comes first."""
    ions = pm.from_smiles("[CH3+].[CH3-]")
    swapped = pm.from_smiles("[CH3-].[CH3+]")
    assert pm.canonical_json(swapped) == pm.canonical_json(ions)


def test_charge_and_spin_are_kept() -> None:
    """Charge and spin carry over to the canonical graph."""
    gra = pm.MolGraph(symbols=["O", "H"], bonds=[(0, 1)], charge=-1, spin=0)
    canonical, _ = pm.canonical_form(gra)
    assert (canonical.charge, canonical.spin) == (-1, 0)


def test_empty_and_single_atom() -> None:
    """The trivial graphs canonicalize to themselves."""
    empty = pm.MolGraph(symbols=[], bonds=[])
    assert pm.canonical_form(empty) == (empty, ())
    atom = pm.MolGraph(symbols=["He"], bonds=[])
    assert pm.canonical_form(atom) == (atom, (0,))


@pytest.mark.parametrize(
    "name", ["abstraction_ts", "stereoisomerization_ts", "abstraction_ts_no_stereo"]
)
def test_canonical_direction_of_the_reverse_is_the_same(name: str) -> None:
    """G and reverse(g) give one graph, with opposite flags."""
    gra: Any = HARD_CASES[name]  # Any: a HARD_CASES entry may be a species
    chosen, flipped = pm.canonical_direction(gra)
    again, flipped_again = pm.canonical_direction(pm.reverse(gra))
    assert chosen == again
    assert flipped != flipped_again


@pytest.mark.parametrize("name", ["abstraction_ts", "but2ene_rotation_ts"])
def test_canonical_direction_flag_and_minimum(name: str) -> None:
    """The flag says whether the result is the reverse, which has the min JSON.

    Only the direction differs: the atoms and bonds are the input's.
    """
    gra: Any = HARD_CASES[name]  # Any: a HARD_CASES entry may be a species
    chosen, flipped = pm.canonical_direction(gra)
    assert chosen == (pm.reverse(gra) if flipped else gra)
    both = (pm.canonical_json(gra), pm.canonical_json(pm.reverse(gra)))
    assert pm.canonical_json(chosen) == min(both)
    assert (chosen.symbols, chosen.bonds) == (gra.symbols, gra.bonds)


def test_canonical_direction_is_relabelling_stable() -> None:
    """20 random relabellings, in either direction, give one canonical value."""
    rng = random.Random(0)  # noqa: S311
    gra = pm.examples.abstraction_ts()
    expected = pm.canonical_json(pm.canonical_direction(gra)[0])
    for _ in range(20):
        atom_map = list(range(len(gra.symbols)))
        rng.shuffle(atom_map)
        shuffled = pm.relabel(gra, atom_map)
        if rng.random() < 0.5:
            shuffled = pm.reverse(shuffled)
        assert pm.canonical_json(pm.canonical_direction(shuffled)[0]) == expected


def test_canonical_direction_of_a_symmetric_self_reaction() -> None:
    """H + H2 → H2 + H is its own reverse: a tie keeps the input, not reversed."""
    gra = pm.ReactionGraph(
        symbols=["H", "H", "H"],
        bonds=[(0, 1), (1, 2)],
        breaking=[(0, 1)],
        forming=[(1, 2)],
        spin=1,
        reactant_fragments=[
            pm.Fragment(atoms=(0, 1), charge=0, spin=0),
            pm.Fragment(atoms=(2,), charge=0, spin=1),
        ],
        product_fragments=[
            pm.Fragment(atoms=(0,), charge=0, spin=1),
            pm.Fragment(atoms=(1, 2), charge=0, spin=0),
        ],
    )
    assert pm.canonical_json(gra) == pm.canonical_json(pm.reverse(gra))
    chosen, flipped = pm.canonical_direction(gra)
    assert chosen == gra
    assert not flipped
    again, _ = pm.canonical_direction(pm.reverse(gra))
    assert pm.canonical_json(again) == pm.canonical_json(chosen)
