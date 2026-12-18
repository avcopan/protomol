"""Tests for the reaction functions and relabel."""

from typing import Any

import pytest

import protomol as pm


def _abstraction() -> pm.ReactionGraph:
    """CH3-H + OH -> CH3 + H-OH, aligned by hand: C0, H1 (moving), H2-4, O5, H6."""
    symbols = ["C", "H", "H", "H", "H", "O", "H"]
    reactant = pm.MolGraph(
        symbols=symbols,
        bonds=[(0, 1), (0, 2), (0, 3), (0, 4), (5, 6)],
        spin=1,
        fragments=[
            pm.Fragment(atoms=(0, 1, 2, 3, 4), charge=0, spin=0),
            pm.Fragment(atoms=(5, 6), charge=0, spin=1),
        ],
    )
    product = pm.MolGraph(
        symbols=symbols,
        bonds=[(1, 5), (0, 2), (0, 3), (0, 4), (5, 6)],
        spin=1,
        fragments=[
            pm.Fragment(atoms=(0, 2, 3, 4), charge=0, spin=1),
            pm.Fragment(atoms=(1, 5, 6), charge=0, spin=0),
        ],
    )
    return pm.reaction_graph(reactant, product)


def _stereo_reaction() -> pm.StereoReactionGraph:
    """CHFClBr + I- -> CHFClI + Br-, with the centre's LS in both slots."""
    symbols = ["C", "F", "Cl", "Br", "H", "I"]
    reactant = pm.StereoMolGraph(
        symbols=symbols,
        bonds=[(0, 1), (0, 2), (0, 3), (0, 4)],
        charge=-1,
        fragments=[
            pm.Fragment(atoms=(0, 1, 2, 3, 4), charge=0, spin=0),
            pm.Fragment(atoms=(5,), charge=-1, spin=0),
        ],
        atom_stereo=[pm.Tetrahedral(atoms=(0, 1, 2, 3, 4), parity=1)],
    )
    product = pm.StereoMolGraph(
        symbols=symbols,
        bonds=[(0, 1), (0, 2), (0, 4), (0, 5)],
        charge=-1,
        fragments=[
            pm.Fragment(atoms=(0, 1, 2, 4, 5), charge=0, spin=0),
            pm.Fragment(atoms=(3,), charge=-1, spin=0),
        ],
        atom_stereo=[pm.Tetrahedral(atoms=(0, 1, 2, 5, 4), parity=-1)],
    )
    return pm.reaction_graph(reactant, product)


def test_reaction_graph_bond_changes() -> None:
    """Bonds only in the reactant break, bonds only in the product form."""
    gra = _abstraction()
    assert gra.breaking == ((0, 1),)
    assert gra.forming == ((1, 5),)


def test_reaction_graph_stereo_change() -> None:
    """An LS that differs between the sides becomes a StereoChange.

    Br3 leaves and I5 attacks with inversion. The `ts` slot is left to `low_t`
    (P84), which gives the backside TBP.
    """
    gra = _stereo_reaction()
    (change,) = gra.stereo_changes
    assert change.reactant == pm.Tetrahedral(atoms=(0, 1, 2, 3, 4), parity=1)
    assert change.product == pm.Tetrahedral(atoms=(0, 1, 2, 5, 4), parity=-1)
    assert change.ts is None
    (slotted,) = pm.low_t(gra).stereo_changes
    assert slotted.ts == pm.TrigonalBipyramidal(atoms=(0, 3, 5, 1, 2, 4), parity=1)
    assert gra.atom_stereo == ()


def test_reaction_graph_keeps_equal_ls() -> None:
    """Equal LS on both sides stay unchanged."""
    g = pm.from_smiles("C[C@@H](O)CC")
    gra = pm.reaction_graph(g, g)
    assert gra.stereo_changes == ()
    assert gra.atom_stereo == g.atom_stereo


@pytest.mark.parametrize("gra", [_abstraction(), _stereo_reaction()])
def test_reactants_products_round_trip(gra: Any) -> None:  # noqa: ANN401 (any graph type)
    """The two sides rebuild the reaction graph."""
    assert pm.reaction_graph(pm.reactants(gra), pm.products(gra)) == gra


@pytest.mark.parametrize("gra", [_abstraction(), _stereo_reaction()])
def test_reverse_twice_is_identity(gra: Any) -> None:  # noqa: ANN401 (any graph type)
    """Reversing swaps the sides, and twice gives the graph back."""
    rev = pm.reverse(gra)
    assert rev != gra
    assert pm.reactants(rev) == pm.products(gra)
    assert pm.products(rev) == pm.reactants(gra)
    assert pm.reverse(rev) == gra


@pytest.mark.parametrize(
    "gra",
    [
        _abstraction(),
        _stereo_reaction(),
        pm.from_smiles("C[C@@H](O)/C=C/C"),
        pm.from_smiles("O"),
    ],
)
def test_relabel_inverse(gra: Any) -> None:  # noqa: ANN401 (any graph type)
    """Relabelling by a permutation and then its inverse is the identity."""
    n = len(gra.symbols)
    perm = [*range(1, n), 0][::-1]
    inverse = [perm.index(k) for k in range(n)]
    new = pm.relabel(gra, perm)
    assert pm.relabel(new, inverse) == gra


def test_relabel_direction_matches_atom_map() -> None:
    """Atom k of the result is atom atom_map[k] of the input (the 11-20 meeting)."""
    gra = pm.MolGraph(symbols=["O", "H", "C"], bonds=[(0, 1), (0, 2)], spin=1)
    new = pm.relabel(gra, [2, 0, 1])
    assert new.symbols == ("C", "O", "H")
    assert new.bonds == ((0, 1), (1, 2))


def test_relabel_moves_stereo() -> None:
    """Atom k of the result is atom atom_map[k] of the input (11-20 meeting)."""
    gra = _stereo_reaction()
    new = pm.relabel(gra, [5, 4, 3, 2, 1, 0])
    (change,) = new.stereo_changes
    assert change.reactant == pm.Tetrahedral(atoms=(5, 4, 3, 2, 1), parity=1)


def test_relabel_moves_fragments() -> None:
    """Fragments follow their atoms and are re-sorted; the inverse map undoes it."""
    gra = pm.from_smiles("[CH3+].[O-][O]")  # C0 O1 O2 H3 H4 H5
    new = pm.relabel(gra, [1, 2, 0, 3, 4, 5])  # O O C H H H
    assert new.fragments == (
        pm.Fragment(atoms=(0, 1), charge=-1, spin=1),
        pm.Fragment(atoms=(2, 3, 4, 5), charge=1, spin=0),
    )
    assert pm.relabel(new, [2, 0, 1, 3, 4, 5]) == gra


@pytest.mark.parametrize("atom_map", [[0, 1], [0, 0, 1], [0, 1, 3]])
def test_relabel_rejects_non_permutation(atom_map: list[int]) -> None:
    """An atom map that is not a permutation raises."""
    gra = pm.MolGraph(symbols=["O", "H", "H"], bonds=[(0, 1), (0, 2)])
    with pytest.raises(ValueError, match="permutation"):
        pm.relabel(gra, atom_map)


def test_without_stereo() -> None:
    """Dropping the stereo drops the LS and keeps the bonds."""
    gra = _stereo_reaction()
    plain = pm.without_stereo(gra)
    assert isinstance(plain, pm.ReactionGraph)
    assert (plain.bonds, plain.breaking, plain.forming) == (
        gra.bonds,
        gra.breaking,
        gra.forming,
    )
    assert isinstance(pm.without_stereo(pm.reactants(gra)), pm.MolGraph)
    with pytest.raises(TypeError):
        pm.without_stereo(plain)  # ty: ignore[no-matching-overload]


def test_reaction_graph_rejects_misaligned() -> None:
    """Sides with other symbols, another spin, or another type raise."""
    water = pm.MolGraph(symbols=["O", "H", "H"], bonds=[(0, 1), (0, 2)])
    other = pm.MolGraph(symbols=["H", "O", "H"], bonds=[(0, 1), (1, 2)])
    with pytest.raises(ValueError, match="symbols"):
        pm.reaction_graph(water, other)
    triplet = pm.MolGraph(  # OH + H
        symbols=["O", "H", "H"],
        bonds=[(0, 1)],
        spin=2,
        fragments=[
            pm.Fragment(atoms=(0, 1), charge=0, spin=1),
            pm.Fragment(atoms=(2,), charge=0, spin=1),
        ],
    )
    with pytest.raises(ValueError, match="spin"):
        pm.reaction_graph(water, triplet)
    with pytest.raises(TypeError):
        pm.reaction_graph(water, pm.from_smiles("O"))  # ty: ignore[no-matching-overload]


def test_sides_guess_neutral_fragments_while_reactions_have_none() -> None:
    """Stopgap until protomol#22: singlet homolysis gives two radicals, not ions."""
    (ts,) = pm.ts_graphs(pm.from_smiles("CC"), pm.from_smiles("[CH3].[CH3]", spin=0))
    assert [(f.charge, f.spin) for f in pm.products(ts).fragments] == [(0, 1), (0, 1)]


def test_sides_guess_charged_fragments_from_the_lewis_structure() -> None:
    """Stopgap until protomol#22: a charged side can't be neutral pieces."""
    rxn = pm.from_reaction_smiles(
        "[Cl-:1].[C:2]([H:3])([H:4])([H:5])[Br:6]"
        ">>[Cl:1][C:2]([H:3])([H:4])[H:5].[Br-:6]"
    )
    assert [f.charge for f in pm.reactants(rxn).fragments] == [-1, 0]
    assert [f.charge for f in pm.products(rxn).fragments] == [0, -1]
