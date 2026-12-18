"""Tests for split and combine."""

import pytest

import protomol as pm


def test_split_gives_each_fragment_numbered_in_its_order_in_the_whole() -> None:
    """Interleaved fragments come out as the graphs their own SMILES give."""
    gra = pm.from_smiles(
        "[CH3].[O][O]", fragment_spins=[1, 2], spin=1
    )  # C0 O1 O2 H3 H4 H5
    assert pm.split(gra) == [pm.from_smiles("[CH3]"), pm.from_smiles("[O][O]", spin=2)]


@pytest.mark.parametrize(
    "gra",
    [
        pm.from_smiles(
            "[CH3].[O][O]", fragment_spins=[1, 2], spin=1
        ),  # interleaved: C0 O1 O2 H3 H4 H5
        pm.from_smiles("F/C=C/F.[C@H](F)(Cl)[CH2-]"),  # bond and atom LS, a charge
    ],
)
def test_combine_undoes_split_up_to_relabel(gra: pm.StereoMolGraph) -> None:
    """Combining the pieces gives the graph with its fragments' atoms in a row."""
    order = [i for fragment in gra.fragments for i in fragment.atoms]
    assert pm.combine(*pm.split(gra), spin=gra.spin) == pm.relabel(gra, order)


def test_combine_infers_the_spin_only_when_one_total_is_possible() -> None:
    """O (2) + H2 (0) can only be 2; CH3 + CH3 could be 0 or 2, so needs `spin`."""
    o = pm.from_smiles("[O]", spin=2)
    assert pm.combine(o, pm.from_smiles("[H][H]")).spin == 2
    ch3 = pm.from_smiles("[CH3]")
    with pytest.raises(pm.GraphError, match="give `spin`"):
        pm.combine(ch3, ch3)


@pytest.mark.parametrize(
    ("graphs", "spin", "match"),
    [
        (["[CH3]", "[CH3]"], 4, r"couple to \[0, 2\], not 4"),
        (["[H][H].[H][H]", "[H][H]"], 0, "connected"),
    ],
)
def test_combine_rejects(graphs: list[str], spin: int, match: str) -> None:
    """A spin the fragments can't couple to, or a disconnected input, raises."""
    with pytest.raises(pm.GraphError, match=match):
        pm.combine(*(pm.from_smiles(s) for s in graphs), spin=spin)


def test_combine_rejects_graphs_of_mixed_types() -> None:
    """A MolGraph and a StereoMolGraph don't combine: a GraphError, as `isomorphism`."""
    h2 = pm.from_smiles("[H][H]")
    with pytest.raises(pm.GraphError, match="all MolGraphs or all StereoMolGraphs"):
        pm.combine(h2, pm.without_stereo(h2))  # ty: ignore[invalid-argument-type]
