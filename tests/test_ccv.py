"""Tests for ts_graphs, the CCV port (counts from autoccv's tests/test_graph_ts.py)."""

from typing import Any

import pytest

import protomol as pm
from protomol._types import _site


def _sides(rct: str, prd: str) -> tuple[pm.StereoMolGraph, pm.StereoMolGraph]:
    """The two sides, the products with the reactants' spin (a singlet pair, say)."""
    rct_gra = pm.from_smiles(rct)
    return rct_gra, pm.from_smiles(prd, spin=rct_gra.spin)


# Any: ty can't pass a union to isomorphism's constrained type variable
def _same_graph(gra1: Any, gra2: Any) -> bool:  # noqa: ANN401
    """Isomorphic, stereo included."""
    return pm.isomorphism(gra1, gra2) is not None


@pytest.mark.parametrize(
    ("rct", "prd", "count"),
    [
        ("CCO", "[CH2]O.[CH3]", 1),
        ("CC.[OH]", "C[CH2].O", 1),
        ("CC.[CH3]", "C[CH2].C", 1),
        ("CCO[O]", "[CH2]COO", 1),
        ("CCO[O]", "C=C.O[O]", 1),
    ],
)
def test_ts_graphs_count(rct: str, prd: str, count: int) -> None:
    """The channel counts of autoccv; each channel's sides match the inputs."""
    rct_gra, prd_gra = (pm.without_stereo(g) for g in _sides(rct, prd))
    channels = pm.ts_graphs(rct_gra, prd_gra)
    assert len(channels) == count
    for ts in channels:
        assert isinstance(ts, pm.ReactionGraph)
        assert pm.reactants(ts) == rct_gra
        assert _same_graph(pm.products(ts), prd_gra)


@pytest.mark.parametrize("stereo", [True, False])
@pytest.mark.parametrize(
    ("rct", "prd"),
    [
        (
            pm.from_smiles("[CH3].[O][O]", fragment_spins=[1, 2], spin=1),
            pm.from_smiles("CO[O]"),
        ),  # triplet O2
        (pm.from_smiles("CC"), pm.from_smiles("[CH3+].[CH3-]")),
    ],
    ids=["CH3+O2", "heterolysis"],
)
def test_ts_graphs_carries_the_fragments(
    rct: pm.StereoMolGraph, prd: pm.StereoMolGraph, *, stereo: bool
) -> None:
    """Each side of the channel has the input's fragments (protomol#22's regression)."""
    sides: tuple[Any, Any] = (
        (rct, prd) if stereo else (pm.without_stereo(rct), pm.without_stereo(prd))
    )
    (ts,) = pm.ts_graphs(*sides)
    assert pm.reactants(ts) == sides[0]
    assert _same_graph(pm.products(ts), sides[1])


def test_ts_graphs_bonding_score_filter() -> None:
    """The bonding-score filter keeps two channels (four with stereo: syn or anti H)."""
    rct_gra, prd_gra = _sides("C1=CC(O[O])CC1", "C1=CC=CC1.O[O]")
    assert (
        len(pm.ts_graphs(pm.without_stereo(rct_gra), pm.without_stereo(prd_gra))) == 2
    )
    assert len(pm.ts_graphs(rct_gra, prd_gra)) == 4


def test_ts_graphs_with_stereo_keeps_reactant_order() -> None:
    """A stereo channel is in the reactant order, with the LS carried over."""
    rct_gra, prd_gra = _sides("CC.[OH]", "C[CH2].O")
    (ts,) = pm.ts_graphs(rct_gra, prd_gra)
    assert isinstance(ts, pm.StereoReactionGraph)
    assert ts.symbols == rct_gra.symbols
    assert pm.reactants(ts) == rct_gra
    prd = pm.products(ts)
    assert _same_graph(prd, prd_gra)
    # The C that loses an H loses its LS; the other C keeps its own
    (change,) = ts.stereo_changes
    assert change.product is None
    assert pm.stereo_at(ts, 1) == pm.stereo_at(rct_gra, 1)


def test_ts_graphs_with_stereo_splits_diastereotopic_atoms() -> None:
    """The two H of C3 in (R)-butan-2-ol are diastereotopic: two channels."""
    rct_gra, prd_gra = _sides("C[C@@H](O)CC.[OH]", "C[C@@H](O)[CH]C.O")
    tss = pm.ts_graphs(rct_gra, prd_gra)
    assert len(tss) == 2  # stereo-distinct, each with both sides matching the inputs
    for ts in tss:
        assert _same_graph(pm.reactants(ts), rct_gra)
        assert _same_graph(pm.products(ts), prd_gra)
    assert not _same_graph(tss[0], tss[1])
    for ts in tss:  # only C3 changes: no CH3 is inverted
        assert [_site(change) for change in ts.stereo_changes] == [3]


def test_stereo_isomorphism_survives_relabelling() -> None:
    """The back end matches stereo changes on relabelled atoms (vendored fix)."""
    (ts,) = pm.ts_graphs(*_sides("CC.[OH]", "C[CH2].O"))
    perm = [1, 0, 2, 6, 7, 8, 3, 4, 5, 9]  # swap the two CH3 groups
    assert _same_graph(ts, pm.relabel(ts, perm))


def test_ts_graphs_rejects_different_spin() -> None:
    """Reactants and products with different spins raise."""
    with pytest.raises(ValueError, match="spin"):
        pm.ts_graphs(pm.from_smiles("CCO"), pm.from_smiles("[CH2]O.[CH3]", spin=2))


def _assert_h_transfer(ts: pm.ReactionGraph | pm.StereoReactionGraph) -> None:
    """One C-H breaks and the same H forms a bond to the other C."""
    ((c1, h1),) = ts.breaking
    ((c2, h2),) = ts.forming
    assert h1 == h2
    assert c1 != c2
    assert {ts.symbols[c1], ts.symbols[c2], ts.symbols[h1]} == {"C", "H"}


def test_ts_graphs_degenerate_h_transfer() -> None:
    """CH4 + CH3 → CH3 + CH4: no empty channel, the H transfer (P44)."""
    rct_gra, prd_gra = _sides("C.[CH3]", "[CH3].C")
    (ts,) = pm.ts_graphs(rct_gra, prd_gra)
    _assert_h_transfer(ts)
    (ts_free,) = pm.ts_graphs(pm.without_stereo(rct_gra), pm.without_stereo(prd_gra))
    _assert_h_transfer(ts_free)


def test_ts_graphs_walden_inversion() -> None:
    """Cl- + CH3CHFCl → inverted: break C-Cl, form Cl-C, with the inversion (P44)."""
    rct_gra, prd_gra = _sides("Cl[C@H](F)C.[Cl-]", "[Cl-].Cl[C@@H](F)C")
    rct_free = pm.without_stereo(rct_gra)
    assert _same_graph(rct_free, pm.without_stereo(prd_gra))
    assert not _same_graph(rct_gra, prd_gra)
    (ts,) = pm.ts_graphs(rct_gra, prd_gra)
    assert ts.breaking == ((0, 1),)
    assert ts.forming == ((1, 4),)
    (change,) = ts.stereo_changes
    assert _site(change) == 1
    assert change.reactant is not None
    assert change.product is not None
    assert _same_graph(pm.reactants(ts), rct_gra)
    assert _same_graph(pm.products(ts), prd_gra)


# The double H swaps have no TS-slot rule (P70's last row)
@pytest.mark.filterwarnings("ignore:No TS-slot rule")
def test_ts_graphs_two_rotations_give_no_rotation() -> None:
    """(Z,Z) → (E,E) hexa-2,4-diene: no channel without bond changes (P44).

    Two rotations are two steps. CCV's extra breaks still find double H swaps; this
    unrealistic case doesn't constrain them, so only the rotations are checked.
    """
    rct_gra, prd_gra = _sides(r"C/C=C\C=C/C", r"C/C=C/C=C/C")
    for ts in pm.ts_graphs(rct_gra, prd_gra):
        assert ts.breaking
        assert ts.forming


@pytest.mark.parametrize(
    ("rct", "prd", "count"),
    [
        ("CC(C)CC(C)(C)C.[OH]", "C[C](C)CC(C)(C)C.O", 1),
        ("C[N](CC)CCC", "C[N](CC)CCC", 15),
    ],
)
def test_ts_graphs_symmetric_cases(rct: str, prd: str, count: int) -> None:
    """Many equivalent H: the search maps only the forming bonds' atoms (seconds).

    Walking every isomorphism of the broken graphs took a minute or more on these.
    """
    rct_gra, prd_gra = (pm.without_stereo(g) for g in _sides(rct, prd))
    assert len(pm.ts_graphs(rct_gra, prd_gra)) == count
