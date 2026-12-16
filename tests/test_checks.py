"""Tests for the graph-geometry checks an assigned graph goes through.

`with_measured_parities` corrects a graph's stereo at its own sites,
`connectivity_changes` compares a species graph's bonds with perception, and
`saddle_point_mismatches` checks a reaction graph against a saddle point.
"""

import autogeom as ag
import numpy as np
import pytest

import protomol as pm

from .ts_points import ts_geometry, ts_graph


def test_measured_parities_keep_the_reacting_slots() -> None:
    """On a reaction graph, an unchanged LS is corrected; a stereo change never is."""
    name = "MR_3080_0"  # propanal -> 2-methyloxirane
    geo = ts_geometry(name)
    srg = pm.with_parities(pm.low_t(ts_graph(name)), geo)
    ch3, ring = pm.stereo_at(srg, 1), pm.stereo_at(srg, 2)
    assert isinstance(ch3, pm.Tetrahedral)
    assert isinstance(ring, pm.StereoChange)
    assert ring.product is not None
    assert ring.ts is not None
    flipped_ring = pm.StereoChange(
        reactant=ring.reactant,
        product=pm.invert(ring.product),
        ts=pm.invert(ring.ts),
    )
    wrong = pm.with_stereo(srg, pm.invert(ch3), flipped_ring)
    corrected, changed = pm.with_measured_parities(wrong, geo)
    assert changed == (1,)
    assert corrected == pm.with_stereo(srg, flipped_ring)


def test_measured_parities_plain_and_undetermined() -> None:
    """A plain graph comes back as it is; an undetermined parity stays undetermined."""
    geo = pm.embed(pm.from_smiles(r"C[C@H](O)/C=C\C"))
    plain = pm.without_stereo(pm.examples.species())
    assert pm.with_measured_parities(plain, geo) == (plain, ())
    open_sites = pm.from_smiles("CC(O)C=CC")
    assert pm.with_measured_parities(open_sites, geo) == (open_sites, ())


def test_measured_parities_keep_an_undecided_parity() -> None:
    """A parity a flat centre can't decide is kept, not flipped or cleared."""
    flat = ag.Geometry(
        symbols=["N", "H", "H", "H"],
        coordinates=[[0, 0, 0], [1.0, 0, 0], [-0.5, 0.866, 0], [-0.5, -0.866, 0]],
        charge=0,
        spin=0,
    )
    pyramid = pm.embed(
        pm.MolGraph(symbols=flat.symbols, bonds=[(0, 1), (0, 2), (0, 3)])
    )
    nh3 = pm.from_geometry(pyramid)
    (ls,) = nh3.atom_stereo
    assert ls.parity is not None
    for gra in (nh3, pm.with_stereo(nh3, pm.invert(ls))):
        assert pm.with_measured_parities(gra, flat) == (gra, ())


def test_measured_parities_agree() -> None:
    """A graph read from its own geometry has nothing to correct."""
    gra = pm.examples.species()
    assert pm.with_measured_parities(gra, pm.embed(gra)) == (gra, ())


def test_measured_parities_need_the_graphs_atoms() -> None:
    """The geometry must have the graph's atoms, in order."""
    with pytest.raises(pm.GraphError, match="differ"):
        pm.with_measured_parities(pm.from_smiles("OC"), pm.embed(pm.from_smiles("CO")))


# connectivity_changes: ethane's C0-C1 (radius sum 1.5 A) pulled apart, CH3 by CH3

ETHANE = pm.from_smiles("CC")


def _ethane_at(length: float) -> ag.Geometry:
    """Ethane with its C1 methyl moved along the C-C axis to `length` (A)."""
    geo = pm.embed(ETHANE)
    xyz = np.array(geo.coordinates)
    axis = xyz[1] - xyz[0]
    shift = (length / np.linalg.norm(axis) - 1.0) * axis
    xyz[[1, 5, 6, 7]] += shift
    return ag.Geometry(symbols=geo.symbols, coordinates=xyz, charge=0, spin=0)


def test_connectivity_severed_bond() -> None:
    """A C-C bond stretched to 2.5 A is a clear change, and splits the molecule."""
    changes = pm.connectivity_changes(ETHANE, _ethane_at(2.5))
    assert changes.missing_bonds == ((0, 1),)
    assert changes.extra_bonds == ()
    assert changes.borderline_missing_bonds == ()
    assert changes.fragments == ((0, 2, 3, 4), (1, 5, 6, 7))
    assert changes


def test_connectivity_borderline_bond() -> None:
    """A bond just past the 1.3x cutoff is borderline, not a clear change."""
    changes = pm.connectivity_changes(ETHANE, _ethane_at(1.35 * 1.5))
    assert changes.missing_bonds == ()
    assert changes.borderline_missing_bonds == ((0, 1),)
    # Inside the margin as given, but clear with a narrower one
    narrow = pm.connectivity_changes(ETHANE, _ethane_at(1.35 * 1.5), margin=0.02)
    assert narrow.missing_bonds == ((0, 1),)
    assert narrow.borderline_missing_bonds == ()


def test_connectivity_extra_bond() -> None:
    """A bond the geometry has and the graph lacks is extra; no split, no fragments."""
    gra = pm.MolGraph(symbols=["O", "H", "H"], bonds=[(0, 1), (1, 2)])
    geo = pm.embed(pm.MolGraph(symbols=["O", "H", "H"], bonds=[(0, 1), (0, 2)]))
    changes = pm.connectivity_changes(gra, geo)
    assert changes.missing_bonds == ((1, 2),)
    assert changes.extra_bonds == ((0, 2),)
    assert changes.borderline_missing_bonds == ()
    assert changes.borderline_extra_bonds == ()
    assert changes.fragments == ()


def test_connectivity_agrees() -> None:
    """A graph and its own embedding agree; an unsplit stretch reports no fragments."""
    gra = pm.examples.species()
    changes = pm.connectivity_changes(gra, pm.embed(gra))
    assert changes == pm.ConnectivityChanges(
        missing_bonds=(),
        extra_bonds=(),
        borderline_missing_bonds=(),
        borderline_extra_bonds=(),
        fragments=(),
    )
    assert not changes


def test_connectivity_fragments_beyond_the_graphs() -> None:
    """Fragments are reported only when the geometry has more than the graph."""
    pair = pm.from_smiles("C.C")
    geo = pm.embed(pair)
    assert pm.connectivity_changes(pair, geo).fragments == ()


def test_connectivity_takes_a_species_graph() -> None:
    """A reaction graph is checked with `saddle_point_mismatches` instead."""
    ts = pm.examples.abstraction_ts()
    with pytest.raises(TypeError, match="species"):
        pm.connectivity_changes(ts, pm.embed(pm.reactants(ts)))  # ty: ignore[invalid-argument-type]


# saddle_point_mismatches: ethane + OH, with H3 between C0 (breaking) and O2 (forming)

ABSTRACTION = pm.examples.abstraction_ts()
AGREE = pm.SaddlePointMismatches(
    distant_forming_bonds=(),
    unstretched_breaking_bonds=(),
    severed_breaking_bonds=(),
)


def _abstraction_at(c_h: float, h_o: float = 1.25) -> ag.Geometry:
    """H3 at `c_h` A from C0 along their bond, O2 `h_o` A beyond it, H9 to the side."""
    geo = pm.embed(pm.reactants(ABSTRACTION))
    xyz = np.array(geo.coordinates)
    axis = (xyz[3] - xyz[0]) / np.linalg.norm(xyz[3] - xyz[0])
    xyz[3] = xyz[0] + c_h * axis
    xyz[2] = xyz[3] + h_o * axis
    side = np.cross(axis, [0.0, 0.0, 1.0])
    xyz[9] = xyz[2] + 0.97 * side / np.linalg.norm(side)
    return ag.Geometry(symbols=geo.symbols, coordinates=xyz, charge=0, spin=1)


def test_saddle_point_agrees() -> None:
    """A partial C-H, with the O as the H's nearest partner, passes; so does RGD1's."""
    result = pm.saddle_point_mismatches(ABSTRACTION, _abstraction_at(1.3))
    assert result == AGREE
    assert not result
    name = "MR_3080_0"  # a 3-ring closure with an H shift
    assert pm.saddle_point_mismatches(ts_graph(name), ts_geometry(name)) == AGREE


def test_saddle_point_other_hydrogen() -> None:
    """A graph for H4's abstraction misses: the O came in on H3, and C0-H4 is whole."""
    bonds = [b for b in ABSTRACTION.bonds if b != (2, 3)]
    other = pm.ReactionGraph(
        symbols=ABSTRACTION.symbols,
        bonds=[*bonds, (2, 4)],
        breaking=[(0, 4)],
        forming=[(2, 4)],
        spin=ABSTRACTION.spin,
    )
    result = pm.saddle_point_mismatches(other, _abstraction_at(1.3))
    assert result.distant_forming_bonds == ((2, 4),)
    assert result.unstretched_breaking_bonds == ((0, 4),)
    assert result.severed_breaking_bonds == ()
    assert result


def test_saddle_point_severed_breaking_bond() -> None:
    """A C-H at 2.4 A (2.2 times the radius sum) is severed, not stretched."""
    result = pm.saddle_point_mismatches(ABSTRACTION, _abstraction_at(2.4, h_o=1.0))
    assert result == pm.SaddlePointMismatches(
        distant_forming_bonds=(),
        unstretched_breaking_bonds=(),
        severed_breaking_bonds=((0, 3),),
    )


def test_saddle_point_reacting_range() -> None:
    """The range of a stretched breaking bond is a parameter."""
    geo = _abstraction_at(1.3)  # 1.21 times the C-H radius sum
    narrow = pm.saddle_point_mismatches(ABSTRACTION, geo, reacting_range=(1.3, 2.0))
    assert narrow.unstretched_breaking_bonds == ((0, 3),)
    short = pm.saddle_point_mismatches(ABSTRACTION, geo, reacting_range=(1.05, 1.1))
    assert short.severed_breaking_bonds == ((0, 3),)


def test_saddle_point_takes_a_reaction_graph() -> None:
    """A species graph is checked with `connectivity_changes` instead."""
    with pytest.raises(TypeError, match="reaction"):
        pm.saddle_point_mismatches(ETHANE, pm.embed(ETHANE))  # ty: ignore[invalid-argument-type]
