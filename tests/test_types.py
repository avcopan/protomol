"""Tests for the four graph types and the functions on them."""

import pickle
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

import protomol as pm

type AnyGraph = (
    pm.MolGraph | pm.StereoMolGraph | pm.ReactionGraph | pm.StereoReactionGraph
)
TYPES = (pm.MolGraph, pm.StereoMolGraph, pm.ReactionGraph, pm.StereoReactionGraph)
NAMES = {"X": "Cl", "Y": "Br"}


def _symbols(letters: str) -> list[str]:
    """One-letter symbols: `X` for Cl, `Y` for Br."""
    return [NAMES.get(letter, letter) for letter in letters]


CHIRAL: dict[str, Any] = {  # CHFClBr
    "symbols": _symbols("CFXYH"),
    "bonds": [(0, 1), (0, 2), (0, 3), (0, 4)],
}
TET = pm.Tetrahedral(atoms=(0, 1, 2, 3, 4), parity=1)
SN2: dict[str, Any] = {  # I⁻ + CHFClBr → CHFClI + Br⁻: C0, F1, Cl2, Br3, H4, I5
    "symbols": _symbols("CFXYHI"),
    "bonds": [(0, 1), (0, 2), (0, 3), (0, 4), (0, 5)],
    "breaking": [(0, 3)],
    "forming": [(0, 5)],
    "charge": -1,
    "spin": 0,
    "reactant_fragments": [
        pm.Fragment(atoms=(0, 1, 2, 3, 4), charge=0, spin=0),
        pm.Fragment(atoms=(5,), charge=-1, spin=0),
    ],
    "product_fragments": [
        pm.Fragment(atoms=(0, 1, 2, 4, 5), charge=0, spin=0),
        pm.Fragment(atoms=(3,), charge=-1, spin=0),
    ],
}
ETHYLENE: dict[str, Any] = {  # C0=C1: H2, H3 on C0 and H4, H5 on C1
    "symbols": list("CCHHHH"),
    "bonds": [(0, 1), (0, 2), (0, 3), (1, 4), (1, 5)],
    "spin": 0,
}
PLANAR = pm.PlanarBond(atoms=(2, 3, 0, 1, 4, 5), parity=0)
ALLENE: dict[str, Any] = {  # CH2=C=CH2: C0=C1=C2, H3 and H4 on C0, H5 and H6 on C2
    "symbols": list("CCCHHHH"),
    "bonds": [(0, 1), (1, 2), (0, 3), (0, 4), (2, 5), (2, 6)],
    "spin": 0,
}
ALLENE_LS = pm.AtropBond(atoms=(3, 4, 0, 2, 5, 6), parity=1, chain=(1,))


def _sn2(**stereo: Any) -> pm.StereoReactionGraph:  # noqa: ANN401  any stereo field
    return pm.StereoReactionGraph(**SN2, **stereo)


# Construction and normalization


def test_fields_in_order() -> None:
    """The fields (constructor arguments, JSON fields) and their order (P34)."""
    shared = ["type", "symbols", "bonds", "charge", "spin"]
    sides = ["reactant_fragments", "product_fragments"]
    assert list(pm.MolGraph.model_fields) == [*shared, "fragments"]
    assert list(pm.StereoMolGraph.model_fields) == [
        *shared,
        "atom_stereo",
        "bond_stereo",
        "fragments",
    ]
    assert list(pm.ReactionGraph.model_fields) == [
        *shared,
        "breaking",
        "forming",
        *sides,
    ]
    assert list(pm.StereoReactionGraph.model_fields) == [
        *shared,
        "breaking",
        "forming",
        "atom_stereo",
        "bond_stereo",
        "stereo_changes",
        *sides,
    ]


# Fragments

MOL_TYPES = (pm.MolGraph, pm.StereoMolGraph)


@pytest.mark.parametrize("cls", MOL_TYPES)
def test_connected_graph_defaults_to_one_fragment_with_the_totals(
    cls: type[pm.MolGraph | pm.StereoMolGraph],
) -> None:
    """A connected graph without `fragments` has one, with its charge and spin."""
    oh = cls(symbols=["O", "H"], bonds=[(0, 1)], charge=-1, spin=0)
    assert oh.fragments == (pm.Fragment(atoms=(0, 1), charge=-1, spin=0),)
    assert cls(symbols=[], bonds=[]).fragments == ()


# CH3 + O2: C0 H1 H2 H3, O4 O5, written in the opposite order to check sorting
CH3_O2: dict[str, Any] = {
    "symbols": list("CHHHOO"),
    "bonds": [(0, 1), (0, 2), (0, 3), (4, 5)],
}


def _fragment(atoms: list[int], charge: int = 0, spin: int = 0) -> pm.Fragment:
    return pm.Fragment(atoms=atoms, charge=charge, spin=spin)


def test_fragments_are_sorted_and_hold_the_totals() -> None:
    """Fragments come back by lowest atom, each atom list sorted."""
    g = pm.MolGraph(
        **CH3_O2,
        spin=1,
        fragments=[_fragment([5, 4], spin=2), _fragment([3, 2, 1, 0], spin=1)],
    )
    assert g.fragments == (_fragment([0, 1, 2, 3], spin=1), _fragment([4, 5], spin=2))


def test_spin_is_inferred_only_when_one_total_is_possible() -> None:
    """O + H2 can only be a triplet; CH3 + CH3 can be 0 or 2, so it needs `spin`."""
    o_h2 = pm.MolGraph(
        symbols=["O", "H", "H"],
        bonds=[(1, 2)],
        fragments=[_fragment([0], spin=2), _fragment([1, 2])],
    )
    assert o_h2.spin == 2
    with pytest.raises(pm.GraphError, match=r"couple to \[0, 2\]; give `spin`"):
        pm.MolGraph(
            symbols=list("CHHHCHHH"),
            bonds=[(0, 1), (0, 2), (0, 3), (4, 5), (4, 6), (4, 7)],
            fragments=[
                _fragment([0, 1, 2, 3], spin=1),
                _fragment([4, 5, 6, 7], spin=1),
            ],
        )


@pytest.mark.parametrize("spin", [1, 3])
def test_mol_graph_fragment_spins_couple_to_totals_of_their_parity(spin: int) -> None:
    """Three doublets (CH3 + H + CH3) couple to 1 or 3, never 0: a doublet is left."""
    g = pm.MolGraph(
        symbols=list("CHHHHCHHH"),
        bonds=[(0, 1), (0, 2), (0, 3), (5, 6), (5, 7), (5, 8)],
        spin=spin,
        fragments=[
            _fragment([0, 1, 2, 3], spin=1),
            _fragment([4], spin=1),
            _fragment([5, 6, 7, 8], spin=1),
        ],
    )
    assert g.spin == spin


def test_charge_is_the_sum_of_the_fragment_charges() -> None:
    """Given fragments, an omitted charge is their sum (CH3+ + O2-)."""
    g = pm.MolGraph(
        **CH3_O2,
        fragments=[_fragment([0, 1, 2, 3], charge=1), _fragment([4, 5], -1, spin=1)],
    )
    assert (g.charge, g.spin) == (0, 1)
    cation = pm.MolGraph(
        **CH3_O2,
        fragments=[_fragment([0, 1, 2, 3], charge=1), _fragment([4, 5], spin=2)],
    )
    assert (cation.charge, cation.spin) == (1, 2)


@pytest.mark.parametrize(
    ("fields", "match"),
    [
        (  # O4 and O5 in different fragments
            {"fragments": [_fragment([0, 1, 2, 3, 4], spin=1), _fragment([5], spin=0)]},
            "must be the connected pieces",
        ),
        ({"fragments": [_fragment([0, 1, 2, 3], spin=1)]}, "connected pieces"),
        (  # O2 with an odd spin
            {
                "spin": 1,
                "fragments": [
                    _fragment([0, 1, 2, 3], spin=1),
                    _fragment([4, 5], spin=1),
                ],
            },
            "spin 1 has the wrong parity",
        ),
        (
            {
                "charge": 1,
                "spin": 2,
                "fragments": [
                    _fragment([0, 1, 2, 3], spin=1),
                    _fragment([4, 5], spin=2),
                ],
            },
            "don't sum to the charge 1",
        ),
        (
            {
                "spin": 5,
                "fragments": [
                    _fragment([0, 1, 2, 3], spin=1),
                    _fragment([4, 5], spin=2),
                ],
            },
            r"couple to \[1, 3\], not 5",
        ),
        (
            {"fragments": [_fragment([0, 1, 2, 3], spin=1), _fragment([4, 5, 6])]},
            "outside 0 to 5",
        ),
    ],
)
def test_bad_fragments_raise(fields: dict[str, Any], match: str) -> None:
    """Fragments must be the connected pieces, with the totals' charge and spin."""
    with pytest.raises(pm.GraphError, match=match):
        pm.StereoMolGraph(**CH3_O2, **fields)


@pytest.mark.parametrize(
    ("fragment", "match"),
    [
        ({"atoms": [], "charge": 0, "spin": 0}, "no atoms"),
        ({"atoms": [0, 0], "charge": 0, "spin": 0}, "list an atom twice"),
        ({"atoms": [0], "charge": 0, "spin": -1}, "greater than or equal to 0"),
        ({"atoms": [0]}, "Field required"),
    ],
)
def test_bad_fragment_raises(fragment: dict[str, Any], match: str) -> None:
    """A fragment has atoms, each once, and gives its charge and spin."""
    with pytest.raises(pm.GraphError, match=match):
        pm.Fragment(**fragment)


@pytest.mark.parametrize("cls", TYPES)
def test_type_is_the_class_name(cls: type[AnyGraph]) -> None:
    """`type` defaults to the class name, and no other value is accepted (P31)."""
    assert cls(symbols=["H", "H"], bonds=[(0, 1)]).type == cls.__name__
    with pytest.raises(pm.GraphError, match="type"):
        cls(type="Graph", symbols=["H", "H"], bonds=[(0, 1)])  # ty: ignore[invalid-argument-type]


def test_fields_of_another_type_are_rejected() -> None:
    """extra="forbid": a MolGraph has no `breaking`, a ReactionGraph no stereo."""
    with pytest.raises(pm.GraphError, match="breaking"):
        pm.MolGraph(**CHIRAL, breaking=[])  # ty: ignore[unknown-argument]
    with pytest.raises(pm.GraphError, match="atom_stereo"):
        pm.ReactionGraph(**CHIRAL, atom_stereo=[TET])  # ty: ignore[unknown-argument]


def test_constructor_sorts_bonds_and_stereo() -> None:
    """Bonds become sorted pairs i < j in sorted order; LS are sorted by site.

    In a reaction graph, atom-site changes come before bond-site changes (P31).
    """
    g = pm.StereoMolGraph(
        symbols=list("CCFHFH"),
        bonds=[(5, 1), (4, 1), (3, 0), (2, 0), (1, 0)],
        spin=0,
        atom_stereo=[
            pm.Tetrahedral(atoms=(1, 0, 4, 5, None)),
            pm.Tetrahedral(atoms=(0, None, 3, 1, 2)),
        ],
        bond_stereo=[pm.PlanarBond(atoms=(4, 5, 1, 0, 3, 2), parity=0)],
    )
    assert g.bonds == ((0, 1), (0, 2), (0, 3), (1, 4), (1, 5))
    assert [pm.site(ls) for ls in g.atom_stereo] == [0, 1]
    assert [pm.site(ls) for ls in g.bond_stereo] == [(0, 1)]

    # CH2=CH-CH3 → CH3-CH=CH2 (made-up, to have one atom and one bond change)
    rxn = pm.StereoReactionGraph(
        symbols=list("CCCHHHHHH"),
        bonds=[(0, 1), (0, 3), (0, 4), (1, 5), (2, 6), (2, 7), (2, 8), (1, 2)],
        spin=0,
        stereo_changes=[
            pm.StereoChange(
                reactant=pm.PlanarBond(atoms=(3, 4, 0, 1, 2, 5), parity=0),
                product=pm.PlanarBond(atoms=(3, 4, 0, 1, 5, 2), parity=0),
            ),
            pm.StereoChange(reactant=pm.Tetrahedral(atoms=(2, 1, 6, 7, 8), parity=1)),
        ],
    )
    assert [type(c.reactant) for c in rxn.stereo_changes] == [
        pm.Tetrahedral,
        pm.PlanarBond,
    ]


def test_graphs_are_frozen_and_hashable() -> None:
    """No assignment; equal graphs hash equal and work as dict keys."""
    g = pm.MolGraph(symbols=["H", "H"], bonds=[(0, 1)])
    with pytest.raises(ValidationError, match="frozen"):
        g.spin = 2  # ty: ignore[invalid-assignment]
    assert {g: 1}[pm.MolGraph(symbols=["H", "H"], bonds=[(1, 0)])] == 1


def test_graphs_pickle() -> None:
    """Graphs can be sent between processes."""
    g = _sn2(stereo_changes=[pm.StereoChange(reactant=TET)])
    assert pickle.loads(pickle.dumps(g)) == g  # noqa: S301  our own bytes


def test_numpy_input_coerces_to_int() -> None:
    """A numpy bond array and np.int64 atoms give the same graph as ints (lax mode)."""
    ints = pm.StereoMolGraph(**CHIRAL, atom_stereo=[TET])
    arrays = pm.StereoMolGraph(
        symbols=np.array(CHIRAL["symbols"]),
        bonds=np.array(CHIRAL["bonds"]),
        charge=np.int64(0),  # ty: ignore[invalid-argument-type]  numpy ints coerce
        atom_stereo=[pm.Tetrahedral(atoms=tuple(np.arange(5)), parity=1)],  # ty: ignore[invalid-argument-type]
    )
    assert arrays == ints
    assert hash(arrays) == hash(ints)
    assert type(arrays.bonds[0][0]) is int
    assert type(arrays.charge) is int


def test_constructor_errors_are_graph_errors_with_only_the_messages() -> None:
    """A constructor raises GraphError with the messages alone, one per line.

    No pydantic framing ("1 validation error for ...", "Value error, "); a type error
    names its field. The ValidationError is kept as the cause.
    """
    with pytest.raises(pm.GraphError) as info:
        pm.MolGraph(symbols=["O", "O"], bonds=[(0, 1)])
    assert (
        str(info.value) == "The graph's unused valence allows spins [0, 2]; give `spin`"
    )
    assert isinstance(info.value.__cause__, ValidationError)
    with pytest.raises(pm.GraphError) as info:
        pm.MolGraph(symbols=["Q"], bonds=[(0, 0)], spin="x")
    assert str(info.value).splitlines() == [
        "Unknown element symbols: ['Q']",
        "The bond (0, 0) joins an atom to itself",
        "spin: Input should be a valid integer, unable to parse string as an integer",
    ]


def _bare(symbols: str, bonds: list[tuple[int, int]], **fields: Any) -> dict[str, Any]:  # noqa: ANN401
    return {"symbols": _symbols(symbols), "bonds": bonds, **fields}


CH3 = _bare("CHHH", [(0, 1), (0, 2), (0, 3)])
ETHANE = _bare("CCHHHHHH", [(0, 1), (0, 2), (0, 3), (0, 4), (1, 5), (1, 6), (1, 7)])


@pytest.mark.parametrize("cls", TYPES)
@pytest.mark.parametrize(
    ("fields", "spin"),
    [(ETHANE, 0), (CH3, 1), (_bare("", []), 0)],
)
def test_constructors_infer_the_spin_when_the_unused_valence_allows_one(
    cls: type[AnyGraph], fields: dict[str, Any], spin: int
) -> None:
    """Without `spin`, an unused valence of 0 or 1 is the spin (ADR 0001)."""
    assert cls(**fields).spin == spin


@pytest.mark.parametrize("cls", TYPES)
@pytest.mark.parametrize(
    "fields",
    [
        _bare("OO", [(0, 1)]),
        _bare("CHH", [(0, 1), (0, 2)]),
        _bare("CCHHHH", [(0, 1), (0, 2), (0, 3), (1, 4), (1, 5)]),
        {**CH3, "charge": 1},  # u depends on where the charge is
        _bare("SFFF", [(0, 1), (0, 2), (0, 3)]),  # S beyond its lowest valence
    ],
    ids=["O-O", "CH2", "ethylene", "CH3+", "SF3"],
)
def test_spin_is_required_unless_one_value_is_possible(
    cls: type[AnyGraph], fields: dict[str, Any]
) -> None:
    """An unused valence of 2 or more, a charge or a hypervalent atom needs `spin`."""
    with pytest.raises(pm.GraphError, match="give `spin`"):
        cls(**fields)


@pytest.mark.parametrize("cls", MOL_TYPES)
@pytest.mark.parametrize(
    ("fields", "spins"),
    [
        (_bare("OHH", [(1, 2)], spin=2), [2, 0]),
        ({**CH3_O2, "spin": 3}, [1, 2]),
        (_bare("CHHHH", [(0, 1), (0, 2), (0, 3)]), [1, 1]),  # CH3 + H: spin 0 or 2
    ],
    ids=["O+H2", "CH3+O2", "CH3+H"],
)
def test_pieces_without_fragments_get_the_one_assignment_that_fits(
    cls: type[pm.MolGraph | pm.StereoMolGraph],
    fields: dict[str, Any],
    spins: list[int],
) -> None:
    """Each piece is neutral and allows the spins of its unused valence (ADR 0001).

    The fragments are filled in when one assignment fits the total: O (0 or 2) + H2
    (0) with spin 2, CH3 (1) + O2 (0 or 2) with spin 3; CH3 + H are 1 and 1 whatever
    the total, but the total itself is still needed.
    """
    if "spin" not in fields:
        with pytest.raises(pm.GraphError, match=r"\[0, 2\]; give `spin`"):
            cls(**fields)
        fields = {**fields, "spin": 0}
    gra = cls(**fields)
    assert [(f.charge, f.spin) for f in gra.fragments] == [(0, s) for s in spins]


@pytest.mark.parametrize(
    ("fields", "match"),
    [
        ({}, r"\[1, 3\]; give `spin`"),
        ({"spin": 1}, "With spin 1.*give `fragments`"),
        ({"charge": 1, "spin": 2}, "charge 1.*give `fragments`"),
        ({"spin": 5}, r"allows spins \[1, 3\], not 5"),
    ],
    ids=["no-spin", "O2-0-or-2", "charged", "too-high"],
)
def test_pieces_without_fragments_raise_unless_one_assignment_fits(
    fields: dict[str, Any], match: str
) -> None:
    """CH3 + O2 without fragments raises unless the spin fixes them (ADR 0001).

    It allows totals 1 and 3; with 1, O2 could be 0 or 2; a charge's piece isn't fixed;
    5 is beyond what the pieces allow.
    """
    with pytest.raises(pm.GraphError, match=match):
        pm.MolGraph(**CH3_O2, **fields)


REACTION_TYPES = (pm.ReactionGraph, pm.StereoReactionGraph)
CH3_CH3 = _bare(  # CH3 + CH3 → C2H6: C0, C4 and their H
    "CHHHCHHH",
    [(0, 1), (0, 2), (0, 3), (0, 4), (4, 5), (4, 6), (4, 7)],
    forming=[(0, 4)],
    reactant_fragments=[
        _fragment([0, 1, 2, 3], spin=1),
        _fragment([4, 5, 6, 7], spin=1),
    ],
)
CH3_HO2 = _bare(  # CH3 + HO2 → CH3O + OH: C0, O4, O5, H6
    "CHHHOOH",
    [(0, 1), (0, 2), (0, 3), (0, 4), (4, 5), (5, 6)],
    forming=[(0, 4)],
    breaking=[(4, 5)],
    reactant_fragments=[_fragment([0, 1, 2, 3], spin=1), _fragment([4, 5, 6], spin=1)],
    product_fragments=[_fragment([0, 1, 2, 3, 4], spin=1), _fragment([5, 6], spin=1)],
)
NH3_H = _bare(  # NH3 + H+ → NH4+: N0, H4 added
    "NHHHH",
    [(0, 1), (0, 2), (0, 3), (0, 4)],
    forming=[(0, 4)],
    reactant_fragments=[_fragment([0, 1, 2, 3]), _fragment([4], 1)],
)


@pytest.mark.parametrize("cls", REACTION_TYPES)
def test_reaction_spin_is_the_one_value_both_sides_allow(
    cls: type[pm.ReactionGraph | pm.StereoReactionGraph],
) -> None:
    """CH3 + CH3 allows 0 or 2 and C2H6 0; CH3 + HO2 and CH3O + OH both 0 or 2.

    NH4+'s unused valence fixes nothing (a charge, N beyond its lowest valence), so
    NH3 + H+ fixes the spin alone.
    """
    assert cls(**CH3_CH3).spin == 0
    with pytest.raises(pm.GraphError, match=r"side.s .* \[0, 2\]; give `spin`"):
        cls(**CH3_HO2)
    assert cls(**CH3_HO2, spin=2).spin == 2
    assert (cls(**NH3_H).charge, cls(**NH3_H).spin) == (1, 0)


@pytest.mark.parametrize("cls", REACTION_TYPES)
def test_reaction_sides_without_fragments_are_read_as_pieces(
    cls: type[pm.ReactionGraph | pm.StereoReactionGraph],
) -> None:
    """Bare CH3 + CH3 → C2H6: reactants (0, 1) and (0, 1), spin 0 (ADR 0001).

    Bare CH3 + HO2 → CH3O + OH allows 0 or 2 on both sides, so it needs `spin`.
    """
    bare = {k: v for k, v in CH3_CH3.items() if k != "reactant_fragments"}
    gra = cls(**bare)
    assert gra.spin == 0
    assert [(f.charge, f.spin) for f in gra.reactant_fragments] == [(0, 1), (0, 1)]
    (product,) = gra.product_fragments
    assert (product.atoms, product.charge, product.spin) == (tuple(range(8)), 0, 0)
    bare = {k: v for k, v in CH3_HO2.items() if not k.endswith("_fragments")}
    with pytest.raises(pm.GraphError, match=r"\[0, 2\]; give `spin`"):
        cls(**bare)
    assert [f.spin for f in cls(**bare, spin=2).product_fragments] == [1, 1]


def test_spin_is_validated() -> None:
    """A spin of the wrong parity, above the unused valence, or negative is invalid.

    CH3 with spin 0 or 3 fails; O-O allows 0 and 2.
    """
    ch3: dict[str, Any] = {"symbols": list("CHHH"), "bonds": [(0, 1), (0, 2), (0, 3)]}
    with pytest.raises(pm.GraphError, match="parity"):
        pm.MolGraph(**ch3, spin=0)
    with pytest.raises(pm.GraphError, match=r"allows spins \[1\], not 3"):
        pm.MolGraph(**ch3, spin=3)
    assert pm.MolGraph(symbols=["O", "O"], bonds=[(0, 1)], spin=2).spin == 2
    with pytest.raises(pm.GraphError, match="greater than or equal to 0"):
        pm.MolGraph(symbols=["H", "H"], bonds=[(0, 1)], spin=-2)


def test_symbols_must_be_elements() -> None:
    """An unknown symbol, a bare string or a non-string fails."""
    with pytest.raises(pm.GraphError, match="Unknown element"):
        pm.MolGraph(symbols=["H", "Q"], bonds=[(0, 1)])
    with pytest.raises(pm.GraphError, match="tuple"):
        pm.MolGraph(symbols="Cl", bonds=[])
    with pytest.raises(pm.GraphError, match="string"):
        pm.MolGraph(symbols=["H", 1], bonds=[(0, 1)])  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize(
    ("bonds", "match"),
    [
        pytest.param([(0, 3)], "outside", id="atom-out-of-range"),
        pytest.param([(-1, 0)], "negative", id="negative-atom"),
        pytest.param([(1, 1)], "itself", id="self-bond"),
        pytest.param([(0, 1), (1, 0)], "twice", id="bond-twice"),
        pytest.param([(0, 1, 2)], "at most 2", id="triple"),
        pytest.param([1], "tuple", id="not-a-pair"),
    ],
)
def test_bad_bonds_raise(bonds: list[tuple[int, int]], match: str) -> None:
    """A bond is a pair of ints joining two different atoms of the graph, once."""
    with pytest.raises(pm.GraphError, match=match):
        pm.MolGraph(symbols=["H", "H", "H"], bonds=bonds, spin=1)


@pytest.mark.parametrize("cls", [pm.ReactionGraph, pm.StereoReactionGraph])
@pytest.mark.parametrize("bonds", [[], [(0, 1)], [(1, 2)], [(0, 1), (1, 2)]])
def test_breaking_and_forming_are_added_to_bonds(
    cls: type[pm.ReactionGraph | pm.StereoReactionGraph], bonds: list[pm.AtomPair]
) -> None:
    """`bonds` is every bond: breaking and forming bonds left out of it are added.

    Whichever of them `bonds` repeats, the graph (and so its JSON) is the same.
    """
    g = cls(
        symbols=["H", "H", "H"],
        bonds=bonds,
        reactant_fragments=[_fragment([0, 1]), _fragment([2], spin=1)],
        product_fragments=[_fragment([0], spin=1), _fragment([1, 2])],
        breaking=[(0, 1)],
        forming=[(2, 1)],
    )
    assert (g.bonds, g.breaking, g.forming) == (((0, 1), (1, 2)), ((0, 1),), ((1, 2),))


def test_breaking_and_forming_are_disjoint() -> None:
    """A bond is breaking or forming, not both, and is listed once."""
    with pytest.raises(pm.GraphError, match="both breaking and forming"):
        pm.ReactionGraph(
            symbols=["H", "H"], bonds=[(0, 1)], breaking=[(0, 1)], forming=[(1, 0)]
        )
    with pytest.raises(pm.GraphError, match="twice"):
        pm.ReactionGraph(symbols=["H", "H"], bonds=[(0, 1)], forming=[(0, 1), (1, 0)])


# LS validation (P30)


@pytest.mark.parametrize(
    ("graph", "ls"),
    [
        pytest.param(
            {
                **CHIRAL,
                "bonds": CHIRAL["bonds"][:-1],
                "spin": 0,
                "fragments": [
                    pm.Fragment(atoms=(0, 1, 2, 3), charge=0, spin=1),
                    pm.Fragment(atoms=(4,), charge=0, spin=1),
                ],
            },
            TET,
            id="Tetrahedral-unbonded",
        ),
        pytest.param(
            CHIRAL, pm.Tetrahedral(atoms=(0, 1, 2, 3, None), parity=1), id="Tetrahedral"
        ),
        pytest.param(
            CHIRAL,
            pm.SquarePlanar(atoms=(0, 1, 2, 3, None), parity=0),
            id="SquarePlanar",
        ),
        pytest.param(
            ETHYLENE,
            pm.PlanarBond(atoms=(2, None, 0, 1, 4, 5), parity=0),
            id="PlanarBond",
        ),
    ],
)
def test_ls_must_list_exactly_the_sites_neighbours(
    graph: dict[str, Any], ls: pm.Stereo
) -> None:
    """A species LS lists exactly its site's neighbours, all bonded."""
    with pytest.raises(pm.GraphError, match="neighbours"):
        pm.with_stereo(pm.StereoMolGraph(**graph), ls)


def test_ls_atoms_must_be_in_the_graph() -> None:
    """Every atom an LS lists is in the graph."""
    with pytest.raises(pm.GraphError, match="not in the graph"):
        pm.StereoMolGraph(
            **CHIRAL, atom_stereo=[pm.Tetrahedral(atoms=(0, 1, 2, 3, 9), parity=1)]
        )


def test_chain_must_be_a_path_of_degree_two() -> None:
    """A hand-built allene CH2=C=CH2."""
    pm.StereoMolGraph(**ALLENE, bond_stereo=[ALLENE_LS])
    symbols, bonds = ALLENE["symbols"], ALLENE["bonds"]

    # An inner atom with a third neighbour
    with pytest.raises(pm.GraphError, match="two neighbours"):
        pm.StereoMolGraph(
            symbols=[*symbols, "H"], bonds=[*bonds, (1, 7)], bond_stereo=[ALLENE_LS]
        )

    # A chain that isn't a path of bonds
    with pytest.raises(pm.GraphError, match="path"):
        pm.StereoMolGraph(
            symbols=symbols,
            bonds=[b for b in bonds if b != (1, 2)],
            bond_stereo=[ALLENE_LS],
        )


def test_two_ls_on_one_site_raises() -> None:
    """Each site has at most one LS."""
    with pytest.raises(pm.GraphError, match="Two LS"):
        pm.StereoMolGraph(**CHIRAL, atom_stereo=[TET, pm.invert(TET)])


def test_reaction_ls_uses_the_bonds_of_its_side() -> None:
    """An unchanged LS holds on both sides; a change's slots on their own side."""
    _sn2()

    # The reacting centre can't be unchanged: its neighbours differ between sides
    with pytest.raises(pm.GraphError, match="neighbours"):
        _sn2(atom_stereo=[TET])

    # As a change, each slot uses its side; the TS slot needs only bonded atoms
    _sn2(
        stereo_changes=[
            pm.StereoChange(
                reactant=TET,
                product=pm.Tetrahedral(atoms=(0, 1, 2, 4, 5), parity=-1),
                ts=pm.Tetrahedral(atoms=(0, 1, 2, 4, None)),
            )
        ]
    )

    # The forming bond isn't on the reactant side
    with pytest.raises(pm.GraphError, match="neighbours"):
        _sn2(
            stereo_changes=[
                pm.StereoChange(
                    reactant=pm.Tetrahedral(atoms=(0, 1, 2, 4, 5), parity=1)
                )
            ]
        )


def test_trigonal_bipyramidal_ts_slot() -> None:
    """The SN2 TS centre is five-coordinate: a TrigonalBipyramidal in the TS slot."""
    tbp = pm.TrigonalBipyramidal(atoms=(0, 3, 5, 1, 2, 4), parity=1)
    ts = _sn2(
        stereo_changes=[
            pm.StereoChange(
                reactant=TET,
                product=pm.Tetrahedral(atoms=(0, 1, 2, 4, 5), parity=-1),
                ts=tbp,
            )
        ]
    )
    change = pm.stereo_at(ts, 0)
    assert isinstance(change, pm.StereoChange)
    assert change.ts == tbp
    assert pm.from_json(pm.to_json(ts)) == ts


def test_site_is_unchanged_or_changing_not_both() -> None:
    """A site is in the plain LS or the changes, not both."""
    with pytest.raises(pm.GraphError, match="both unchanged and changing"):
        pm.StereoReactionGraph(
            **CHIRAL,
            atom_stereo=[TET],
            stereo_changes=[pm.StereoChange(reactant=TET, product=pm.invert(TET))],
        )


def test_two_changes_on_one_site_raises() -> None:
    """Each site changes at most once."""
    change = pm.StereoChange(reactant=TET)
    with pytest.raises(pm.GraphError, match="Two changes"):
        _sn2(stereo_changes=[change, change])


# Functions


def test_stereo_at() -> None:
    """The LS or change at a site, or None; a bond site in either order."""
    ethylene = pm.StereoMolGraph(**ETHYLENE, bond_stereo=[PLANAR])
    assert pm.stereo_at(ethylene, (1, 0)) == PLANAR
    assert pm.stereo_at(ethylene, 0) is None

    change = pm.StereoChange(reactant=TET)
    assert pm.stereo_at(_sn2(stereo_changes=[change]), 0) == change


def test_with_stereo_adds_or_replaces() -> None:
    """Each item adds or replaces the LS at its site, leaving the old graph alone.

    Two items on one site raise.
    """
    g = pm.StereoMolGraph(**CHIRAL)
    new = pm.with_stereo(g, TET)
    assert pm.stereo_at(new, 0) == TET
    assert pm.stereo_at(g, 0) is None
    assert pm.stereo_at(pm.with_stereo(new, pm.invert(TET)), 0) == pm.invert(TET)

    ethylene = pm.StereoMolGraph(**ETHYLENE)
    tet = pm.Tetrahedral(atoms=(0, 1, 2, 3, None))
    both = pm.with_stereo(ethylene, PLANAR, tet)
    assert (both.atom_stereo, both.bond_stereo) == ((tet,), (PLANAR,))
    assert pm.with_stereo(both) == both
    with pytest.raises(pm.GraphError, match="Two LS"):
        pm.with_stereo(ethylene, PLANAR, pm.invert(PLANAR))


def test_with_stereo_promotes_and_swaps_ls_and_change() -> None:
    """A plain graph gets its stereo type; an LS and a change replace each other."""
    assert pm.with_stereo(pm.MolGraph(**CHIRAL), TET) == pm.StereoMolGraph(
        **CHIRAL, atom_stereo=[TET]
    )
    change = pm.StereoChange(reactant=TET)
    assert pm.with_stereo(pm.ReactionGraph(**SN2), change) == _sn2(
        stereo_changes=[change]
    )

    g = pm.StereoReactionGraph(**CHIRAL, atom_stereo=[TET])
    inversion = pm.StereoChange(reactant=TET, product=pm.invert(TET))
    new = pm.with_stereo(g, inversion)
    assert (new.atom_stereo, new.stereo_changes) == ((), (inversion,))
    assert pm.with_stereo(new, TET) == g


def test_with_stereo_validates() -> None:
    """The new graph is checked like any other; items of the wrong kind raise."""
    with pytest.raises(pm.GraphError, match="neighbours"):
        pm.with_stereo(
            pm.StereoMolGraph(**CHIRAL), pm.Tetrahedral(atoms=(0, 1, 2, 3, None))
        )
    with pytest.raises(TypeError, match="takes no StereoChange"):
        pm.with_stereo(pm.MolGraph(**CHIRAL), pm.StereoChange(reactant=TET))  # ty: ignore[no-matching-overload]
    with pytest.raises(TypeError, match="Expected an LS or a StereoChange"):
        pm.with_stereo(pm.MolGraph(**CHIRAL), 0)  # ty: ignore[no-matching-overload]


def test_remove_stereo() -> None:
    """remove_stereo removes an LS or a change, and raises KeyError if none."""
    g = pm.StereoMolGraph(**CHIRAL, atom_stereo=[TET])
    assert pm.remove_stereo(g, 0) == pm.StereoMolGraph(**CHIRAL)
    with pytest.raises(KeyError):
        pm.remove_stereo(g, 1)

    ethylene = pm.StereoMolGraph(**ETHYLENE, bond_stereo=[PLANAR])
    assert pm.remove_stereo(ethylene, (1, 0)) == pm.StereoMolGraph(**ETHYLENE)

    srg = _sn2(stereo_changes=[pm.StereoChange(reactant=TET)])
    assert pm.remove_stereo(srg, 0) == _sn2()


def test_neighbors() -> None:
    """Sorted neighbours, through breaking and forming bonds too."""
    assert pm.neighbors(pm.MolGraph(**CHIRAL), 0) == (1, 2, 3, 4)
    assert pm.neighbors(pm.MolGraph(**CHIRAL), 1) == (0,)
    assert pm.neighbors(_sn2(), 0) == (1, 2, 3, 4, 5)
    assert pm.neighbors(_sn2(), 5) == (0,)
    with pytest.raises(IndexError):
        pm.neighbors(pm.MolGraph(**CHIRAL), 5)


def test_is_determined() -> None:
    """Every LS determined, except that a change's TS slot may be undetermined."""
    assert not pm.is_determined(
        pm.StereoMolGraph(**CHIRAL, atom_stereo=[pm.Tetrahedral(atoms=(0, 1, 2, 3, 4))])
    )
    assert pm.is_determined(pm.StereoMolGraph(**CHIRAL, atom_stereo=[TET]))

    ts = pm.Tetrahedral(atoms=(0, 1, 2, 4, None))
    assert pm.is_determined(_sn2(stereo_changes=[pm.StereoChange(reactant=TET, ts=ts)]))
    product = pm.Tetrahedral(atoms=(0, 1, 2, 4, 5))
    assert not pm.is_determined(_sn2(stereo_changes=[pm.StereoChange(product=product)]))


def test_repr_leaves_out_one_fragment() -> None:
    """The repr has `fragments` only when there are several, like the JSON."""
    assert "fragments" not in repr(pm.from_smiles("[CH3]"))
    assert "fragments" in repr(pm.from_smiles("[CH3].[CH3]", spin=0))
