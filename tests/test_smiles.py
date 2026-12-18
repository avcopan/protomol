"""Tests for from_smiles."""

import re
import warnings
from typing import Any

import pytest

import protomol as pm


def _undetermined_sites(g: pm.StereoMolGraph) -> list[int | tuple[int, int]]:
    return [pm.site(ls) for ls in (*g.atom_stereo, *g.bond_stereo) if ls.parity is None]


@pytest.mark.parametrize(
    ("smiles", "charge", "spin"),
    [
        ("C", 0, 0),
        ("[CH3]", 0, 1),
        ("O=O", 0, 0),
        ("[OH]", 0, 1),
        ("[NH4+]", 1, 0),
        ("C=C[CH2]", 0, 1),
    ],
)
def test_default_charge_and_spin(smiles: str, charge: int, spin: int) -> None:
    """Charge is the formal charges' sum; spin the one the drawn radicals allow."""
    g = pm.from_smiles(smiles)
    assert (g.charge, g.spin) == (charge, spin)


def test_explicit_charge() -> None:
    """An explicit charge is checked and used."""
    assert pm.from_smiles("[NH4+]", charge=1).charge == 1


@pytest.mark.parametrize(
    ("smiles", "spin", "spins"),
    [
        ("[CH2]", 0, [0]),
        ("[CH2]", 2, [2]),
        ("[O]", 2, [2]),
        ("[CH2][CH2]", 0, [0]),
        ("[CH3].[O][O]", 3, [1, 2]),
    ],
)
def test_drawn_radicals_are_the_unused_valence_not_the_spin(
    smiles: str, spin: int, spins: list[int]
) -> None:
    """A fragment with u drawn radicals allows u, u - 2, ... (ADR 0001).

    So `[CH2]` and `[O]` need `spin`, which then fixes the fragment spins.
    """
    if len(spins) == 1:
        with pytest.raises(pm.GraphError, match=r"allow spins \[0, 2\]; give `spin`"):
            pm.from_smiles(smiles)
    g = pm.from_smiles(smiles, spin=spin)
    assert [f.spin for f in g.fragments] == spins


def test_fragments_as_drawn() -> None:
    """Each fragment has its formal charges, and the spin its radicals allow."""
    g = pm.from_smiles("[CH3].[O][O]", spin=3)
    assert g.fragments == (
        pm.Fragment(atoms=(0, 3, 4, 5), charge=0, spin=1),
        pm.Fragment(atoms=(1, 2), charge=0, spin=2),
    )
    ions = pm.from_smiles("[CH3+].[CH3-]")
    assert [(f.charge, f.spin) for f in ions.fragments] == [(1, 0), (-1, 0)]
    assert (ions.charge, ions.spin) == (0, 0)


@pytest.mark.parametrize(
    ("smiles", "spins"),
    [("[CH2].[H][H]", [0, 0]), ("[H][H].[CH2]", [0, 0]), ("[CH3].[O][O]", [1, 0])],
)
def test_fragment_spins_override_the_radicals_in_smiles_order(
    smiles: str, spins: list[int]
) -> None:
    """`fragment_spins` gives each fragment's spin, in SMILES order (singlet CH2)."""
    g = pm.from_smiles(smiles, fragment_spins=spins)
    assert [f.spin for f in g.fragments] == spins
    assert g.spin == sum(spins)


def test_fragment_spins_leave_the_total_to_be_inferred() -> None:
    """Two doublets couple to 0 or 2, so `spin` is still required."""
    with pytest.raises(pm.GraphError, match="give `spin`"):
        pm.from_smiles("[CH3].[CH3]", fragment_spins=(1, 1))
    assert pm.from_smiles("[CH3].[CH3]", fragment_spins=(1, 1), spin=2).spin == 2


@pytest.mark.parametrize(
    ("smiles", "kwargs", "match"),
    [
        ("[CH3]", {"spin": 0}, r"allow spins \[1\], not 0"),
        ("[NH4+]", {"charge": 0}, "formal charges"),
        ("CC.[OH]>>C[CH2].O", {}, "reaction SMILES"),
        ("C(C", {}, "parse"),
        ("[CH2].[H][H]", {"fragment_spins": [0]}, "1 fragment spins given for 2"),
        ("C1.C1", {"fragment_spins": [0, 0]}, "2 fragment spins given for 1"),  # ethane
        ("[CH3]", {"fragment_spins": [3]}, r"radicals allow spins \[1\], not 3"),
        ("[CH3]", {"spin": 3}, r"drawn radicals allow spins \[1\], not 3"),
        ("[CH2].[CH2]", {"spin": 2}, "give `fragment_spins`"),
    ],
)
def test_bad_smiles_raises(smiles: str, kwargs: dict[str, Any], match: str) -> None:
    """A spin or charge the SMILES doesn't allow or settle, a reaction SMILES: raise.

    Fragment spins must be one per fragment, each one its radicals allow.
    """
    with pytest.raises(pm.GraphError, match=match):
        pm.from_smiles(smiles, **kwargs)


def test_a_spin_the_drawing_lacks_says_to_draw_it() -> None:
    """O=O with spin 2 raises, though the bonds allow it: draw [O][O] (ADR 0001)."""
    match = r"`O=O` is drawn with spins \[0\], not 2; draw the unpaired electrons"
    with pytest.raises(pm.GraphError, match=match):
        pm.from_smiles("O=O", spin=2)


def test_a_fragment_spin_the_drawing_lacks_says_to_draw_it() -> None:
    """A fragment spin O=O's bonds allow but its drawing doesn't: draw it (ADR 0001)."""
    match = r"Fragment \(1, 2\) is drawn with spins \[0\], not 2; draw the unpaired"
    with pytest.raises(pm.GraphError, match=match):
        pm.from_smiles("[CH3].O=O", fragment_spins=[1, 2])


def test_a_total_no_drawn_assignment_fits_says_to_draw_it() -> None:
    """No connectivity fallback: [CH3].O=O allows only 1 as drawn (ADR 0001)."""
    match = r"`\[CH3\]\.O=O` is drawn with spins \[1\], not 3; draw the unpaired"
    with pytest.raises(pm.GraphError, match=match):
        pm.from_smiles("[CH3].O=O", spin=3)


def test_atoms_in_smiles_order() -> None:
    """Heavy atoms in SMILES order, then implicit H by parent atom, fragments too."""
    g = pm.from_smiles("OCN")
    assert g.symbols == ("O", "C", "N", "H", "H", "H", "H", "H")
    parents = [pm.neighbors(g, h)[0] for h in range(3, 8)]
    assert parents == [0, 1, 1, 2, 2]
    g = pm.from_smiles("CC.[OH]")
    assert g.symbols[:3] == ("C", "C", "O")
    assert (g.charge, g.spin) == (0, 1)


def test_bracket_h_keeps_its_position() -> None:
    """A [H] written in the SMILES keeps its place (stereomol's index rule)."""
    g = pm.from_smiles("[H]OC")
    assert g.symbols == ("H", "O", "C", "H", "H", "H")
    assert pm.neighbors(g, 0) == (1,)
    g = pm.from_smiles("C[C@@]([H])(O)F")
    assert g.symbols[2] == "H"
    assert pm.neighbors(g, 2) == (1,)


@pytest.mark.parametrize("smiles", ["C", "CC", "C=C", "N", "CC=O", "C1CC1", "c1ccccc1"])
def test_trivial_sites_are_filled(smiles: str) -> None:
    """Sites whose configurations give one graph are filled."""
    assert pm.is_determined(pm.from_smiles(smiles))


def test_meso_centres_stay_undetermined() -> None:
    """Each centre of 2,3-butanediol is stereogenic on its own."""
    assert _undetermined_sites(pm.from_smiles("CC(O)C(C)O")) == [1, 3]


# Cumulated chains (P92)


def _from_smiles_quietly(smiles: str) -> pm.StereoMolGraph:
    """from_smiles, failing on any warning (no chain LS may reach stereomolgraph)."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return pm.from_smiles(smiles)


@pytest.mark.parametrize(
    ("smiles", "site", "kind", "chain", "determined"),
    [
        ("C=C=C", (0, 2), pm.AtropBond, (1,), True),  # allene: trivial
        ("CC=C=CC", (1, 3), pm.AtropBond, (2,), False),
        ("CC=C=C=CC", (1, 4), pm.PlanarBond, (2, 3), False),  # butatriene
        ("CC=C=C=C=CC", (1, 5), pm.AtropBond, (2, 3, 4), False),  # pentatetraene
    ],
)
def test_chain_ls(
    smiles: str,
    site: tuple[int, int],
    kind: type[pm.AtropBond | pm.PlanarBond],
    chain: tuple[int, ...],
    *,
    determined: bool,
) -> None:
    """A cumulated chain gets one LS between its ends: an even chain an AtropBond."""
    g = _from_smiles_quietly(smiles)
    assert len(g.bond_stereo) == 1
    ls = pm.stereo_at(g, site)
    assert isinstance(ls, kind)
    assert ls.chain == chain
    assert (ls.parity is not None) is determined


@pytest.mark.parametrize(
    ("smiles", "cis"),
    [
        ("C/C=C=C=C/C", False),
        ("C\\C=C=C=C\\C", False),
        ("C/C=C=C=C\\C", True),
        ("C(/C)=C=C=C/C", True),  # a substituent written after its end
        ("F/C(C)=C=C=C/C", False),  # F trans to the far CH3
    ],
)
def test_cumulene_directions_are_read(smiles: str, *, cis: bool) -> None:
    r"""`/` and `\` across a cumulene give cis or trans, as on a double bond (P92)."""
    g = _from_smiles_quietly(smiles)
    (ls,) = g.bond_stereo
    assert ls.chain
    assert ls.parity == 0
    symbols = [None if i is None else g.symbols[i] for i in ls.atoms]
    near_symbol = "F" if "F" in symbols else "C"
    (near,) = (k for k in (0, 1) if symbols[k] == near_symbol)
    (far,) = (k for k in (4, 5) if symbols[k] == "C")
    assert (far - near == 4) is cis  # parity 0: a is cis to c, b to d
    back = pm.from_geometry(pm.embed(g))
    assert pm.canonical_json(back) == pm.canonical_json(g)


def test_cumulene_directions_on_one_end_leave_it_undetermined() -> None:
    """A `/` on one end only, or on an allene, determines nothing."""
    for smiles in ("C/C=C=C=CC", "C/C=C=C/C"):
        (ls,) = _from_smiles_quietly(smiles).bond_stereo
        assert ls.parity is None, smiles


@pytest.mark.parametrize("smiles", ["C=C=C", "CC=C=CC", "CC=C=C=CC", "C=C=CC=C=C"])
def test_no_per_bond_ls_inside_chain(smiles: str) -> None:
    """Every bond LS is a chain LS, none on a chain's double bonds."""
    g = _from_smiles_quietly(smiles)
    assert g.bond_stereo
    assert all(ls.chain for ls in g.bond_stereo)


def test_two_chains_in_one_graph() -> None:
    """C=C=CC=C=C: two trivial allene axes, (0, 2) and (3, 5)."""
    g = _from_smiles_quietly("C=C=CC=C=C")
    assert [pm.site(ls) for ls in g.bond_stereo] == [(0, 2), (3, 5)]
    assert pm.is_determined(g)


def test_chain_in_a_ring() -> None:
    """Cyclonona-1,2-diene: each end's substituents differ, so it's undetermined."""
    g = _from_smiles_quietly("C1CCCCCC=C=C1")
    assert _undetermined_sites(g) == [(6, 8)]


@pytest.mark.parametrize("smiles", ["CC=C=O", "C=[N+]=[N-]", "O=C=O"])
def test_chain_with_a_bare_end_has_no_ls(smiles: str) -> None:
    """A ketene, diazomethane and CO2: an end without two substituents, so no LS."""
    assert not _from_smiles_quietly(smiles).bond_stereo


def test_ketenimine_axis_has_a_lone_pair_slot() -> None:
    """CC=C=NC: the bent N end has one substituent and a lone pair, as in an imine."""
    g = _from_smiles_quietly("CC=C=NC")
    ls = pm.stereo_at(g, (1, 3))
    assert isinstance(ls, pm.AtropBond)
    assert ls.chain == (2,)
    assert None in ls.atoms
    assert ls.parity is None


@pytest.mark.parametrize("smiles", ["C[N-][N+]#N", "CN=[N+]=[N-]"])
def test_azide_has_no_bond_stereo(smiles: str) -> None:
    """Methyl azide has no E/Z: its N+ is linear, though a resonance form has N=N+."""
    assert not pm.from_smiles(smiles).bond_stereo


def test_reaction_smiles_atoms_follow_map_numbers() -> None:
    """Atom k is the atom with the k-th smallest map number, on both sides."""
    g = pm.from_reaction_smiles("[H:5][O:3][H:1].[H:4]>>[H:5][O:3].[H:1][H:4]")
    assert g.symbols == ("H", "O", "H", "H")
    assert (g.breaking, g.forming) == (((0, 1),), ((0, 2),))


def test_reaction_smiles_stereo_independent_of_smiles_order() -> None:
    """Two writings of the same mapped reaction give the same graph (LS relabelled)."""
    prd = ">>[C:1]([F:2])([Cl:3])[Br:4].[H:5][O:6]"
    rxn1 = "[C@:1]([F:2])([Cl:3])([Br:4])[H:5].[O:6]" + prd
    rxn2 = "[Cl:3][C@@:1]([F:2])([Br:4])[H:5].[O:6]" + prd.replace(
        "[H:5][O:6]", "[O:6][H:5]"
    )
    g1, g2 = (
        pm.from_reaction_smiles(rxn1, spin=2),
        pm.from_reaction_smiles(rxn2, spin=2),
    )
    assert g1 == g2
    assert pm.reactants(g1) == pm.from_smiles("[C@](F)(Cl)(Br)[H].[O]", spin=2)
    (change,) = g1.stereo_changes
    assert change.reactant is not None
    assert change.reactant.parity is not None
    assert change.ts == change.reactant  # still pyramidal at the TS (P70)


O_H2 = "[O:1].[H:2][H:3]>>[O:1][H:2].[H:3]"
CH3_HO2 = (
    "[C:1]([H:2])([H:3])[H:4].[O:5][O:6][H:7]"
    ">>[C:1]([H:2])([H:3])([H:4])[O:5].[O:6][H:7]"
)
CH3_CH3 = (
    "[C:1]([H:2])([H:3])[H:4].[C:5]([H:6])([H:7])[H:8]"
    ">>[C:1]([H:2])([H:3])([H:4])[C:5]([H:6])([H:7])[H:8]"
)
ETHYLENE_TWIST = (  # C=C to the twisted C-C diradical
    "[C:1]([H:2])([H:3])=[C:4]([H:5])[H:6]>>[C:1]([H:2])([H:3])[C:4]([H:5])[H:6]"
)


@pytest.mark.parametrize(
    ("smiles", "spin"),
    [(O_H2, None), (CH3_CH3, 0), (CH3_HO2, None), (ETHYLENE_TWIST, 0)],
    ids=["O+H2", "CH3+CH3", "CH3+HO2", "ethylene-twist"],
)
def test_reaction_smiles_spin_is_the_one_both_sides_allow(
    smiles: str, spin: int | None
) -> None:
    """The drawn radicals allow a set of totals on each side (ADR 0001).

    CH3 + CH3 → C2H6: {0, 2} and {0}; C=C → twisted •C-C•: {0} and {0, 2}. O + H2 →
    OH + H and CH3 + HO2 → CH3O + OH both leave 0 and 2: give `spin`.
    """
    if spin is None:
        with pytest.raises(pm.GraphError, match="give `spin`"):
            pm.from_reaction_smiles(smiles)
        assert pm.from_reaction_smiles(smiles, spin=2).spin == 2
    else:
        assert pm.from_reaction_smiles(smiles).spin == spin


def test_reaction_smiles_spin_the_drawing_lacks_says_to_draw_it() -> None:
    """Ethylene drawn C=C can't be given spin 2: draw its radicals (ADR 0001)."""
    reactants = ETHYLENE_TWIST.split(">>", maxsplit=1)[0]
    match = f"`{re.escape(reactants)}` is drawn with spins \\[0\\], not 2; draw the"
    with pytest.raises(pm.GraphError, match=match):
        pm.from_reaction_smiles(ETHYLENE_TWIST, spin=2)


CH2_H2 = "[C:1]([H:4])[H:5].[H:2][H:3]>>[C:1]([H:2])([H:4])[H:5].[H:3]"


def test_reaction_smiles_fragment_spins_give_the_fragments_spins() -> None:
    """Singlet CH2 + H2 → CH3 + H is a singlet; triplet CH2, a triplet."""
    triplet = pm.from_reaction_smiles(CH2_H2, spin=2)
    assert [f.spin for f in triplet.reactant_fragments] == [2, 0]
    rxn = pm.from_reaction_smiles(CH2_H2, reactant_fragment_spins=(0, 0))
    assert rxn.spin == 0
    assert [f.spin for f in rxn.reactant_fragments] == [0, 0]
    assert [f.spin for f in rxn.product_fragments] == [1, 1]
    with pytest.raises(pm.GraphError, match="1 fragment spins given for 2 fragments"):
        pm.from_reaction_smiles(CH2_H2, product_fragment_spins=(1,))


def test_reaction_smiles_charge() -> None:
    """The charge is the formal charges' sum, and an explicit one is checked."""
    rxn = "[N+:1]([H:2])([H:3])([H:4])[H:5]>>[N:1]([H:2])([H:3])[H:4].[H+:5]"
    assert pm.from_reaction_smiles(rxn).charge == 1
    with pytest.raises(pm.GraphError, match="formal charges"):
        pm.from_reaction_smiles(rxn, charge=0)


@pytest.mark.parametrize(
    ("smiles", "match"),
    [
        ("[H:1][H:2]", "not a reaction SMILES"),
        ("[H:1][H:2]>[O:3]>[H:1].[H:2]", "agents"),
        ("[H:1][H:2]>>[H:1].[H]", "unmapped"),
        ("[CH4:1]>>[CH3:1].[H:2]", "implicit H"),
        ("[H:1][H:1]>>[H:1].[H:1]", "twice"),
        ("[H:1][H:2]>>[H:1].[H:3]", "different map numbers"),
        ("[H:1][H:2]>>[H:1].[F:2]", "symbols"),
        ("[H:1]([H:2]>>[H:1].[H:2]", "parse"),
    ],
)
def test_bad_reaction_smiles_raises(smiles: str, match: str) -> None:
    """A malformed or partly mapped reaction SMILES raises GraphError."""
    with pytest.raises(pm.GraphError, match=match):
        pm.from_reaction_smiles(smiles)
