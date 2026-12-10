"""The low-T scheme's sites: which sites of a species get an LS (P16, Phase 3).

The rules come from the user's chapter, "Accounting for Stereochemistry" (ch12 L1491-
1700): tetrahedral atoms and planar bonds are rigid features (L1537-1567); amines and
resonating planar bonds are semi-rigid features, which the low-T scheme keeps (L1655);
a pyramidal atom is a tetrahedral feature with a lone pair, and whether it has one
depends on the resonance structure (L1562-1567); alkenyl radical bonds are left out and
their stereoisomers lumped (L1648-1651).

Each case gives a SMILES, the sites the low-T scheme puts an LS on, and why. A site
is written `C1` (a `Tetrahedral`), `N1lp` (one with a `None` slot: a lone pair, or the
unpaired electron of a pyramidal radical) or `C1=C2` (a bond LS), followed by `?` if it
is undetermined or `:parity` if it is fixed (given in the SMILES, or trivial).
`Tetrahedral` sites on an atom with two or more H (CH3, CH2, NH2) are left out of the
strings: they are always there and trivial.
"""

import random
import re
from dataclasses import dataclass

import autogeom as ag
import pytest

import protomol as pm
from protomol._types import neighbors

from .ts_points import FIXTURE_PARAMS, ts_graph


@dataclass(frozen=True)
class Case:
    """A SMILES, its low-T sites, and why."""

    smiles: str
    low_t: str
    why: str


CASES = [
    # Stereocentres, rings included
    Case("C[C@H](O)CC", "C1:-1", "a given stereocentre"),
    Case("CC(O)CC", "C1?", "an unspecified stereocentre"),
    Case("CC(C)C", "C1:1", "two equal methyls: trivial"),
    Case("C1CC(C)CC(C)C1", "C2? C5?", "1,3-dimethylcyclohexane"),
    Case(
        "CC1CCC(C)CC1",
        "C1? C4?",
        "1,4-dimethylcyclohexane: cis/trans, though each centre alone looks trivial",
    ),
    Case("C[C@H]1CC[C@@H](C)CC1", "C1:1 C4:1", "given cis or trans"),
    Case("CCC(O)CC", "C2:1", "two equal ethyls: trivial"),
    Case("CC(C)(C)C(C)O", "C1:1 C4?", "a tert-butyl group: trivial"),
    Case(
        "OC(=O)C(O)C(O)C(O)C(=O)O",
        "C3? C5? C7?",
        "open question 8: the pseudoasymmetric C5 is stereogenic in the meso forms",
    ),
    Case(
        "OC(=O)[C@@H](O)C(O)[C@H](O)C(=O)O",
        "C3:1 C5:1 C7:-1",
        "the chiral diastereomer: C5 is trivial there",
    ),
    Case(
        "OC(=O)[C@@H](O)C(O)[C@@H](O)C(=O)O",
        "C3:1 C5? C7:1",
        "a meso form: C5 is r or s",
    ),
    Case("C[N+](CC)(F)Cl", "N1?", "an ammonium centre (no lone pair)"),
    # Pyramidal atoms
    Case("CN(CC)CCC", "N1lp?", "a tertiary amine"),
    Case("CN(C)C", "N1lp:1", "trimethylamine: trivial"),
    Case("CN(F)Cl", "N1lp?", "an amine with three different substituents"),
    Case(
        "C[N@](F)Cl",
        "N1lp:1",
        "open question 9: RDKit's parser drops a chiral tag on N",
    ),
    Case("C[N@@](F)Cl", "N1lp:-1", "open question 9, the other parity"),
    Case(
        "[N@](C)(F)Cl",
        "N0lp:-1",
        "atom-first: the lone pair goes where an implicit H would (C[N@@](F)Cl)",
    ),
    Case("CC(=O)[N@](C)CC", "C1=N3?", "a tag on an amide N is dropped"),
    Case("CC1CN1C", "C1? N3lp?", "an aziridine N"),
    Case("CN(O)CC", "N1lp?", "a hydroxylamine N"),
    Case("CN(N)CC", "N1lp?", "a hydrazine N"),
    Case("CC(=O)N(C)CC", "C1=N3?", "an amide N is planar; its C-N is an LS (R6)"),
    Case("CN(CC)C=C", "C4=C5:0", "an enamine N is conjugated"),
    Case(
        "Nc1ccccc1",
        "C1=C2:0 C1=C6:0 C2=C3:0 C3=C4:0 C4=C5:0 C5=C6:0",
        "an aniline N is conjugated",
    ),
    Case("CN(CC)N=O", "N1=N4?", "a nitrosamine N is planar; its N-N is an LS"),
    Case(
        "CN(CC)[O]",
        "",
        "a nitroxide N: its lone pair is conjugated with the radical",
    ),
    Case(
        "[CH2]N(C)CC",
        "",
        "an alpha-amino radical's N: its lone pair is conjugated with the radical",
    ),
    Case("CP(CC)CCC", "P1lp?", "a phosphine (inversion barrier ≈ 35 kcal/mol)"),
    Case("CP(F)Cl", "P1lp?", "a phosphine"),
    Case("C[P@](F)Cl", "P1lp:1", "a given phosphine"),
    Case("[P@](C)(F)Cl", "P0lp:-1", "atom-first: C[P@@](F)Cl"),
    Case("[S@](=O)(C)CC", "S0lp:-1", "atom-first sulfoxide: O=[S@@](C)CC"),
    Case("CS(=O)CC", "S1lp?", "a sulfoxide, S=O form"),
    Case("C[S+]([O-])CC", "S1lp?", "a sulfoxide, S+-O- form"),
    Case("C[S@](=O)CC", "S1lp:1", "a given sulfoxide"),
    Case("C[S+](CC)CCC", "S1lp?", "a sulfonium ion"),
    Case("C[O+](CC)CCC", "", "an oxonium ion inverts too fast"),
    Case("C[CH-]CC", "", "a carbanion inverts too fast"),
    # InChI's lone-pair sites, which low-T keeps too (P54, R1 and R3)
    Case("C[As](CC)CCC", "As1lp?", "an arsine"),
    Case("C[As](C)C", "As1lp:1", "trimethylarsine: trivial"),
    Case("C[As@](F)Cl", "As1lp:1", "a given arsine"),
    Case("C[Se](=O)CC", "Se1lp?", "a selenoxide, Se=O form"),
    Case("C[Se+]([O-])CC", "Se1lp?", "a selenoxide, Se+-O- form"),
    Case("C[Se+](CC)CCC", "Se1lp?", "a selenonium ion"),
    Case("C[Se]CC", "", "a selenide: two neighbours"),
    Case(
        "CC(=O)N1CC1C",
        "N3lp? C5?",
        "an N-acyl aziridine: InChI keeps a 3-ring N even when conjugated",
    ),
    Case("CC(=O)N1CC1", "N3lp:1", "an N-acyl aziridine with two equal CH2: trivial"),
    Case("C=CN1CC1C", "C0=C1:0 N2lp? C4?", "an N-vinyl aziridine"),
    Case(
        "CC(=O)N1CCC1",
        "C1=N3:0",
        "an N-acyl azetidine N is planar; its C-N is trivial (two ring CH2)",
    ),
    # Pyramidal radical centres (P54, R4): the unpaired electron takes the None slot
    Case(
        "CC1O[C]1C",
        "C1? C3lp?",
        "2,3-dimethyloxiran-2-yl: a sigma radical in a 3-ring with O (7 kcal/mol)",
    ),
    Case("C[C@H]1O[C@]1C", "C1:1 C3lp:1", "a given oxiranyl radical"),
    Case("[CH]1CO1", "C0lp?", "oxiranyl (5 kcal/mol)"),
    Case("C1N[C]1C", "N1lp? C2lp?", "an aziridinyl radical"),
    Case("C1C[C]1F", "C2lp:1", "an alpha-fluoro cyclopropyl radical: trivial"),
    Case("C1C[C]1C", "", "a plain cyclopropyl radical inverts too fast (3-4)"),
    Case("C[C](O)C", "", "an acyclic alpha-hydroxy radical is planar"),
    Case("C=C[C]1CO1", "C0=C1:0 C1=C2?", "a π (allylic) radical"),
    # Double bonds
    Case("CC=CC", "C1=C2?", "an unspecified double bond"),
    Case("C/C=C/C", "C1=C2:0", "a given double bond"),
    Case("CC=C(C)C", "C1=C2:0", "a trivial double bond"),
    Case("C1=CCCCCC1", "C0=C1:0", "cycloheptene: a 7-ring holds it cis"),
    Case("C1=CCCCCCC1", "C0=C1?", "cyclooctene: an 8-ring may be trans"),
    Case(
        "O=C1C2=C[C]=CC=C12",
        "C2=C3:0 C2=C7:0 C3=C4:0 C4=C5:0 C5=C6:0 C6=C7:0",
        "the 3-ring fusion bond C2=C7 is double in one Kekulé structure (P110)",
    ),
    Case("CC=NC", "C1=N2?", "an imine (N inversion ≈ 25 kcal/mol)"),
    Case("CC=NO", "C1=N2?", "an oxime"),
    Case("CC=C=CC", "C1=C3?", "an allene's chain LS stays (P45)"),
    Case("C=CC=C", "C0=C1:0 C2=C3:0", "butadiene: C2-C3 rotates"),
    # Resonating double bonds in radicals
    Case("C=C[CH2]", "C0=C1:0 C1=C2:0", "allyl"),
    Case("[CH2]C=CC", "C0=C1:0 C1=C2?", "but-2-en-1-yl"),
    Case("C[CH]C=CC", "C1=C2? C2=C3?", "pent-3-en-2-yl"),
    Case("CC=C[O]", "C1=C2?", "a vinoxy radical"),
    Case("CC=N[O]", "C1=N2?", "an iminoxyl radical: tied with C[CH]N=O (P113)"),
    Case(
        "Cc1nccn1NC",
        "C1=N2:0 C3=C4:0",
        "an N-amino azole: the aromatic N conjugates the amino N",
    ),
    Case(
        "C[C]=CC",
        "",
        "an alkenyl radical: its bond is left out and its isomers lumped (L1648)",
    ),
    Case("[CH]=CC", "", "an alkenyl radical"),
    Case("C1=[C]CCCC1", "C0=C1:0", "an alkenyl radical in a small ring"),
    Case("C[C]=C=CC", "", "an allenyl radical: its chain LS is left out"),
    Case(
        "C=C[C]=CC",
        "C0=C1:0 C1=C3?",
        "a dienyl radical: tied with its allene form, whose axis is a site (P116)",
    ),
    # Alkenyl radicals with an N, O, F or Cl on the radical C keep their LS (P54, R5)
    Case("F[C]=CC", "C1=C2?", "an alpha-fluoro alkenyl radical (20 kcal/mol)"),
    Case("Cl[C]=CC", "C1=C2?", "an alpha-chloro alkenyl radical (11)"),
    Case("CO[C]=CC", "C2=C3?", "an alpha-methoxy alkenyl radical"),
    Case("CN(C)[C]=CC", "C3=C4?", "an alpha-amino alkenyl radical"),
    Case("Cl/[C]=C/C", "C1=C2:0", "a given alpha-chloro alkenyl radical"),
    Case("F[C]=C(C)C", "C1=C2:0", "two equal methyls: trivial"),
    Case("S[C]=CC", "", "an alpha-thio alkenyl radical inverts fast (5)"),
    Case(
        "F[C]=C=CC",
        "",
        "an alpha-fluoro allenyl radical: linear in its propargyl form (P116, rule a)",
    ),
    # Charged resonance
    Case("CC(=O)[O-]", "", "acetate: neither C-O bond has a substituent on O"),
    Case("C[N+](=O)[O-]", "", "nitromethane"),
    Case("CC=[O+][O-]", "C1=O2?", "a Criegee intermediate: syn or anti"),
    Case(
        "C=CC=[O+][O-]",
        "C0=C1:0 C1=C2? C2=O3?",
        "acrolein oxide: syn/anti C=O+, and s-cis/s-trans C1-C2 (9-12 kcal/mol, R6)",
    ),
    Case("CC=[N+]([O-])C", "C1=N2?", "a nitrone"),
    # Closed-shell partial double bonds (P54, R6)
    Case("CC(=O)NC", "C1=N3?", "a secondary amide: cis/trans"),
    Case("CC(=S)N(C)CC", "C1=N3?", "a thioamide"),
    Case("COC(=O)N(C)CC", "C2=N4?", "a carbamate"),
    Case("CN(C)C(=O)N(C)CC", "N1=C3:0 C3=N5?", "a urea: one trivial C-N"),
    Case("CC(=O)N(C)C(C)=O", "C1=N3? N3=C5?", "an imide"),
    Case("CC(=O)N(O)CC", "C1=N3?", "a hydroxamic acid"),
    Case("CN(C)C=O", "N1=C3:0", "DMF: two equal methyls, trivial"),
    Case("CC(N)=O", "C1=N2:0", "acetamide: NH2, trivial"),
    Case("CN(C)N=O", "N1=N3:0", "N-nitrosodimethylamine: trivial"),
    Case("O=C1CCCN1C", "C1=N5:0", "a lactam: a 5-ring holds it cis"),
    Case("O=C1CCCCCN1C", "C1=N7:0", "caprolactam: a 7-ring holds it cis, as C=C"),
    Case(
        "CC=CC=[O+][O-]",
        "C1=C2? C2=C3? C3=O4?",
        "crotonaldehyde oxide",
    ),
    Case("CC(=O)OC", "", "an ester: O donors are left out"),
    Case("CC(=N)N(C)CC", "C1=N2?", "an amidine C-N is left out"),
    Case("C=CC=O", "C0=C1:0", "acrolein: neutral pi-pi conjugation rotates"),
    # Resonating double bonds in charged radicals
    Case(
        "CC=C[CH][N+](=O)[O-]",
        "C1=C2? C2=C3? C3=N4:0",
        "an allylic radical with a nitro group (stereomolgraph's radical resonance)",
    ),
    Case(
        "C[CH]C=CC=[O+][O-]",
        "C1=C2? C3=C4?",
        "the lowest-cost structure is a dienyl peroxy radical, CC=CC=CO[O] (P114)",
    ),
]

# The cases each rule fixed were marked here (xfail) until it landed
PENDING: dict[str, str] = {}
# The round trip fails where `from_geometry` reads another structure than the SMILES's
PENDING_GEOMETRY: dict[str, str] = {}


def _sites(g: pm.StereoMolGraph) -> str:
    """The LS of `g` as a case's string (see the module docstring)."""
    sym = g.symbols
    tokens = []
    for ls in g.atom_stereo:
        i = ls.atoms[0]
        if sum(sym[j] == "H" for j in neighbors(g, i)) >= 2:
            continue
        lp = "lp" if None in ls.atoms else ""
        tokens.append(((i,), f"{sym[i]}{i}{lp}", ls.parity))
    for ls in g.bond_stereo:
        i, j = sorted(ls.atoms[2:4])
        tokens.append(((i, j), f"{sym[i]}{i}={sym[j]}{j}", ls.parity))
    return " ".join(
        f"{label}?" if parity is None else f"{label}:{parity}"
        for _, label, parity in sorted(tokens)
    )


def _labels(g: pm.StereoMolGraph) -> list[str]:
    """The sites of `g` without their parities."""
    return re.sub(r"\?|:-?\d", "", _sites(g)).split()


def _params(cases: list[Case], pending: dict[str, str]) -> list:
    return [
        pytest.param(
            case,
            id=case.smiles,
            marks=[pytest.mark.xfail(reason=pending[case.smiles], strict=True)]
            if case.smiles in pending
            else [],
        )
        for case in cases
    ]


@pytest.mark.parametrize("case", _params(CASES, PENDING))
def test_from_smiles_sites(case: Case) -> None:
    """`from_smiles` puts an LS on exactly the low-T sites."""
    assert _sites(pm.from_smiles(case.smiles)) == case.low_t, case.why


@pytest.mark.parametrize("case", _params(CASES, PENDING_GEOMETRY))
@pytest.mark.slow  # embeds each case: CI runs it
def test_from_geometry_sites(case: Case) -> None:
    """`from_geometry(embed(g))` has the sites of `g`, and its determined parities."""
    gra = pm.from_smiles(case.smiles)
    back = pm.from_geometry(pm.embed(gra))
    found = (
        pm.stereo_at(back, pm.site(ls))
        for ls in (*gra.atom_stereo, *gra.bond_stereo)
        if ls.parity is None
    )
    filled = pm.with_stereo(gra, *(ls for ls in found if ls is not None))
    assert _labels(back) == _labels(gra), case.why
    assert back == filled, case.why


# `low_t` re-perceives the sites from the graph's connectivity, charge and spin, as
# `from_smiles` does (P114), so the two readings agree
PENDING_LOW_T: dict[str, str] = {}


@pytest.mark.parametrize("case", _params(CASES, PENDING_LOW_T))
def test_low_t_from_smiles(case: Case) -> None:
    """`low_t` leaves `from_smiles`'s graph as it is."""
    gra = pm.from_smiles(case.smiles)
    assert pm.low_t(gra) == gra, case.why


@pytest.mark.parametrize("case", _params(CASES, {}))
@pytest.mark.slow  # embeds each case: CI runs it
def test_low_t_from_geometry(case: Case) -> None:
    """`low_t` leaves `from_geometry`'s graph as it is."""
    back = pm.from_geometry(pm.embed(pm.from_smiles(case.smiles)))
    assert pm.low_t(back) == back, case.why


@pytest.mark.parametrize("case", _params(CASES, PENDING_LOW_T))
def test_low_t_plain(case: Case) -> None:
    """A plain graph gets the case's sites, fixed only where trivial; idempotent."""
    gra = pm.from_smiles(case.smiles)
    low = pm.low_t(pm.without_stereo(gra))
    assert _labels(low) == _labels(gra), case.why
    determined = [ls for ls in (*low.atom_stereo, *low.bond_stereo) if ls.parity]
    assert all(pm.stereo_at(gra, pm.site(ls)) == ls for ls in determined), case.why
    assert pm.low_t(low) == low


def test_low_t_drops_and_adds() -> None:
    """A dropped site loses its LS; an added one is undetermined; parities are kept."""
    gra = pm.from_smiles("C[C@H](O)C[C]=CC")  # an alkenyl radical: no bond LS
    (a,), (c, d) = (
        [i for i in pm.neighbors(gra, end) if i != other]
        for end, other in ((4, 5), (5, 4))
    )
    bond = pm.PlanarBond(atoms=(a, None, 4, 5, c, d), parity=0)
    given = pm.with_stereo(pm.remove_stereo(gra, 1), bond)
    low = pm.low_t(given)
    assert pm.stereo_at(low, (4, 5)) is None
    centre = pm.stereo_at(gra, 1)
    assert isinstance(centre, pm.Tetrahedral)
    assert pm.stereo_at(low, 1) == pm.Tetrahedral(atoms=centre.atoms)
    assert pm.low_t(gra) == gra


def test_low_t_reaction() -> None:
    """Each side is reassigned; the TS slots are kept."""
    for ts in (pm.examples.abstraction_ts(), pm.examples.stereoisomerization_ts()):
        assert pm.low_t(ts) == ts
    ts = pm.examples.stereoisomerization_ts()
    plain = pm.low_t(pm.without_stereo(ts))
    assert plain.stereo_changes == ()
    bond = pm.stereo_at(plain, (1, 2))
    assert isinstance(bond, pm.PlanarBond)
    assert bond.parity is None
    assert pm.reactants(plain) == pm.low_t(pm.reactants(pm.without_stereo(ts)))
    assert pm.low_t(plain) == plain


def test_low_t_reaction_drops_a_slot() -> None:
    """A change slot whose site the scheme drops goes; the change goes with both."""
    rct = pm.from_smiles("C[C]=CC")  # an alkenyl radical: no bond LS
    (a,), (c, d) = (
        [i for i in pm.neighbors(rct, end) if i != other]
        for end, other in ((1, 2), (2, 1))
    )
    bond = pm.PlanarBond(atoms=(a, None, 1, 2, c, d), parity=0)
    rxn = pm.reaction_graph(pm.with_stereo(rct, bond), rct)
    assert len(rxn.stereo_changes) == 1
    assert pm.low_t(rxn).stereo_changes == ()
    assert pm.low_t(rxn) == pm.low_t(pm.without_stereo(rxn))


@pytest.mark.parametrize("case", _params(CASES, {}))
@pytest.mark.slow  # embeds each case: CI runs it
def test_parities_from_geometry(case: Case) -> None:
    """A plain graph's `low_t` sites, filled from a geometry, give `from_geometry`'s."""
    geo = pm.embed(pm.from_smiles(case.smiles))
    back = pm.from_geometry(geo)
    filled = pm.with_parities(pm.low_t(pm.without_stereo(back)), geo)
    assert pm.canonical_json(filled) == pm.canonical_json(back), case.why


# P94: triviality on the reaction graph (the RGD1 saddle points of tests/ts_points.py)


def _side(
    srg: pm.StereoReactionGraph, site: int | tuple[int, int], side: str
) -> pm.Stereo | None:
    change = pm.stereo_at(srg, site)
    assert isinstance(change, pm.StereoChange)
    return getattr(change, side)


def _parity(ls: pm.Stereo | None) -> int | None:
    assert ls is not None
    return ls.parity


def test_p94_moving_h_opens_ch2() -> None:
    """MR_3080_0: a CH2 one of whose H moves stays open on the reaction graph."""
    g = ts_graph("MR_3080_0")
    srg = pm.low_t(g)
    # C0 (propanal's CH2, H6 moving to C2) and C2 (the epoxide's CH2, H6 arriving)
    assert _parity(pm.stereo_at(pm.low_t(pm.reactants(g)), 0)) is not None
    assert _parity(_side(srg, 0, "reactant")) is None
    assert _parity(pm.stereo_at(pm.low_t(pm.products(g)), 2)) is not None
    assert _parity(_side(srg, 2, "product")) is None


def test_p94_exchanging_ch3_opens_both_sides() -> None:
    """MR_492128_1: the CH3 swapping an H opens both sides, each tested alone."""
    srg = pm.low_t(ts_graph("MR_492128_1"))
    assert _parity(_side(srg, 0, "reactant")) is None
    assert _parity(_side(srg, 0, "product")) is None


def test_p94_spectator_ch3_stays_fixed() -> None:
    """MR_3080_0: the CH3 (C1) doesn't react, so its trivial parity stays fixed."""
    srg = pm.low_t(ts_graph("MR_3080_0"))
    ch3 = pm.stereo_at(srg, 1)
    assert isinstance(ch3, pm.Tetrahedral)
    assert ch3.parity is not None


def test_p94_species_unchanged() -> None:
    """A species graph's trivial parities stay fixed, whatever reaction it is in."""
    for name in ("MR_3080_0", "MR_492128_1"):
        rct = pm.reactants(ts_graph(name))
        assert _parity(pm.stereo_at(pm.low_t(rct), 0)) is not None


def test_p94_given_parity_kept() -> None:
    """A parity the input gave is kept, even where the scheme would open it."""
    srg = pm.low_t(ts_graph("MR_492128_1"))
    change = pm.stereo_at(srg, 0)
    assert isinstance(change, pm.StereoChange)
    assert change.reactant is not None
    given = pm.with_stereo(
        srg,
        pm.StereoChange(
            reactant=change.reactant.model_validate(
                {**dict(change.reactant), "parity": 1}
            ),
            product=change.product,
        ),
    )
    assert _parity(_side(pm.low_t(given), 0, "reactant")) == 1


@pytest.mark.filterwarnings("ignore:No TS-slot rule")
@pytest.mark.parametrize("name", FIXTURE_PARAMS)
def test_low_t_reaction_idempotent_and_relabel_invariant(name: str) -> None:
    """low_t(low_t(g)) == low_t(g); 5 random relabellings give one canonical form."""
    g = ts_graph(name)
    srg = pm.low_t(g)
    assert pm.low_t(srg) == srg
    value = pm.canonical_json(srg)
    rng = random.Random(name)  # noqa: S311
    for _ in range(5):
        perm = list(range(len(g.symbols)))
        rng.shuffle(perm)
        assert pm.canonical_json(pm.low_t(pm.relabel(g, tuple(perm)))) == value


def test_p94_repeats_until_nothing_opens() -> None:
    """MR_375503_2: the urea C stays open once its N's are open (a reflection failure).

    With both N parities fixed and equal, inverting the C gives the same reaction
    graph; once the N's are opened it doesn't, so the pass repeats.
    """
    g = ts_graph("MR_375503_2")
    srg = pm.low_t(g)
    for atom in (9, 10, 11):  # the C forming a bond to C1, and its two N's
        assert _parity(pm.stereo_at(pm.low_t(pm.products(g)), atom)) is not None
        assert _parity(_side(srg, atom, "product")) is None


def _low_t_at(symbols: list[str], coords: list[list[float]], spin: int = 0) -> tuple:
    """The low-T graph of a geometry, parities and all, and its identity value."""
    geo = ag.Geometry(symbols=symbols, coordinates=coords, charge=0, spin=spin)
    gra = pm.with_parities(pm.low_t(pm.from_geometry(geo)), geo)
    return gra, pm.canonical_json(gra)


def test_oxadiaziridine_n_are_stereocentres() -> None:
    """A 3-ring N is a centre, with no ring bond LS, so mirror images differ."""
    symbols = ["N", "N", "O", "H", "H"]
    first = [
        [1.0878, 1.677, -0.0837],
        [-0.1981, 1.0254, -0.0557],
        [0.4075, 1.4786, 1.1832],
        [0.8598, 2.6467, -0.3315],
        [0.0382, 0.0271, -0.0897],
    ]  # rgd1:mol110313
    second = [
        [0.5056, -0.2369, -0.4792],
        [-0.5036, -0.1357, 0.519],
        [-0.0057, 1.0375, -0.111],
        [1.3729, -0.3225, 0.0573],
        [-1.3692, -0.3424, 0.0138],
    ]  # stjohn:7629_0
    values = []
    for coords in (first, second):
        gra, value = _low_t_at(symbols, coords)
        assert [ls.atoms[0] for ls in gra.atom_stereo] == [0, 1]
        assert gra.bond_stereo == ()
        values.append(value)
    assert values[0] != values[1]


def test_ls_set_ignores_the_atom_order() -> None:
    """Two geometries of a C6H9O radical get one value, whatever their atom orders."""
    symbols = list("CCCCCCOHHHHHHHHH")
    first = [
        [-1.1176, -0.4891, 2.089],
        [-0.8592, 0.0061, 0.9197],
        [-0.5816, 0.5204, -0.2972],
        [-1.3196, 1.5713, -0.8355],
        [0.6184, -0.0242, -1.0515],
        [1.9005, 0.6929, -0.637],
        [1.868, 2.0718, -0.9321],
        [-0.6554, -0.094, 2.9901],
        [-1.8087, -1.3183, 2.2177],
        [-2.152, 2.0017, -0.2986],
        [-1.0884, 1.9483, -1.8216],
        [0.7289, -1.092, -0.8586],
        [0.4616, 0.1166, -2.1222],
        [2.7463, 0.2848, -1.1909],
        [2.082, 0.524, 0.4313],
        [1.1058, 2.4589, -0.4867],
    ]  # stjohn:504893_a6004f
    second = [
        [0.0597, -1.7296, 0.7633],
        [0.3528, -0.6298, -0.039],
        [1.5341, 0.0181, 0.0462],
        [2.6724, 0.6353, 0.0995],
        [-0.7015, -0.0812, -0.9837],
        [-1.5359, 1.0037, -0.308],
        [-2.2499, 0.5195, 0.8081],
        [-0.8858, -2.2422, 0.6575],
        [0.7792, -2.1104, 1.473],
        [3.5117, 0.3369, -0.5237],
        [2.8368, 1.4723, 0.7732],
        [-1.3595, -0.8941, -1.2953],
        [-0.2269, 0.3362, -1.8726],
        [-2.2841, 1.3808, -1.0056],
        [-0.8847, 1.8394, -0.0251],
        [-1.6181, 0.1452, 1.4325],
    ]  # stjohn:103165_fc0d40
    assert _low_t_at(symbols, first, spin=1)[1] == _low_t_at(symbols, second, spin=1)[1]
