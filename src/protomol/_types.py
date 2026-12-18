"""The four graph types: frozen pydantic models whose fields are the JSON fields (P34).

Atom i of a graph is atom i of its geometry (P4). The types are separate classes, not
subclasses of one another (P20); a private base holds their shared fields (`type`,
`symbols`, `bonds`, `charge`, `spin`, in that order, before each type's own fields, of
which the fragments come last: `fragments`, or `reactant_fragments` and
`product_fragments`; ADR 0001), configuration and checks. The fields are the
constructor's keyword arguments and the JSON's fields, in one order. `type` is the class
name, so `AnyGraph` is a discriminated union that a field of another pydantic model can
use (P31). Validation is pydantic's lax mode, so a numpy array of bonds or an `np.int64`
atom becomes an `int`, while a float with a fractional part fails (`from_json` is
strict).

Per-field checks are an `AfterValidator` in each field's `Annotated` type. They
normalize (bonds as sorted pairs `i < j`, LS and changes sorted by site), so `==` and
`hash` are field equality (P21). The checks that span fields, the LS rules of P30
among them, are one model validator, so a graph that exists is valid (P35).

Errors: the constructors (`Fragment`'s too) raise `GraphError`, a `ValueError`, with
only the messages, one per line: their private base (`_model._Model`) catches
pydantic's `ValidationError` and raises `GraphError` from it. Catch `ValueError`: it
also covers stereomol's `GraphError`, so it is the portable rule. `with_stereo` raises
`TypeError` for an item of the wrong kind.

Changes are functions that build a new graph through the constructor (P36). Never use
`model_copy(update=...)` or `model_construct` on a graph: they skip validation, so they
can make a graph that is invalid or not normalized.

networkx is private: `_nx(gra)` is a cached, frozen networkx graph for the algorithms.
"""

import functools
import itertools
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from typing import Annotated, Any, Literal, NamedTuple, Self, overload

import networkx as nx
from pydantic import (
    AfterValidator,
    ConfigDict,
    Field,
    NonNegativeInt,
    model_validator,
)
from rdkit import Chem

from ._model import _Model
from ._stereo import (
    _ATOM_KINDS,
    AtomStereo,
    AtropBond,
    BondStereo,
    PlanarBond,
    Stereo,
    StereoChange,
)
from ._stereo import is_determined as _ls_is_determined
from ._stereo import site as _ls_site

type AtomPair = tuple[int, int]
"""Two atom indices, such as the ends of a bond or of a bond being formed."""

type _Site = int | AtomPair
type _Adjacency = Mapping[int, Collection[int]]
type _StereoGraph = StereoMolGraph | StereoReactionGraph

_PERIODIC_TABLE = Chem.GetPeriodicTable()
_ATOMIC_NUMBER = {_PERIODIC_TABLE.GetElementSymbol(z): z for z in range(1, 119)}


# Per-field checks (checks that span fields are in `_Graph._fill_and_check_graph`)


def _check_fragment_atoms(atoms: tuple[int, ...]) -> tuple[int, ...]:
    if not atoms:
        msg = "A fragment has no atoms"
        raise ValueError(msg)
    if len(set(atoms)) != len(atoms):
        msg = f"The fragment atoms {atoms} list an atom twice"
        raise ValueError(msg)
    return tuple(sorted(atoms))


def _sorted_fragments(fragments: tuple["Fragment", ...]) -> tuple["Fragment", ...]:
    """The fragments in the order of their lowest atoms."""
    return tuple(sorted(fragments, key=lambda fragment: fragment.atoms))


def _check_symbols(symbols: tuple[str, ...]) -> tuple[str, ...]:
    unknown = sorted(set(symbols) - _ATOMIC_NUMBER.keys())
    if unknown:
        msg = f"Unknown element symbols: {unknown}"
        raise ValueError(msg)
    return symbols


def _normalize_pairs(bonds: Iterable[AtomPair]) -> tuple[AtomPair, ...]:
    """Sorted pairs `i < j` in sorted order; no loops, negative atoms or repeats."""
    pairs: set[AtomPair] = set()
    for i, j in bonds:
        pair = (min(i, j), max(i, j))
        if i == j or pair[0] < 0 or pair in pairs:
            problem = "joins an atom to itself" if i == j else "is listed twice"
            problem = "has a negative atom" if pair[0] < 0 else problem
            msg = f"The bond {(i, j)} {problem}"
            raise ValueError(msg)
        pairs.add(pair)
    return tuple(sorted(pairs))


def _sorted_ls[T: Stereo](lss: tuple[T, ...]) -> tuple[T, ...]:
    return _sorted_by_site(lss, "LS")


def _sorted_changes(changes: tuple[StereoChange, ...]) -> tuple[StereoChange, ...]:
    return _sorted_by_site(changes, "changes")


class Fragment(_Model):
    """One connected piece of a molecule graph, with its own charge and spin (2S).

    `atoms` are the piece's atoms in the graph, sorted. A graph's fragments are its
    connected pieces in the order of their lowest atoms; their charges sum to its
    charge, and their spins can couple to its spin.

    >>> Fragment(atoms=[3, 0, 1, 2], charge=0, spin=1)
    Fragment(atoms=(0, 1, 2, 3), charge=0, spin=1)

    Raises:
        GraphError: If `atoms` is empty or lists an atom twice, or `spin` is negative.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    atoms: Annotated[tuple[NonNegativeInt, ...], AfterValidator(_check_fragment_atoms)]
    charge: int
    spin: NonNegativeInt


def _is_one_fragment(fragments: tuple[Fragment, ...]) -> bool:
    """Whether a fragments field is left out of the JSON and the repr (ADR 0001)."""
    return len(fragments) == 1


class _Graph(_Model):
    """The fields, configuration and checks that the four types share (not a type).

    Each type narrows `type` to `Literal["<its name>"]`; it is declared here so that it
    comes first in field order (and so first in the JSON).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    type: str = Field(repr=False)
    symbols: Annotated[tuple[str, ...], AfterValidator(_check_symbols)]
    bonds: Annotated[tuple[AtomPair, ...], AfterValidator(_normalize_pairs)]
    charge: int = 0
    # Never defaulted (ADR 0001): `_fill_and_check_graph` replaces an omitted spin (one
    # not in `model_fields_set`) where only one value is possible, and raises otherwise
    spin: NonNegativeInt = 0

    @model_validator(mode="after")
    def _fill_and_check_graph(self) -> Self:
        if isinstance(self, ReactionGraph | StereoReactionGraph):
            _add_changing_bonds(self)
        n = len(self.symbols)
        outside = [bond for bond in self.bonds if bond[1] >= n]
        if outside:
            msg = f"Bonds {outside} have atoms outside 0 to {n - 1}"
            raise ValueError(msg)
        if isinstance(self, ReactionGraph | StereoReactionGraph):
            _check_changing_bonds(self)
        if isinstance(self, StereoMolGraph | StereoReactionGraph):
            _check_stereo(self)
        _fill_omitted_charge(self)  # ty: ignore[invalid-argument-type]
        given = self.model_fields_set
        if "spin" in given:
            electrons = _electrons(self.symbols, range(n)) - self.charge
            if (electrons - self.spin) % 2:
                msg = f"Spin {self.spin} has the wrong parity for {electrons} electrons"
                raise ValueError(msg)
        for side in _fragment_sides(self):  # ty: ignore[invalid-argument-type]
            if side.name in given:
                _check_fragments(self, side)
        _fill_omitted_fragments_and_spin(self)  # ty: ignore[invalid-argument-type]  (one of the four)
        return self

    def __repr_args__(self) -> Iterator[tuple[str | None, Any]]:
        """The repr's fields, without a fragments field that holds one (as the JSON)."""
        for name, value in super().__repr_args__():
            if not (name and name.endswith("fragments") and _is_one_fragment(value)):
                yield name, value

    def _repr_svg_(self) -> str:
        """The drawing Jupyter shows for the graph (see `protomol.display`)."""
        from ._display import _svg  # noqa: PLC0415  (_display imports this module)

        return _svg(self)  # ty: ignore[invalid-argument-type]  (_Graph is one of the four)


class MolGraph(_Graph):
    """A molecular graph: element symbols and bonds (pairs of atom indices).

    >>> MolGraph(symbols=["O", "H", "H"], bonds=[(1, 0), (0, 2)])
    MolGraph(symbols=('O', 'H', 'H'), bonds=((0, 1), (0, 2)), charge=0, spin=0)

    The spin is 2S (the multiplicity minus one). `fragments` holds the connected pieces,
    each with its charge and spin (see `Fragment`); the charges sum to `charge`, and the
    spins can couple to `spin`. A connected graph has one, with the totals (the repr
    and the JSON leave it out). With `fragments`, the charge defaults to the sum of
    theirs.

    Each piece is read as a connected graph would be (ADR 0001). Its charge defaults to
    0, so a graph with several pieces and a nonzero charge needs `fragments`. Its spin
    is never defaulted: its unused valence u (what its atoms' lowest standard valences
    leave after the bonds) allows u, u - 2, ... down to 0 or 1, and a charged piece or
    one with an atom bonded beyond its lowest valence allows any spin. Left out, the
    fragments and `spin` are filled in when exactly one assignment fits (a given `spin`,
    given fragment spins), and the constructor raises otherwise. So CH3 is 1, but CH2
    (0 or 2) needs `spin`, and so does O + H2 (0 or 2), whose `spin` then fixes the
    fragments:

    >>> MolGraph(symbols=["C", "H", "H", "H"], bonds=[(0, 1), (0, 2), (0, 3)]).spin
    1
    >>> MolGraph(symbols=["C", "H", "H"], bonds=[(0, 1), (0, 2)], spin=0).spin
    0
    >>> o_h2 = MolGraph(symbols=["O", "H", "H"], bonds=[(1, 2)], spin=2)
    >>> [f.spin for f in o_h2.fragments]
    [2, 0]

    Raises:
        GraphError: If the graph is invalid, or its fragments or spin are left out
            and not fixed.
    """

    type: Literal["MolGraph"] = Field(default="MolGraph", repr=False)
    fragments: Annotated[
        tuple[Fragment, ...],
        AfterValidator(_sorted_fragments),
        Field(exclude_if=_is_one_fragment),
    ] = ()


class StereoMolGraph(_Graph):
    """A molecular graph with local stereodescriptors (LS).

    `fragments` and the spin are as for `MolGraph`. `atom_stereo` holds the atom LS
    (sorted by centre) and `bond_stereo` the bond LS (sorted by end pair). Each LS
    lists exactly the neighbours of its atoms (P30).

    >>> from protomol import Tetrahedral
    >>> g = StereoMolGraph(
    ...     symbols=["C", "F", "Cl", "Br", "H"],
    ...     bonds=[(0, 1), (0, 2), (0, 3), (0, 4)],
    ...     atom_stereo=[Tetrahedral(atoms=(0, 1, 2, 3, 4), parity=1)],
    ... )
    >>> g.atom_stereo[0].atoms
    (0, 1, 2, 3, 4)

    Raises:
        GraphError: If the graph is invalid, or its fragments or spin are left out
            and not fixed.
    """

    type: Literal["StereoMolGraph"] = Field(default="StereoMolGraph", repr=False)
    atom_stereo: Annotated[tuple[AtomStereo, ...], AfterValidator(_sorted_ls)] = ()
    bond_stereo: Annotated[tuple[BondStereo, ...], AfterValidator(_sorted_ls)] = ()
    fragments: Annotated[
        tuple[Fragment, ...],
        AfterValidator(_sorted_fragments),
        Field(exclude_if=_is_one_fragment),
    ] = ()


class ReactionGraph(_Graph):
    """A reaction or TS graph.

    `bonds` is every bond (the condensed graph's edges), and `breaking` and `forming`
    are disjoint subsets of it: the reactant side is `bonds` without `forming`, the
    product side `bonds` without `breaking`. The constructor adds the breaking and
    forming bonds to `bonds`, so they needn't be given twice; the stored `bonds` is
    still every bond. `reactant_fragments` and `product_fragments` are each side's
    connected pieces, as `MolGraph`'s `fragments`, against the one `charge` and `spin`.
    They may differ with no bond change (an electron transfer). A side without them is
    read piece by piece as `MolGraph` reads a graph, and the fragments and `spin` are
    filled in when exactly one assignment fits both sides (bare CH3 + CH3 allows 0 or
    2, and C2H6 only 0, so 0, with fragment spins 1 and 1). A side whose pieces allow
    any spin (NH4+) adds no constraint; if nothing fixes the spin, the constructor
    raises.

    >>> g = ReactionGraph(
    ...     symbols=["H", "H", "H"],
    ...     bonds=[],
    ...     reactant_fragments=[
    ...         Fragment(atoms=[0, 1], charge=0, spin=0),
    ...         Fragment(atoms=[2], charge=0, spin=1),
    ...     ],
    ...     product_fragments=[
    ...         Fragment(atoms=[0], charge=0, spin=1),
    ...         Fragment(atoms=[1, 2], charge=0, spin=0),
    ...     ],
    ...     breaking=[(0, 1)],
    ...     forming=[(2, 1)],
    ... )
    >>> g.bonds, g.forming, g.spin
    (((0, 1), (1, 2)), ((1, 2),), 1)

    Raises:
        GraphError: If the graph is invalid, or its fragments or spin are left out
            and not fixed.
    """

    type: Literal["ReactionGraph"] = Field(default="ReactionGraph", repr=False)
    breaking: Annotated[tuple[AtomPair, ...], AfterValidator(_normalize_pairs)] = ()
    forming: Annotated[tuple[AtomPair, ...], AfterValidator(_normalize_pairs)] = ()
    reactant_fragments: Annotated[
        tuple[Fragment, ...],
        AfterValidator(_sorted_fragments),
        Field(exclude_if=_is_one_fragment),
    ] = ()
    product_fragments: Annotated[
        tuple[Fragment, ...],
        AfterValidator(_sorted_fragments),
        Field(exclude_if=_is_one_fragment),
    ] = ()


class StereoReactionGraph(_Graph):
    """A reaction or TS graph with stereo.

    The fields of `ReactionGraph`, `bonds` among them, mean the same here (the
    constructor adds the breaking and forming bonds to `bonds`).

    `atom_stereo` and `bond_stereo` hold the LS that don't change; each holds on both
    sides. `stereo_changes` holds the sites that change (atom sites by centre, then
    bond sites by end pair); a site is in one or the other, never both (P30).

    >>> from protomol import Tetrahedral
    >>> tet = Tetrahedral(atoms=(0, 1, 2, 3, 4), parity=1)
    >>> g = StereoReactionGraph(
    ...     symbols=["C", "F", "Cl", "Br", "H", "I"],
    ...     bonds=[(0, 1), (0, 2), (0, 4)],
    ...     breaking=[(0, 3)],
    ...     forming=[(0, 5)],
    ...     reactant_fragments=[
    ...         Fragment(atoms=[0, 1, 2, 3, 4], charge=0, spin=0),
    ...         Fragment(atoms=[5], charge=-1, spin=0),
    ...     ],
    ...     product_fragments=[
    ...         Fragment(atoms=[0, 1, 2, 4, 5], charge=0, spin=0),
    ...         Fragment(atoms=[3], charge=-1, spin=0),
    ...     ],
    ...     stereo_changes=[StereoChange(reactant=tet)],
    ... )
    >>> g.stereo_changes[0].reactant == tet
    True

    Raises:
        GraphError: If the graph is invalid, or its fragments or spin are left out
            and not fixed.
    """

    type: Literal["StereoReactionGraph"] = Field(
        default="StereoReactionGraph", repr=False
    )
    breaking: Annotated[tuple[AtomPair, ...], AfterValidator(_normalize_pairs)] = ()
    forming: Annotated[tuple[AtomPair, ...], AfterValidator(_normalize_pairs)] = ()
    atom_stereo: Annotated[tuple[AtomStereo, ...], AfterValidator(_sorted_ls)] = ()
    bond_stereo: Annotated[tuple[BondStereo, ...], AfterValidator(_sorted_ls)] = ()
    stereo_changes: Annotated[
        tuple[StereoChange, ...], AfterValidator(_sorted_changes)
    ] = ()
    reactant_fragments: Annotated[
        tuple[Fragment, ...],
        AfterValidator(_sorted_fragments),
        Field(exclude_if=_is_one_fragment),
    ] = ()
    product_fragments: Annotated[
        tuple[Fragment, ...],
        AfterValidator(_sorted_fragments),
        Field(exclude_if=_is_one_fragment),
    ] = ()


type AnyGraph = Annotated[
    MolGraph | StereoMolGraph | ReactionGraph | StereoReactionGraph,
    Field(discriminator="type"),
]
"""Any of the four graph types, discriminated by `type` (for a field of a pydantic
model, or a `TypeAdapter`)."""


# Functions


@overload
def stereo_at(
    gra: StereoMolGraph, /, site: int | AtomPair
) -> AtomStereo | BondStereo | None: ...
@overload
def stereo_at(
    gra: StereoReactionGraph, /, site: int | AtomPair
) -> AtomStereo | BondStereo | StereoChange | None: ...
def stereo_at(
    gra: StereoMolGraph | StereoReactionGraph, /, site: int | AtomPair
) -> AtomStereo | BondStereo | StereoChange | None:
    """The LS or change at a site (a centre atom or a bond's ends), or None.

    >>> g = StereoMolGraph(
    ...     symbols=["C", "C", "H", "H", "H", "H"],
    ...     bonds=[(0, 1), (0, 2), (0, 3), (1, 4), (1, 5)],
    ...     spin=0,
    ...     bond_stereo=[PlanarBond(atoms=(2, 3, 0, 1, 4, 5), parity=0)],
    ... )
    >>> stereo_at(g, (1, 0)).parity
    0
    >>> stereo_at(g, 0) is None
    True
    """
    key = _normal_site(site)
    return next((item for item in _stereo_items(gra) if _site(item) == key), None)


@overload
def with_stereo[S: StereoMolGraph | StereoReactionGraph](
    gra: S, /, *items: Stereo
) -> S: ...
@overload
def with_stereo(
    gra: MolGraph | StereoMolGraph, /, *items: Stereo
) -> StereoMolGraph: ...
@overload
def with_stereo(
    gra: ReactionGraph | StereoReactionGraph, /, *items: Stereo | StereoChange
) -> StereoReactionGraph: ...
@overload
def with_stereo(
    gra: AnyGraph, /, *items: Stereo
) -> StereoMolGraph | StereoReactionGraph: ...
def with_stereo(
    gra: AnyGraph, /, *items: Stereo | StereoChange
) -> StereoMolGraph | StereoReactionGraph:
    """A new graph with each item at its site, replacing what was there.

    An item is an LS or, for a reaction graph, a `StereoChange`; in a reaction graph an
    LS and a change at one site replace each other. A `MolGraph` gives a
    `StereoMolGraph` and a `ReactionGraph` a `StereoReactionGraph`.

    >>> from protomol import Tetrahedral
    >>> g = MolGraph(
    ...     symbols=["C", "F", "Cl", "Br", "H"], bonds=[(0, 1), (0, 2), (0, 3), (0, 4)]
    ... )
    >>> new = with_stereo(g, Tetrahedral(atoms=(0, 1, 2, 3, 4), parity=1))
    >>> type(new).__name__, len(new.atom_stereo)
    ('StereoMolGraph', 1)

    Raises:
        TypeError: If an item is not an LS or a `StereoChange`, or is a
            `StereoChange` for a molecule graph.
        GraphError: If the new graph is invalid, for example with two items at one
            site.
    """
    reaction = isinstance(gra, ReactionGraph | StereoReactionGraph)
    for item in items:
        if not isinstance(item, (*_ATOM_KINDS, PlanarBond, AtropBond, StereoChange)):
            msg = f"Expected an LS or a StereoChange, got {item!r}"
            raise TypeError(msg)
        if isinstance(item, StereoChange) and not reaction:
            msg = f"A {type(gra).__name__} takes no StereoChange, got {item!r}"
            raise TypeError(msg)
    sites = {_site(item) for item in items}
    kept = [item for item in _stereo_items(gra) if _site(item) not in sites]
    data: dict[str, Any] = {
        **_fields(gra),
        **_stereo_fields([*kept, *items], reaction=reaction),
    }
    if reaction:
        return StereoReactionGraph(**data)
    return StereoMolGraph(**data)


def remove_stereo[G: StereoMolGraph | StereoReactionGraph](
    gra: G, /, site: int | AtomPair
) -> G:
    """A new graph without the LS or change at a site.

    >>> from protomol import Tetrahedral
    >>> g = StereoMolGraph(
    ...     symbols=["C", "F", "Cl", "Br", "H"],
    ...     bonds=[(0, 1), (0, 2), (0, 3), (0, 4)],
    ...     atom_stereo=[Tetrahedral(atoms=(0, 1, 2, 3, 4), parity=1)],
    ... )
    >>> remove_stereo(g, 0).atom_stereo
    ()

    Raises:
        KeyError: If there is no stereo at the site.
    """
    key = _normal_site(site)
    items = _stereo_items(gra)
    kept = [item for item in items if _site(item) != key]
    if len(kept) == len(items):
        raise KeyError(site)
    reaction = isinstance(gra, StereoReactionGraph)
    data: dict[str, Any] = {**_fields(gra), **_stereo_fields(kept, reaction=reaction)}
    return type(gra)(**data)


def neighbors(gra: AnyGraph, /, i: int) -> tuple[int, ...]:
    """The sorted neighbours of atom `i`, over every bond (breaking and forming too).

    >>> neighbors(MolGraph(symbols=["O", "H", "H"], bonds=[(0, 1), (0, 2)]), 0)
    (1, 2)

    Raises:
        IndexError: If `i` is not an atom of the graph.
    """
    if not 0 <= i < len(gra.symbols):
        msg = f"Atom {i} is not in a graph of {len(gra.symbols)} atoms"
        raise IndexError(msg)
    return tuple(sorted(_nx(gra)[i]))


def is_determined(gra: StereoMolGraph | StereoReactionGraph, /) -> bool:
    """Whether every LS is determined (a workflow graph needs this).

    The `ts` slot of a change may stay undetermined (post-TS bifurcation, P5).

    >>> from protomol import Tetrahedral
    >>> g = StereoMolGraph(
    ...     symbols=["C", "F", "Cl", "Br", "H"],
    ...     bonds=[(0, 1), (0, 2), (0, 3), (0, 4)],
    ...     atom_stereo=[Tetrahedral(atoms=(0, 1, 2, 3, 4))],
    ... )
    >>> is_determined(g)
    False
    """
    lss: list[Stereo] = [*gra.atom_stereo, *gra.bond_stereo]
    if isinstance(gra, StereoReactionGraph):
        lss.extend(
            ls
            for change in gra.stereo_changes
            for ls in (change.reactant, change.product)
            if ls is not None
        )
    return all(map(_ls_is_determined, lss))


@functools.lru_cache(maxsize=1024)
def _nx(gra: AnyGraph) -> nx.Graph:
    """The graph as a frozen networkx graph, for the algorithms.

    Nodes carry `symbol`; a reaction graph's edges carry `change` ("breaking",
    "forming" or None); the graph carries `charge` and `spin`.
    """
    nxg = nx.Graph(charge=gra.charge, spin=gra.spin)
    nxg.add_nodes_from((i, {"symbol": symbol}) for i, symbol in enumerate(gra.symbols))
    if isinstance(gra, ReactionGraph | StereoReactionGraph):
        change = dict.fromkeys(gra.breaking, "breaking")
        change |= dict.fromkeys(gra.forming, "forming")
        nxg.add_edges_from((*bond, {"change": change.get(bond)}) for bond in gra.bonds)
    else:
        nxg.add_edges_from(gra.bonds)
    return nx.freeze(nxg)


# Validation


def _fill_omitted_charge(gra: AnyGraph) -> None:
    """Fill in an omitted charge from the first side whose fragments are given.

    This sets a field while the model validates, as `_fill_omitted_fragments_and_spin`
    does; the value set is then checked like a given one.
    """
    given = gra.model_fields_set
    if "charge" in given:
        return
    listed = [side for side in _fragment_sides(gra) if side.name in given]
    if listed:
        object.__setattr__(gra, "charge", sum(f.charge for f in listed[0].fragments))


def _fill_omitted_fragments_and_spin(gra: AnyGraph) -> None:
    """Fill in the fragments and `spin` where omitted (ADR 0001).

    A molecule graph, or a reaction graph's side, without fragments is read piece by
    piece as a connected graph would be: each connected piece has charge 0 (or the
    total, if it is the only one; a nonzero total with several pieces raises), and
    allows the spins of its unused valence (`_graph_valence_spins`). Given fragments
    must have spins their own unused valence allows. `_assign_spins` then finds the one
    assignment of fragment spins and total spin that fits the given `spin` and every
    side.

    This sets fields while the model validates: a validator that runs before the
    fields would turn JSON arrays into lists, which `from_json`'s strict mode rejects.
    The values set are then checked like given ones; `model_fields_set` still lists
    only the fields given.
    """
    given = gra.model_fields_set
    sides = _fragment_sides(gra)
    spin_sides = [_spin_side(gra, side, listed=side.name in given) for side in sides]
    spin, fragments = _assign_spins(spin_sides, gra.spin if "spin" in given else None)
    object.__setattr__(gra, "spin", spin)
    for side, side_fragments in zip(sides, fragments, strict=True):
        if side.name not in given:
            object.__setattr__(gra, side.name, side_fragments)


class _Piece(NamedTuple):
    """A fragment whose spin may be left to `_assign_spins`."""

    atoms: tuple[int, ...]
    charge: int
    allows: Sequence[int]  # the spins it allows
    any_spin: bool  # whether `allows` is every spin of its parity (a message says so)
    given: int | None = None  # its spin, if the caller gave one


class _SpinSide(NamedTuple):
    """A molecule graph or a reaction graph's side, as `_assign_spins` reads it."""

    pieces: Sequence[_Piece]
    whose: str  # the start of a clause about it: "the graph's "
    source: str  # what allows its pieces' spins: "unused valence allows"
    hint: str  # the argument that gives its fragment spins: "fragments"


def _assign_spins(
    sides: Sequence[_SpinSide], spin: int | None
) -> tuple[int, list[tuple[Fragment, ...]]]:
    """The one total spin and fragment spins that fit every side (ADR 0001).

    Each piece takes its given spin, which it must allow, or one it allows; each side's
    piece spins must couple to the total, which is `spin` if given. A reaction graph's
    two sides share the total. The constructors, `from_smiles` and
    `from_reaction_smiles` all fill in their spins here.

    Returns:
        The total spin and each side's fragments, in its pieces' order.

    Raises:
        ValueError: If a given piece spin isn't one the piece allows, or no
            assignment fits, or several do.
    """
    for side in sides:
        for piece in side.pieces:
            if not _given_spin_fits(piece):
                allowed = _allowed(piece.allows, any_spin=piece.any_spin)
                msg = (
                    f"Fragment {piece.atoms}: its {side.source} {allowed}, "
                    f"not {piece.given}"
                )
                raise ValueError(msg)
    choices = [_side_assignments(side) for side in sides]
    side_totals = [_coupled_totals(assignments) for assignments in choices]
    candidates = (
        [spin] if spin is not None else sorted(set.intersection(*map(set, side_totals)))
    )
    fits: dict[int, list[list[tuple[int, ...]]]] = {}
    for total in candidates:
        per_side = [
            [spins for spins in assignments if total in _coupled_spins(spins)]
            for assignments in choices
        ]
        if all(per_side):
            fits[total] = per_side
    if len(fits) != 1:
        listed = "; ".join(map(_side_allows, sides, side_totals))
        end = (
            "; give `spin`"
            if fits
            else ("; no spin fits them all" if spin is None else f", not {spin}")
        )
        msg = f"{listed[:1].upper()}{listed[1:]}{end}"
        raise ValueError(msg)
    ((total, per_side),) = fits.items()
    for side, assignments in zip(sides, per_side, strict=True):
        if len(assignments) > 1:
            msg = (
                f"With spin {total}, {side.whose}fragments "
                f"{[piece.atoms for piece in side.pieces]} could have spins "
                f"{', '.join(map(str, sorted(assignments)))}; give `{side.hint}`"
            )
            raise ValueError(msg)
    fragments = [
        tuple(
            Fragment(atoms=piece.atoms, charge=piece.charge, spin=piece_spin)
            for piece, piece_spin in zip(side.pieces, spins, strict=True)
        )
        for side, (spins,) in zip(sides, per_side, strict=True)
    ]
    return total, fragments


def _given_spin_fits(piece: _Piece) -> bool:
    """Whether a piece's spin, if given, is one it allows."""
    return piece.given is None or piece.given in piece.allows


def _side_assignments(side: _SpinSide) -> list[tuple[int, ...]]:
    """Every assignment of piece spins: each its given spin, or one it allows."""
    options = [
        piece.allows if piece.given is None else (piece.given,) for piece in side.pieces
    ]
    return list(itertools.product(*options))


def _coupled_totals(assignments: Iterable[Sequence[int]]) -> list[int]:
    """The total spins that any of the assignments of piece spins couple to."""
    return sorted(set().union(*map(_coupled_spins, assignments)))


def _side_allows(side: _SpinSide, totals: Sequence[int]) -> str:
    """'the graph's unused valence allows spins [0, 2]', for an error message."""
    if all(piece.given is not None for piece in side.pieces):
        given = [piece.given for piece in side.pieces if piece.given is not None]
        return f"{side.whose}{_spins_listed(given)} couple to {list(totals)}"
    any_spin = any(piece.any_spin for piece in side.pieces if piece.given is None)
    return f"{side.whose}{side.source} {_allowed(totals, any_spin=any_spin)}"


def _allowed(spins: Sequence[int], *, any_spin: bool) -> str:
    """'spins [0, 2]', or 'any spin', for an error message."""
    return "any spin" if any_spin else f"spins {list(spins)}"


def _spin_side(gra: AnyGraph, side: "_FragmentSide", *, listed: bool) -> _SpinSide:
    """A graph or side with its given fragments, or else its pieces, for spins.

    Raises:
        ValueError: If it is left without fragments, has several pieces, and the
            total charge isn't 0: which piece carries it isn't fixed.
    """
    if listed:
        pieces = [
            _Piece(
                f.atoms,
                f.charge,
                *_graph_valence_spins(gra, side, f.atoms, f.charge),
                f.spin,
            )
            for f in side.fragments
        ]
    else:
        components = _components(len(gra.symbols), side.bonds)
        if len(components) > 1 and gra.charge:
            msg = (
                f"{_WHICH[side.name]} has {len(components)} pieces, {components}, so "
                f"which carries charge {gra.charge} isn't fixed; give `{side.name}`"
            )
            raise ValueError(msg)
        pieces = [
            _Piece(
                atoms, gra.charge, *_graph_valence_spins(gra, side, atoms, gra.charge)
            )
            for atoms in components
        ]
    return _SpinSide(pieces, _WHOSE[side.name], "unused valence allows", side.name)


def _graph_valence_spins(
    gra: AnyGraph, side: "_FragmentSide", atoms: Sequence[int], charge: int
) -> tuple[range, bool]:
    """The spins a piece of a bare graph allows, and whether that is any spin.

    `atoms` are the piece's graph indices, and `side.bonds` the graph's bonds; this
    renumbers them for `_local_valence_spins`.

    Its unused valence u (`_unused_valence`) allows u, u - 2, ... down to 0 or 1,
    since any two of those electrons can pair. A charged piece, or one with an atom
    that has no standard valence or is bonded beyond its lowest, allows any spin of
    its electrons' parity, up to their number.
    """
    symbols = [gra.symbols[i] for i in atoms]
    return _local_valence_spins(symbols, _local_bonds(atoms, side.bonds), charge)


def _local_valence_spins(
    symbols: Sequence[str], bonds: Iterable[AtomPair], charge: int
) -> tuple[range, bool]:
    """The spins a connected piece's bonds without orders allow, as a graph by itself.

    `symbols` are the piece's alone, and `bonds` index them (see `_local_bonds`), not
    a larger graph (`_graph_valence_spins`). `from_smiles` uses it to tell a spin its
    drawing lacks.
    """
    electrons = _electrons(symbols, range(len(symbols))) - charge
    any_spin = range(electrons % 2, max(electrons, 0) + 1, 2)
    if charge:
        return any_spin, True
    u = _unused_valence(symbols, bonds)
    if u is None:
        return any_spin, True
    return range(u % 2, u + 1, 2), False


def _local_bonds(atoms: Sequence[int], bonds: Iterable[AtomPair]) -> list[AtomPair]:
    """A connected piece's bonds, renumbered so atom `atoms[k]` is k.

    `bonds` are a larger graph's; those that don't start in the piece are dropped.
    """
    local = {atom: k for k, atom in enumerate(atoms)}
    return [(local[i], local[j]) for i, j in bonds if i in local]


class _FragmentSide(NamedTuple):
    """A molecule graph, or one side of a reaction graph, with its fragments field."""

    name: str  # the fragments field
    bonds: list[AtomPair]
    fragments: tuple[Fragment, ...]


def _fragment_sides(gra: AnyGraph) -> list[_FragmentSide]:
    """The molecule graph, or a reaction graph's two sides, with their fragments.

    A reaction graph's reactant side is `bonds` without `forming`, and its product
    side `bonds` without `breaking`.
    """
    if isinstance(gra, MolGraph | StereoMolGraph):
        return [_FragmentSide("fragments", list(gra.bonds), gra.fragments)]
    return [
        _FragmentSide(
            "reactant_fragments",
            _bond_difference(gra.bonds, gra.forming),
            gra.reactant_fragments,
        ),
        _FragmentSide(
            "product_fragments",
            _bond_difference(gra.bonds, gra.breaking),
            gra.product_fragments,
        ),
    ]


# The start of a clause about a graph or side, by its fragments field
_WHOSE = {
    "fragments": "the graph's ",
    "reactant_fragments": "the reactant side's ",
    "product_fragments": "the product side's ",
}
_WHICH = {
    "fragments": "The graph",
    "reactant_fragments": "The reactant side",
    "product_fragments": "The product side",
}


def _unused_valence(symbols: Sequence[str], bonds: Iterable[AtomPair]) -> int | None:
    """The valence the atoms have left after `bonds`, from their lowest valences.

    The lowest valences are RDKit's defaults. None if an atom has no standard valence
    or is bonded beyond its lowest, so that u isn't fixed.
    """
    degrees = [0] * len(symbols)
    for i, j in bonds:
        degrees[i] += 1
        degrees[j] += 1
    unused = 0
    for symbol, degree in zip(symbols, degrees, strict=True):
        valence = _PERIODIC_TABLE.GetDefaultValence(symbol)
        if valence < 0 or degree > valence:
            return None
        unused += valence - degree
    return unused


def _bond_difference(
    bonds: Iterable[AtomPair], removed: Iterable[AtomPair]
) -> list[AtomPair]:
    """`bonds` without `removed`: a reaction graph's side."""
    skip = set(removed)
    return [bond for bond in bonds if bond not in skip]


def _electrons(symbols: Sequence[str], atoms: Iterable[int]) -> int:
    """The electrons of these atoms, neutral."""
    return sum(_ATOMIC_NUMBER[symbols[i]] for i in atoms)


def _atom_fragment_labels(gra: AnyGraph) -> list[tuple[int, ...]]:
    """Each atom's label from its fragment: its charge and spin, on each side.

    `(charge, spin)` on a molecule graph, `(reactant charge, reactant spin, product
    charge, product spin)` on a reaction graph.
    """
    labels: list[tuple[int, ...]] = [()] * len(gra.symbols)
    for side in _fragment_sides(gra):
        side_labels = [(0, 0)] * len(gra.symbols)
        for fragment in side.fragments:
            for i in fragment.atoms:
                side_labels[i] = (fragment.charge, fragment.spin)
        labels = [(*a, *b) for a, b in zip(labels, side_labels, strict=True)]
    return labels


def _relabel_fragments(
    fragments: Iterable[Fragment], new: Sequence[int] | Mapping[int, int]
) -> tuple[Fragment, ...]:
    """The fragments with each atom i replaced by `new[i]`, sorted."""
    return _sorted_fragments(
        tuple(
            Fragment(atoms=[new[i] for i in f.atoms], charge=f.charge, spin=f.spin)
            for f in fragments
        )
    )


def _components(n: int, bonds: Iterable[AtomPair]) -> list[tuple[int, ...]]:
    """The connected pieces of atoms 0 to n - 1, sorted, by lowest atom.

    Bonds to atoms outside 0 to n - 1 are ignored (`_fill_and_check_graph` reports
    them).
    """
    adjacency = _adjacency(n, ((i, j) for i, j in bonds if 0 <= i < n and 0 <= j < n))
    seen: set[int] = set()
    components: list[tuple[int, ...]] = []
    for start in range(n):
        if start in seen:
            continue
        piece, stack = {start}, [start]
        while stack:
            for j in adjacency[stack.pop()] - piece:
                piece.add(j)
                stack.append(j)
        seen |= piece
        components.append(tuple(sorted(piece)))
    return components


def _coupled_spins(spins: Collection[int]) -> range:
    """The total spins (2S) that fragment spins can couple to.

    From the largest minus the rest, or the parity of the sum (0 or 1), up to the sum.
    """
    total = sum(spins)
    lowest = max(total % 2, 2 * max(spins, default=0) - total)
    return range(lowest, total + 1, 2)


def _spins_listed(spins: Collection[int]) -> str:
    """'fragment spins 1 and 1', for an error message."""
    *rest, last = [str(spin) for spin in spins] or ["(none)"]
    return (
        f"fragment spins {', '.join(rest)} and {last}"
        if rest
        else f"fragment spins {last}"
    )


def _check_fragments(gra: _Graph, side: "_FragmentSide") -> None:
    """Given fragments are the side's pieces, with their parity and the total charge.

    Their spins are checked against the total by `_assign_spins`.
    """
    name, bonds, fragments = side
    n = len(gra.symbols)
    outside = sorted({i for f in fragments for i in f.atoms if i >= n})
    if outside:
        msg = f"Fragment atoms {outside} are outside 0 to {n - 1}"
        raise ValueError(msg)
    listed = [f.atoms for f in fragments]
    components = _components(n, bonds)
    if listed != components:
        msg = (
            f"The {name.replace('_', ' ')}' atoms {listed} must be the connected "
            f"pieces {components}"
        )
        raise ValueError(msg)
    for fragment in fragments:
        electrons = _electrons(gra.symbols, fragment.atoms) - fragment.charge
        if (electrons - fragment.spin) % 2:
            msg = (
                f"Fragment {fragment.atoms}: spin {fragment.spin} has the wrong parity "
                f"for {electrons} electrons"
            )
            raise ValueError(msg)
    charges = [f.charge for f in fragments]
    if sum(charges) != gra.charge:
        msg = f"Fragment charges {charges} don't sum to the charge {gra.charge}"
        raise ValueError(msg)


def _add_changing_bonds(gra: ReactionGraph | StereoReactionGraph) -> None:
    """Set `bonds` to every bond: those given, and the breaking and forming bonds.

    This sets a field while the model validates, as `_fill_omitted_fragments_and_spin`
    does; each field is already normalized.
    """
    bonds = tuple(sorted({*gra.bonds, *gra.breaking, *gra.forming}))
    object.__setattr__(gra, "bonds", bonds)


def _check_changing_bonds(gra: ReactionGraph | StereoReactionGraph) -> None:
    """Breaking and forming bonds are disjoint."""
    both = sorted(set(gra.breaking) & set(gra.forming))
    if both:
        msg = f"Bonds {both} are both breaking and forming"
        raise ValueError(msg)


def _sorted_by_site[T: Stereo | StereoChange](
    items: Iterable[T], what: str
) -> tuple[T, ...]:
    """The items sorted by site (atom sites first), raising if two share a site."""
    by_site: dict[_Site, T] = {}
    for item in items:
        key = _site(item)
        if key in by_site:
            msg = f"Two {what} on site {key}"
            raise ValueError(msg)
        by_site[key] = item
    return tuple(by_site[key] for key in sorted(by_site, key=_site_key))


def _check_stereo(gra: _StereoGraph) -> None:
    """Check each LS against the bonds of the side where it lives (P30)."""
    n = len(gra.symbols)
    lss = [*gra.atom_stereo, *gra.bond_stereo]
    if isinstance(gra, StereoMolGraph):
        adjacency = _adjacency(n, gra.bonds)
        for ls in lss:
            _check_ls(ls, adjacency, exact=True)
        return
    both = {_site(ls) for ls in lss} & {_site(c) for c in gra.stereo_changes}
    if both:
        msg = f"Sites both unchanged and changing: {sorted(both, key=_site_key)}"
        raise ValueError(msg)
    reactant = _adjacency(n, set(gra.bonds) - set(gra.forming))
    product = _adjacency(n, set(gra.bonds) - set(gra.breaking))
    whole = _adjacency(n, gra.bonds)
    # An unchanged LS holds on both sides
    for ls in lss:
        _check_ls(ls, reactant, exact=True)
        _check_ls(ls, product, exact=True)
    # A changing LS holds on its side; the TS slot only needs bonded atoms (a reacting
    # centre can have five neighbours in the TS graph)
    for change in gra.stereo_changes:
        if change.reactant:
            _check_ls(change.reactant, reactant, exact=True)
        if change.product:
            _check_ls(change.product, product, exact=True)
        if change.ts:
            _check_ls(change.ts, whole, exact=False)


def _adjacency(n: int, bonds: Iterable[AtomPair]) -> dict[int, set[int]]:
    adjacency: dict[int, set[int]] = {i: set() for i in range(n)}
    for i, j in bonds:
        adjacency[i].add(j)
        adjacency[j].add(i)
    return adjacency


def _check_ls(ls: Stereo, adjacency: _Adjacency, *, exact: bool) -> None:
    """Check that `ls` lists the neighbours of its atoms.

    With `exact`, the listed atoms are exactly the neighbours. Without it, each is a
    neighbour (the TS slot).
    """
    atoms = {atom for atom in (*ls.atoms, *_chain(ls)) if atom is not None}
    missing = atoms - set(adjacency)
    if missing:
        msg = f"LS {ls} has atoms {sorted(missing)} that are not in the graph"
        raise ValueError(msg)
    if isinstance(ls, _ATOM_KINDS):
        center, *neighbors_ = ls.atoms
        _check_neighbors(ls, center, neighbors_, adjacency[center], exact=exact)
        return
    a, b, end1, end2, c, d = ls.atoms
    path = [end1, *ls.chain, end2]
    for i, j in itertools.pairwise(path):
        if j not in adjacency[i]:
            msg = f"LS {ls}: {path} is not a path of bonds"
            raise ValueError(msg)
    if exact:
        bad = [atom for atom in ls.chain if len(adjacency[atom]) != 2]  # noqa: PLR2004
        if bad:
            msg = f"LS {ls}: inner chain atoms {bad} don't have two neighbours"
            raise ValueError(msg)
    _check_neighbors(ls, end1, (a, b), set(adjacency[end1]) - {path[1]}, exact=exact)
    _check_neighbors(ls, end2, (c, d), set(adjacency[end2]) - {path[-2]}, exact=exact)


def _check_neighbors(
    ls: Stereo,
    atom: int,
    listed: Collection[int | None],
    neighbors_: Collection[int],
    *,
    exact: bool,
) -> None:
    """Check the atoms that `ls` lists for `atom` against its neighbours."""
    listed = sorted(n for n in listed if n is not None)
    neighbors_ = sorted(neighbors_)
    ok = (
        listed == neighbors_
        if exact
        else len(set(listed)) == len(listed) and set(listed) <= set(neighbors_)
    )
    if not ok:
        rule = "exactly" if exact else "only"
        msg = (
            f"LS {ls} lists {listed} on atom {atom}, which must be {rule} its "
            f"neighbours {neighbors_}"
        )
        raise ValueError(msg)


# Helpers


def _chain(ls: Stereo) -> tuple[int, ...]:
    return () if isinstance(ls, _ATOM_KINDS) else ls.chain


def _site(item: Stereo | StereoChange) -> _Site:
    """The site of an LS, or of a change's LS (they share one)."""
    if isinstance(item, StereoChange):
        item = next(ls for ls in (item.reactant, item.product, item.ts) if ls)
    return _ls_site(item)


def _normal_site(site: _Site) -> _Site:
    if isinstance(site, tuple):
        i, j = site
        return (min(i, j), max(i, j))
    return site


def _site_key(site: _Site) -> tuple[int, ...]:
    """Atom sites by centre, then bond sites by end pair."""
    return (0, site) if isinstance(site, int) else (1, *site)


def _stereo_items(gra: AnyGraph) -> tuple[Stereo | StereoChange, ...]:
    """Every LS and change of the graph (none for a graph without stereo)."""
    if isinstance(gra, MolGraph | ReactionGraph):
        return ()
    items: tuple[Stereo | StereoChange, ...] = (*gra.atom_stereo, *gra.bond_stereo)
    if isinstance(gra, StereoReactionGraph):
        items += gra.stereo_changes
    return items


def _fields(gra: AnyGraph) -> dict[str, Any]:
    """The fields of the graph without `type`, to build a graph of another type."""
    return {name: value for name, value in gra if name != "type"}


def _stereo_fields(
    items: Iterable[Stereo | StereoChange], *, reaction: bool
) -> dict[str, list[Any]]:
    """The stereo fields that hold `items` (the constructor sorts them)."""
    items = list(items)
    fields: dict[str, list[Any]] = {
        "atom_stereo": [x for x in items if isinstance(x, _ATOM_KINDS)],
        "bond_stereo": [x for x in items if isinstance(x, PlanarBond | AtropBond)],
    }
    if reaction:
        fields["stereo_changes"] = [x for x in items if isinstance(x, StereoChange)]
    return fields
