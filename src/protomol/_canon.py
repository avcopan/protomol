"""The canonical form of a graph, its canonical JSON (P17, P22, P46), and mirror images.

The numbering is the back-end's `canon_atom_num` (stereomolgraph's `canon` branch),
which sees the atoms, the bonds, the breaking and forming bonds, the LS and the stereo
changes. Any two canonical numberings of one graph differ by an automorphism, which
leaves the relabelled graph unchanged, so the canonical graph and its JSON depend only
on the graph, not on how its atoms are numbered. `charge` and `spin` are carried over as
they are.

A chain LS (P15) isn't seen by the back-end's numbering, since stereomolgraph can't hold
one, and neither are the fragments' charges and spins (ADR 0001), so protomol breaks the
tie (P92): of the numberings that differ by an automorphism of the graph without its
chain LS and fragment values, it keeps the one with the smallest canonical JSON. A graph
with neither (no chain LS, and fragments all of one charge and spin) gets the back-end's
numbering as it is (P45).
"""

from typing import Any

from ._backend import ChainItem, automorphisms, canon_numbering, chain_items
from ._json import to_json
from ._reaction import relabel, reverse
from ._stereo import (
    AtropBond,
    Octahedral,
    PlanarBond,
    Stereo,
    StereoChange,
    Tetrahedral,
    TrigonalBipyramidal,
    invert,
)
from ._types import (
    AnyGraph,
    MolGraph,
    ReactionGraph,
    StereoMolGraph,
    StereoReactionGraph,
    _fields,
)


def canonical_form[G: AnyGraph](gra: G, /) -> tuple[G, tuple[int, ...]]:
    """The canonical graph and the atom map to it: `(canonical, atom_map)`.

    Atom k of `canonical` is atom `atom_map[k]` of `gra` (AutoStorage's `atom_map`
    direction, P22), so `canonical == relabel(gra, atom_map)`. Two graphs are the same
    up to atom numbering exactly when their canonical graphs are equal, chain LS
    included (P92).

    >>> from protomol import from_smiles
    >>> canonical, atom_map = canonical_form(from_smiles("OC"))
    >>> canonical.symbols, atom_map
    (('C', 'O', 'H', 'H', 'H', 'H'), (1, 0, 2, 3, 4, 5))
    >>> canonical == canonical_form(from_smiles("CO"))[0]
    True
    """
    atom_map = canon_numbering(gra)
    canonical = relabel(gra, atom_map)
    if chain_items(canonical) or _has_fragment_values(canonical):
        tie_break = _smallest_relabelling(canonical)
        atom_map = tuple(atom_map[i] for i in tie_break)
        canonical = relabel(gra, atom_map)
    return canonical, atom_map


def _smallest_relabelling(canonical: AnyGraph) -> tuple[int, ...]:
    """The automorphism (chain LS and fragment values aside) with the smallest JSON.

    The back-end's canonical graphs of one graph differ by such an automorphism, so the
    set of candidates, and its smallest, doesn't depend on the input numbering (P92).
    The candidates differ only in their chain items and in which atoms get which
    fragment values, so one per image of the chain items' atoms and of the fragment
    values is enough.
    """
    atoms = sorted(_atoms(chain_items(canonical)))
    values = _fragment_values(canonical)
    candidates: dict[tuple[object, ...], tuple[int, ...]] = {}
    for aut in automorphisms(canonical):
        new = {i: k for k, i in enumerate(aut)}
        key = (tuple(new[i] for i in atoms), tuple(values[i] for i in aut))
        candidates.setdefault(key, aut)
    return min(candidates.values(), key=lambda aut: to_json(relabel(canonical, aut)))


def _fragment_values(gra: AnyGraph) -> list[tuple[int, int]]:
    """Each atom's fragment charge and spin (all equal on a reaction graph, for now)."""
    values = [(0, 0)] * len(gra.symbols)
    if isinstance(gra, MolGraph | StereoMolGraph):
        for fragment in gra.fragments:
            for i in fragment.atoms:
                values[i] = (fragment.charge, fragment.spin)
    return values


def _has_fragment_values(gra: AnyGraph) -> bool:
    """Whether the fragments differ in charge or spin, which the numbering can't see."""
    return len(set(_fragment_values(gra))) > 1


def _atoms(items: frozenset[ChainItem]) -> set[int]:
    """The atoms of chain items: chain LS, or stereo changes with one in a slot."""
    lss: list[Stereo] = []
    for item in items:
        if isinstance(item, StereoChange):
            lss.extend(
                s for s in (item.reactant, item.product, item.ts) if s is not None
            )
        else:
            lss.append(item)
    atoms: set[int] = set()
    for ls in lss:
        atoms.update(i for i in ls.atoms if i is not None)
        if isinstance(ls, PlanarBond | AtropBond):
            atoms.update(ls.chain)
    return atoms


def canonical_json(gra: AnyGraph, /) -> str:
    """The JSON of the canonical graph: `to_json(canonical_form(gra)[0])`.

    The value AutoStorage stores for a graph identity (P47).

    >>> from protomol import from_smiles
    >>> canonical_json(from_smiles("OC")) == canonical_json(from_smiles("CO"))
    True
    """
    canonical, _ = canonical_form(gra)
    return to_json(canonical)


def canonical_direction[R: ReactionGraph | StereoReactionGraph](
    gra: R, /
) -> tuple[R, bool]:
    """`gra` or its reverse with the smaller canonical JSON, and whether reversed.

    A reaction graph and its `reverse` describe one TS from the two sides, and their
    canonical forms differ. This picks one of them by comparing `canonical_json`, so
    the result is the same for both, up to atom numbering if the two are equal (a
    symmetric self-reaction, where a tie keeps `gra`). Atom indices are kept, so an
    atom map from `canonical_form` of the result applies to the input's atoms as
    they are. `canonical_form` itself stays faithful to its input.

    The canonical TS, the same for a TS, its reverse and their mirror images (P60),
    is `canonical_direction(canonical_enantiomer(gra))`.

    >>> from protomol import examples
    >>> ts = examples.abstraction_ts()
    >>> chosen, flipped = canonical_direction(ts)
    >>> chosen2, flipped2 = canonical_direction(reverse(ts))
    >>> chosen == chosen2, flipped != flipped2
    (True, True)
    """
    rev = reverse(gra)
    if canonical_json(rev) < canonical_json(gra):
        return rev, True
    return gra, False


# Mirror images (P50, P60)

# The kinds whose determined LS has a mirror image other than itself
_CHIRAL_KINDS = (Tetrahedral, TrigonalBipyramidal, Octahedral, AtropBond)


def enantiomer[G: AnyGraph](gra: G, /) -> G:
    """The mirror image: every chiral LS inverted, atom indices kept.

    `Tetrahedral`, `AtropBond`, `TrigonalBipyramidal` and `Octahedral` LS with a
    parity flip it, and so do the slots of a reaction graph's stereo changes;
    `PlanarBond` and `SquarePlanar` (their own mirror images) and undetermined LS are
    kept as they are. A graph without stereo fields is returned unchanged. Being
    index-aligned, the result needs no atom map: the geometry reflected through a
    plane is a geometry of it. A trivial site's fixed LS (a CH3 carbon's) is inverted
    too, as reading the reflected geometry would give it (P75); it describes the same
    configuration, so compare results by canonical JSON, not `==`.

    >>> from protomol import from_smiles
    >>> gra = from_smiles("C[C@H](O)/C=C/C")
    >>> canonical_json(enantiomer(gra)) == canonical_json(
    ...     from_smiles("C[C@@H](O)/C=C/C")
    ... )
    True
    >>> enantiomer(enantiomer(gra)) == gra
    True
    """
    if not isinstance(gra, StereoMolGraph | StereoReactionGraph):
        return gra
    data: dict[str, Any] = _fields(gra)
    data["atom_stereo"] = [_mirror_ls(ls) for ls in gra.atom_stereo]
    data["bond_stereo"] = [_mirror_ls(ls) for ls in gra.bond_stereo]
    if isinstance(gra, StereoReactionGraph):
        data["stereo_changes"] = [
            StereoChange(
                reactant=_mirror_slot(c.reactant),
                product=_mirror_slot(c.product),
                ts=_mirror_slot(c.ts),
            )
            for c in gra.stereo_changes
        ]
    return type(gra)(**data)


def is_chiral(gra: AnyGraph, /) -> bool:
    """Whether the graph differs from its mirror image, up to atom numbering.

    `canonical_json(enantiomer(gra)) != canonical_json(gra)`. A reaction graph is
    compared in its canonical direction, since direction has nothing to do with
    chirality (P75): N inversion, whose mirror image is its own reverse, is achiral.

    >>> from protomol import from_smiles
    >>> is_chiral(from_smiles("C[C@H](O)CC")), is_chiral(from_smiles("C[C@H](O)C"))
    (True, False)
    >>> is_chiral(from_smiles("C[C@@H](O)[C@@H](O)C"))  # meso
    False
    """
    return _mirror_key(enantiomer(gra)) != _mirror_key(gra)


def canonical_enantiomer[G: AnyGraph](gra: G, /) -> G:
    """`gra` or its `enantiomer`, whichever has the smaller canonical JSON.

    A reproducible choice of one of two mirror images (like InChI's `/m0`); a tie
    (an achiral graph) keeps `gra`. Atom indices are kept. On a reaction graph the
    choice doesn't depend on its direction (P60): each of the two is compared in its
    canonical direction, `canonical_json(canonical_direction(x)[0])`, and the winner
    is returned in `gra`'s direction.

    >>> from protomol import from_smiles
    >>> r, s = from_smiles("C[C@H](O)CC"), from_smiles("C[C@@H](O)CC")
    >>> canonical_json(canonical_enantiomer(r)) == canonical_json(s)
    True
    >>> canonical_enantiomer(s) == s
    True
    """
    mirror = enantiomer(gra)
    if _mirror_key(mirror) < _mirror_key(gra):
        return mirror
    return gra


def _mirror_key(gra: AnyGraph) -> str:
    """The canonical JSON, in the canonical direction for a reaction graph (P60)."""
    if isinstance(gra, ReactionGraph | StereoReactionGraph):
        return canonical_json(canonical_direction(gra)[0])
    return canonical_json(gra)


def _mirror_ls[S: Stereo](ls: S) -> S:
    return invert(ls) if isinstance(ls, _CHIRAL_KINDS) else ls


def _mirror_slot(ls: Stereo | None) -> Stereo | None:
    return None if ls is None else _mirror_ls(ls)
