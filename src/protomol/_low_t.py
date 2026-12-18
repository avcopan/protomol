"""`low_t(gra)`: the low-T scheme's sites on any graph (P54, P57).

The sites come from a perceived Lewis structure (`_lewis`) through the pipeline
`from_smiles` and `from_geometry` share (`_from_rdkit_mol`); the given graph's parities
are kept where it has the same site.
"""

import itertools
import math
import warnings
from typing import Any, overload

from ._backend import Matchable, matchable
from ._compare import _isomorphism
from ._lewis import _lewis
from ._reaction import products, reactants, relabel
from ._smiles import _MAX_CONFIGURATIONS, _from_rdkit_mol, _is_terminal_group
from ._stereo import AtropBond, PlanarBond, Stereo, StereoChange, invert, isomers, site
from ._ts import (
    _centres,
    _reacting_core,
    _ts_sites,
    _undetermined,
    _with_ts_slot,
)
from ._types import (
    MolGraph,
    ReactionGraph,
    StereoMolGraph,
    StereoReactionGraph,
    _Graph,
    _Site,
    _site,
    _site_key,
    _stereo_fields,
    neighbors,
    with_stereo,
)


@overload
def low_t(gra: MolGraph | StereoMolGraph, /) -> StereoMolGraph: ...
@overload
def low_t(gra: ReactionGraph | StereoReactionGraph, /) -> StereoReactionGraph: ...
def low_t(
    gra: MolGraph | StereoMolGraph | ReactionGraph | StereoReactionGraph, /
) -> StereoMolGraph | StereoReactionGraph:
    """The graph with the low-T scheme's stereo sites (P54), keeping its parities.

    The sites are perceived on a Lewis structure of the graph. A site the graph already
    has keeps its LS and parity; a site the scheme drops loses its LS; a site it adds
    is undetermined, or fixed if it is trivial. No parity is invented, so a plain graph
    gets the sites with only the trivial ones fixed. `low_t` is idempotent, and leaves
    the output of `from_smiles` and `from_geometry` as it is, except where the rules
    depend on which Lewis structure is read (open question 11).

    A reaction graph's two sides are reassigned separately: each `StereoChange` slot
    follows its side's site, and a change left with no LS on either side is removed
    (no TS-only sites, P68). A
    change at a TS site gets its `ts` slot by the TS-slot rules (P70; the scheme's
    choice, P84), keeping the given one where the rules allow it; where they allow two
    (the twisted TSs of a rotation), it is their LS undetermined, for `stereoisomers`
    to split. Other `ts` slots are kept as they are.

    On a reaction graph, a parity the scheme fixed because its site is trivial on a
    species is opened again unless the site is also trivial on the reaction graph
    (P94): a CH2 one of whose H moves, or an exchanging CH3, is undetermined; a
    spectator CH3 stays fixed. A parity the input graph gave is kept.

    >>> from protomol import from_smiles, without_stereo
    >>> gra = from_smiles("C[C@H](N)CC")
    >>> low_t(without_stereo(gra)).atom_stereo[1].parity is None  # C1: undetermined
    True
    >>> low_t(gra) == gra
    True

    Raises:
        GraphError: If no Lewis structure fits the bonds, charge and spin.
    """
    if isinstance(gra, MolGraph | StereoMolGraph):
        return _low_t_species(gra)
    rct = _low_t_species(reactants(gra))
    prd = _low_t_species(products(gra))
    rls = {_site(ls): ls for ls in (*rct.atom_stereo, *rct.bond_stereo)}
    pls = {_site(ls): ls for ls in (*prd.atom_stereo, *prd.bond_stereo)}
    ts = (
        {_site(c): c.ts for c in gra.stereo_changes if c.ts is not None}
        if isinstance(gra, StereoReactionGraph)
        else {}
    )
    items: list[Stereo | StereoChange] = []
    for key in sorted(rls.keys() | pls.keys(), key=_site_key):
        r, p, t = rls.get(key), pls.get(key), ts.get(key)
        if r == p and t is None:
            assert r is not None  # noqa: S101 (for the type checker)
            items.append(r)
        else:
            items.append(StereoChange(reactant=r, product=p, ts=t))
    data: dict[str, Any] = {
        **_base_fields(gra),
        "reactant_fragments": gra.reactant_fragments,
        "product_fragments": gra.product_fragments,
        "breaking": gra.breaking,
        "forming": gra.forming,
    }
    rxn = _with_ts_slot(
        StereoReactionGraph(**data, **_stereo_fields(items, reaction=True))
    )
    fixed = _fixed_sides(gra, rct, "reactant") | _fixed_sides(gra, prd, "product")
    return _reaction_trivial(rxn, fixed)


def _low_t_species(gra: MolGraph | StereoMolGraph) -> StereoMolGraph:
    """`low_t` of a species graph."""
    perceived = _from_rdkit_mol(
        _lewis(gra), charge=gra.charge, spin=gra.spin, fragments=gra.fragments
    )
    if not isinstance(gra, StereoMolGraph):
        return perceived
    given = {site(ls): ls for ls in (*gra.atom_stereo, *gra.bond_stereo)}
    lss = [
        _kept(given.get(site(ls)), ls)
        for ls in (*perceived.atom_stereo, *perceived.bond_stereo)
    ]
    return StereoMolGraph(
        **_base_fields(gra),
        fragments=gra.fragments,
        **_stereo_fields(lss, reaction=False),
    )


def _base_fields(gra: _Graph) -> dict[str, Any]:
    """The atoms, bonds, charge and spin of a graph."""
    return {name: getattr(gra, name) for name in ("symbols", "bonds", "charge", "spin")}


def _kept(given: Stereo | None, perceived: Stereo) -> Stereo:
    """The given LS if it is the perceived site's LS with a parity, else the perceived.

    The same site means the same kind on the same atoms (and chain): the given LS
    keeps its parity (and its atom order). A given LS without a parity gives way to
    the perceived one, which may be fixed as trivial.
    """
    if (
        given is None
        or given.parity is None
        or type(given) is not type(perceived)
        or set(given.atoms) != set(perceived.atoms)
    ):
        return perceived
    if isinstance(given, PlanarBond | AtropBond):
        assert isinstance(perceived, PlanarBond | AtropBond)  # noqa: S101
        if set(given.chain) != set(perceived.chain):
            return perceived
    return given


def _fixed_sides(
    gra: ReactionGraph | StereoReactionGraph, side: StereoMolGraph, name: str
) -> set[tuple[str, _Site]]:
    """The (side, site) of each parity `low_t` fixed on a side, not given by `gra`."""
    given: dict[_Site, Stereo] = {}
    if isinstance(gra, StereoReactionGraph):
        gside = reactants(gra) if name == "reactant" else products(gra)
        given = {_site(ls): ls for ls in (*gside.atom_stereo, *gside.bond_stereo)}
    return {
        (name, _site(ls))
        for ls in (*side.atom_stereo, *side.bond_stereo)
        if ls.parity is not None and given.get(_site(ls)) != ls
    }


def _reaction_trivial(
    gra: StereoReactionGraph, fixed: set[tuple[str, _Site]]
) -> StereoReactionGraph:
    """`gra` with each parity in `fixed` opened unless trivial on the reaction graph.

    `fixed` holds the (side, site) of each parity `low_t` fixed as trivial on a species
    (P94). An unchanged LS is trivial if two equal terminal groups at it don't react
    (`_spectator_twins`), else if inverting it gives the same reaction graph. A side
    slot of a change is tested alone (`_opened_change`). Each test holds for every
    configuration of the other undetermined sites (`_is_reaction_trivial`). The `ts`
    slots are then set again by the rules.

    The pass repeats until it opens nothing: opening a site can make another that
    looked trivial non-trivial (at a urea C(NH2)2, the C looks trivial while both N
    parities are fixed and equal, and isn't once they are open).

    The tests of one call share a `_Memo`, which makes the later passes cheap without
    changing a result.
    """
    memo = _Memo()
    while (opened := _reaction_trivial_pass(gra, fixed, memo)) is not gra:
        gra = opened
    return gra


class _Memo:
    """What the tests of one `_reaction_trivial` call share; it changes no result.

    `_settled` is memoized, and so is `matchable`. The maps that showed a site trivial
    are kept, and a later comparison at that site first tries them by labelled
    equality (`relabel(gra1, m) == gra2` is a map `isomorphism` would accept), so VF2
    runs only when none fits. A site is usually trivial by one map (two twin H swapped),
    whatever the configuration of the others, and a later pass multiplies those
    configurations by each site it opened.
    """

    def __init__(self) -> None:
        self._settled: dict[StereoReactionGraph, StereoReactionGraph] = {}
        self._matchable: dict[StereoReactionGraph, Matchable] = {}
        self._maps: dict[_Site, list[tuple[int, ...]]] = {}

    def settled(self, gra: StereoReactionGraph) -> StereoReactionGraph:
        """`_settled(gra)`."""
        if gra not in self._settled:
            self._settled[gra] = _settled(gra)
        return self._settled[gra]

    def isomorphic(
        self, key: _Site, gra1: StereoReactionGraph, gra2: StereoReactionGraph
    ) -> bool:
        """Whether `isomorphism(gra1, gra2)` finds a map, in a test at site `key`."""
        maps = self._maps.setdefault(key, [])
        if any(relabel(gra1, m) == gra2 for m in maps):
            return True
        m = _isomorphism(gra1, gra2, self._match(gra1), self._match(gra2))
        if m is None:
            return False
        maps.append(m)
        return True

    def _match(self, gra: StereoReactionGraph) -> Matchable:
        if gra not in self._matchable:
            self._matchable[gra] = matchable(gra)
        return self._matchable[gra]


def _reaction_trivial_pass(
    gra: StereoReactionGraph, fixed: set[tuple[str, _Site]], memo: _Memo
) -> StereoReactionGraph:
    """One pass of `_reaction_trivial`: `gra` itself if it opens nothing."""
    if not fixed:
        return gra
    core = _reacting_core(gra)
    rct = reactants(gra)
    items: list[Stereo | StereoChange] = [
        _undetermined(ls)
        for ls in (*gra.atom_stereo, *gra.bond_stereo)
        if ls.parity is not None
        and ("reactant", _site(ls)) in fixed
        and not _spectator_twins(ls, rct, core)
        and not _is_reaction_trivial(gra, invert(ls), memo)
    ]
    items += [
        opened
        for c in gra.stereo_changes
        if (opened := _opened_change(gra, c, fixed, memo)) is not None
    ]
    if not items:
        return gra
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # `low_t` warned once already
        return _settled(with_stereo(gra, *items))


def _opened_change(
    gra: StereoReactionGraph,
    c: StereoChange,
    fixed: set[tuple[str, _Site]],
    memo: _Memo,
) -> StereoChange | None:
    """The change with each fixed side slot opened that isn't trivial, or None.

    Each side is tested alone: inverted, the other side kept, the `ts` slot by the
    rules. No twin shortcut: swapping two spectator twins inverts both sides at once,
    so it makes one side a free choice, not both (an exchanging CH3's retention
    against inversion is real).
    """
    sides = {"reactant": c.reactant, "product": c.product}
    new = dict(sides)
    for name, ls in sides.items():
        if ls is None or ls.parity is None or (name, _site(c)) not in fixed:
            continue
        flipped = StereoChange(**{**sides, name: invert(ls)})
        if not _is_reaction_trivial(gra, flipped, memo):
            new[name] = _undetermined(ls)
    return None if new == sides else StereoChange(**new)


def _is_reaction_trivial(
    gra: StereoReactionGraph, item: Stereo | StereoChange, memo: _Memo
) -> bool:
    """Whether `item` at its site gives the same reaction graph, whatever the others.

    "The others" are the other undetermined sites (an unchanged LS, a side slot), each
    in each of its configurations, up to `_MAX_CONFIGURATIONS` in all, as `_is_trivial`
    does on a species; the `ts` slots follow by the rules (`_settled`).
    """
    key = _site(item)
    others: list[list[Stereo] | list[StereoChange]] = [
        list(isomers(ls))
        for ls in (*gra.atom_stereo, *gra.bond_stereo)
        if ls.parity is None and _site(ls) != key
    ]
    others += [
        configs
        for c in gra.stereo_changes
        if _site(c) != key and len(configs := _side_configurations(c)) > 1
    ]
    if math.prod(len(o) for o in others) > _MAX_CONFIGURATIONS:
        others = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # a change no rule covers: `low_t` warned once
        for config in itertools.product(*others):
            base = with_stereo(gra, *config)
            flipped = with_stereo(base, item)
            if not memo.isomorphic(key, memo.settled(base), memo.settled(flipped)):
                return False
    return True


def _side_configurations(c: StereoChange) -> list[StereoChange]:
    """Each configuration of a change's undetermined side slots, its `ts` slot unset."""
    options = [
        [None] if ls is None else list(isomers(ls)) if ls.parity is None else [ls]
        for ls in (c.reactant, c.product)
    ]
    return [StereoChange(reactant=r, product=p) for r, p in itertools.product(*options)]


def _settled(gra: StereoReactionGraph) -> StereoReactionGraph:
    """`gra` with each TS site's `ts` slot set again by the rules from its sides."""
    sites = set(_ts_sites(gra))
    cleared = [
        StereoChange(reactant=c.reactant, product=c.product)
        for c in gra.stereo_changes
        if _site(c) in sites and (c.reactant is not None or c.product is not None)
    ]
    return _with_ts_slot(with_stereo(gra, *cleared) if cleared else gra)


def _spectator_twins(ls: Stereo, side: StereoMolGraph, core: frozenset[int]) -> bool:
    """Whether a centre of `ls` has two equal terminal groups that don't react.

    Swapping the two groups is then an automorphism of the reaction graph, so the
    unchanged LS is trivial on it whatever the other sites (P94).
    """
    for centre, subs in _centres(ls):
        keys = []
        for i in subs:
            if i is None or not _is_terminal_group(side, i, centre):
                continue
            group = {i, *neighbors(side, i)} - {centre}
            if group & core:
                continue
            keys.append((side.symbols[i], len(neighbors(side, i))))
        if len(keys) != len(set(keys)):
            return True
    return False
