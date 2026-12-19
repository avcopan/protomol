# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

## [0.0.8] - 2026-12-18

### Added

- `AtomPair` (`tuple[int, int]`), the public name for the atom pairs in signatures,
  fields and results, which used private aliases (avcopan/protomol#16).
- `Fragment(atoms, charge, spin)` and a `fragments` field on `MolGraph` and
  `StereoMolGraph`, the last field: one record per connected piece, by lowest atom. The
  constructor holds each fragment's atoms to one connected piece, the charges to sum to
  `charge`, and `spin` to a value the fragment spins can couple to. Left out, each
  connected piece is read as a connected graph would be (charge 0, the spins its unused
  valence allows), and the fragments are filled in when exactly one assignment fits;
  given, `charge` may be left out (the sum of the fragment charges). `fragments` counts in `==`, `isomorphism`, `deduplicate` and the canonical form,
  so singlet `[CH3].[CH3]` and `[CH3+].[CH3-]` are different species (ADR 0001,
  avcopan/protomol#19).
- `from_smiles(..., fragment_spins=...)`: one spin per fragment, in SMILES order, each
  one its drawn radicals allow, where the total doesn't settle them (`[CH2].[CH2]` with
  spin 2) (avcopan/protomol#25, avcopan/protomol#28).
- `split(gra)` and `combine(*graphs, spin=None)` for `MolGraph` and `StereoMolGraph`.
  `split` gives one connected graph per fragment, in fragment order, each numbering its
  atoms from 0 in their order in `gra`, with its LS. `combine` joins connected graphs as
  fragments, the atoms of each following those of the one before; the spin is inferred
  only when the fragment spins couple to one total. `combine(*split(g), spin=g.spin)` is
  `g` up to `relabel`; graphs of mixed types raise `GraphError` (avcopan/protomol#20,
  avcopan/protomol#28).
- `reactant_fragments` and `product_fragments` on `ReactionGraph` and
  `StereoReactionGraph`, the last fields: each side's fragments, held to its connected
  pieces like a molecule graph's, against the one `charge` and `spin`. A side that
  leaves them out is read piece by piece, as a molecule graph is; they may differ with no bond change (an electron
  transfer). `reaction_graph` takes each side's fragments, `reactants` and `products`
  return them, `reverse` swaps them, and `relabel`, `isomorphism`, the canonical form
  and the JSON carry them (ADR 0001, avcopan/protomol#22).
- `from_reaction_smiles(..., reactant_fragment_spins=..., product_fragment_spins=...)`:
  one spin per fragment of that side, in SMILES order, as `from_smiles`'s
  `fragment_spins` (avcopan/protomol#22).
- `from_geometry(geo, fragments=...)`: one `Fragment` per perceived connected piece,
  checked against the pieces and the geometry's charge and spin. Left out, the pieces
  are read as the constructors read them (a CH3···O2 geometry with spin 3 is CH3 1 and
  O2 2; with spin 1 it needs `fragments`) (ADR 0001, avcopan/protomol#21,
  avcopan/protomol#28).

### Changed

- One graph-geometry check: `geometry_mismatches(gra, geo, *, margin=0.1,
  reacting_cutoff=2.0)` returns `GeometryMismatches(connectivity, stereo)`, and
  `with_measured_parities` stays the correction. `connectivity_changes`,
  `saddle_point_mismatches` and `SaddlePointMismatches` are gone; the `connectivity`
  part is a `ConnectivityMismatches` (was `ConnectivityChanges`): `missing_bonds`,
  `extra_bonds`, `fragments` and `distant_reacting_bonds` (avcopan/protomol#31).
- Only basic consistency is checked. A bond difference within `margin` of the 1.3
  times radius-sum cutoff agrees (the `borderline_*` fields are gone, and the old
  `geometry_mismatches` reported any difference). On a saddle point, the bonds that
  neither break nor form are compared as on a species, and a breaking or forming bond
  is reported only beyond `reacting_cutoff` times the sum: its length isn't otherwise
  judged (the old `reacting_bonds` lower bound and `saddle_point_mismatches`'
  nearest-atom and stretched rules are gone). The breaking and forming bonds count as
  bonds for `fragments`, so a saddle point is reported split only where another bond is
  severed (avcopan/protomol#31).
- An LS of a kind the coordinate readers don't read (`SquarePlanar`, `Octahedral`)
  raises `NotImplementedError` wherever it would be read: `with_measured_parities` and
  `with_parities` used to skip it silently, as if it agreed with the geometry, while
  `geometry_mismatches` raised (avcopan/protomol#34).
- The graph arguments of public functions are positional-only: `gra` for one graph,
  `gra1, gra2` for `isomorphism`, and `graphs` for `deduplicate`. Passing them by keyword
  (`gra=`, `g=`, `srg=`, `g1=`) no longer works. `reaction_graph` and `ts_graphs` keep
  their keyword-capable `reactant`/`product` arguments (avcopan/protomol#16).
- Functions that return the graph type they're given have one signature with a type
  parameter (`relabel[G: AnyGraph](gra: G, /, ...) -> G`) instead of one overload per
  graph type, so a union argument type-checks too: `relabel`, `reverse`,
  `canonical_form`, `canonical_direction`, `enantiomer`, `canonical_enantiomer`,
  `remove_stereo` and `with_measured_parities`. `with_stereo` gains a first overload
  that returns the stereo type it's given (avcopan/protomol#16).
- No private names in public signatures or fields: an LS is `Stereo`, a site is
  `int | AtomPair`, and each graph field shows its `Annotated` type
  (avcopan/protomol#16).
- A disconnected graph's JSON, canonical JSON included, has `fragments`, so its stored
  identity values change; JSON of a disconnected graph without `fragments` reads only
  where the pieces' spins are fixed, as the constructor reads them. The JSON and the repr leave out a single fragment, so a connected graph's are
  as in 0.0.7, and `from_json` also reads one written out (avcopan/protomol#19).
- The constructors no longer default `spin` to the lowest the electron count allows
  (ADR 0001). Each connected piece without given fragments allows the spins of its
  unused valence u: u, u − 2, … down to 0 or 1 (any spin for a charged piece or one with
  an atom bonded beyond its lowest valence). The fragments and `spin` are filled in when
  exactly one assignment fits the given `spin`, the given fragments and, for a reaction,
  both sides; otherwise the constructor raises. So O–O, CH2 and ethylene need `spin`,
  and a given spin or fragment spin above what the unused valence allows raises (bare
  CH3 with spin 3) (avcopan/protomol#25, avcopan/protomol#28).
- `from_smiles`'s `charge`, `spin` and `fragment_spins` and `from_geometry`'s
  `fragments` are keyword-only: `from_smiles(smiles, *, charge=None, spin=None,
  fragment_spins=None)` and `from_geometry(geo, *, fragments=None)`
  (avcopan/protomol#28).
- pydantic's lower bound is 2.12 (was 2.11.2), for `Field(exclude_if=...)`
  (avcopan/protomol#19).
- `from_smiles` reads each fragment as drawn: its formal charges, and its radical
  electrons as its unused valence u, not its spin (it allows u, u − 2, …). The fragment
  and total spins are filled in when exactly one assignment fits, so `[CH2]`, `[O]` and
  `[CH3].[CH3]` now raise without `spin`. A given spin, total or per fragment, must be
  one the drawing allows, so `O=O` with `spin=2` raises, saying to draw the unpaired
  electrons (write `[O][O]`) (avcopan/protomol#19, avcopan/protomol#28).
- A reaction graph with a disconnected side's JSON, canonical JSON included, has that
  side's fragments, so its stored identity values change; such JSON without them reads
  only where the pieces' spins are fixed (avcopan/protomol#22, avcopan/protomol#28).
- `from_reaction_smiles` fills in the fragment and total spins as `from_smiles` does,
  when exactly one assignment fits both sides; the total was the lower of the two sides'
  radical counts. C=C → •CH2–CH2• is 0; CH3 + HO2 → CH3O + OH and O + H2 → OH + H now
  need `spin` (avcopan/protomol#22, avcopan/protomol#28).
- `ts_graphs` carries the product fragments through its atom map and matches on
  fragment values, so ethane's homolysis and heterolysis are different channels, and
  triplet CH3 + O2 → CH3OO gives its channel again (it gave none since
  avcopan/protomol#19) (avcopan/protomol#22).
- `spin` is documented as 2S, the multiplicity minus one, not the number of unpaired
  electrons (avcopan/protomol#19).
- Lewis structures are solved one fragment at a time, with its own charge and spin, so
  electrons never move between fragments: singlet `[CH2]O.[CH3]` is two radicals in
  `low_t`, `from_geometry`, `embed` and `display`, not `C=[OH+].[CH3-]` with a C=O
  planar bond (ADR 0001, avcopan/protomol#21).
- Public names report `protomol` as their module, so tracebacks and reprs show
  `protomol.GraphError`, not the private module that defines it (avcopan/protomol#28).
- The constructors (`MolGraph`, `StereoMolGraph`, `ReactionGraph`,
  `StereoReactionGraph`, `Fragment`) raise `GraphError` (a `ValueError`), not pydantic's
  `ValidationError`, with only the messages, one per line, and the `ValidationError` as
  its cause; a wrong type or a missing field names its field (`spin: Input should be a
  valid integer`). `combine`, `from_geometry`, `from_json` and `from_smiles` no longer
  embed pydantic's "1 validation error for ..." framing in their `GraphError`. Code that
  catches `ValidationError` from a constructor catches `GraphError` or `ValueError`
  instead (avcopan/protomol#28).
- The LS (`Tetrahedral`, `SquarePlanar`, `TrigonalBipyramidal`, `Octahedral`,
  `PlanarBond`, `AtropBond`), `StereoChange`, `Rotor` and `Umbrella` raise `GraphError`
  from their constructors too, as the graphs do. Assigning to a field of any of these
  frozen models still raises pydantic's `ValidationError` (avcopan/protomol#28).
- `ReactionGraph` and `StereoReactionGraph` add the breaking and forming bonds to
  `bonds`, so they needn't be given twice: `bonds` may list only the bonds that don't
  change. The stored `bonds` is still every bond of the TS, and the JSON is unchanged
  (avcopan/protomol#28).

## [0.0.7] - 2026-12-16

### Added

- Graph-geometry checks for assigned graphs (avcopan/protomol#13), each reporting as data:
  - `with_measured_parities(gra, geo)`: `gra` with each determined parity the geometry
    contradicts flipped, and the sites flipped. No site is added, an undetermined parity
    stays undetermined, and a reaction graph's stereo changes are never touched. A plain
    graph comes back as it is.
  - `connectivity_changes(gra, geo, *, margin=0.1)` for a species graph, giving
    `ConnectivityChanges`: the clearly missing and extra bonds, the borderline missing
    and extra ones (within `margin` of the 1.3 times radius-sum cutoff), and the
    geometry's fragments if it has more than the graph.
  - `saddle_point_mismatches(gra, geo, *, nearest_margin=0.2, reacting_range=(1.05,
    2.0))` for a reaction graph, giving `SaddlePointMismatches`: the forming bonds whose
    atoms aren't each among the other's nearest non-bonded atoms, and the breaking
    bonds that aren't stretched or are severed.

### Changed

- `with_stereo` accepts a union argument (`AnyGraph`) when every item is an LS. Typing
  only.

## [0.0.6] - 2026-12-09

### Changed

- Pins `autogeom[rd]==0.0.9` (was `autogeom==0.0.6`): RDKit is an optional extra of
  autogeom now.
- pydantic's lower bound is 2.11.2 (was 2.10): 2.11.0 and 2.11.1 let `from_json` accept
  a graph with no `type`.

## [0.0.5] - 2026-12-01

### Added

- `with_parities(g, geo)` for `StereoMolGraph` and `StereoReactionGraph`, same type out
  (P96, P97): `g` with each undetermined parity the coordinates decide, atom i on atom
  i. A determined parity is never changed, no site is added or removed, and a parity the
  coordinates don't decide, or a kind no reader covers, stays undetermined
  (`from_geometry`'s readers and thresholds, P102). On a species it is how a scheme's
  added sites get their parities, `with_parities(low_t(g), geo)`. On a reaction graph
  `geo` is the saddle point's: each undetermined unchanged LS and side slot is read at
  the TS with that side's neighbours, and each `ts` slot follows from the sides by the
  TS-slot rules (a rotation's twist is read). A channel with no bond change keeps its
  side slots open, a 3-centre swap's slot is never read (P101), and a core lone-pair
  centre keeps the TS's parity (P100). A saddle point's identity is
  `canonical_direction(transition_state(with_parities(low_t(rxn), ts_geo)))` (P99),
  shown in `user_guide/02-identity.qmd`. It replaces the private
  `_with_parities_from_geometry`.

### Changed

- On a reaction graph, `low_t` judges a site trivial on the reaction graph, not on each
  side's species (P94): a parity it fixed because the site is trivial on a species is
  opened again unless the site is also trivial on the reaction graph, for every
  configuration of the other undetermined sites, repeating until nothing more opens. A
  CH2 one of whose H moves, or an exchanging CH3, is undetermined; a spectator CH3 stays
  fixed. A parity the input gave is kept, and species graphs are unchanged.
  `stereoisomers` of such a reaction graph may give more channels.
- A bond end that swaps a substituent with retention gets a `PlanarBond` `ts` slot with
  `None` at the swapped place, the same from either direction (P95). A change no rule
  covers still warns and stays undetermined, but its fallback slot is built on atoms
  both sides share, so a TS and its reverse get one value; such slots, like an in-plane
  inversion or a one-side swap, are open by rule.
- `low_t` on a reaction graph is faster: the Lewis structure behind the TS-slot rules
  is solved once per side, and P94's tests reuse the maps that showed a site trivial
  (the 19 slowest of 5,000 RGD1 TSs, 12–28 atoms: 40–210 s to 3–10 s; no result
  changed).

## [0.0.4] - 2026-11-28

### Added

- `enantiomer(g)`, `is_chiral(g)` and `canonical_enantiomer(g)` for the four graph
  types (P50, P60). `enantiomer` inverts every chiral LS (`Tetrahedral`, `AtropBond`,
  `TrigonalBipyramidal`, `Octahedral`, and a reaction graph's change slots), keeping
  planar bonds, undetermined LS and atom indices. `is_chiral` compares the canonical
  JSON of the two, a reaction graph's in its canonical direction (P75: N inversion,
  whose mirror image is its own reverse, is achiral). `canonical_enantiomer` returns whichever has the smaller canonical
  JSON (a tie keeps `g`); on a reaction graph each is compared in its canonical
  direction, so the choice doesn't depend on the direction.
- The canonical TS, documented in `user_guide/02-identity.qmd` and tested:
  `canonical_direction(canonical_enantiomer(ts))` is the same for a TS, its reverse,
  its mirror image and the mirror image reversed (P60). No new function.
- `from_reaction_smiles(smiles, *, charge=None, spin=None)` reads an atom-mapped
  reaction SMILES into a `StereoReactionGraph` (P62): atom k is the atom with the k-th
  smallest map number, each side is perceived as `from_smiles` does, and the `ts`
  slots are set by the TS-slot rules, as `low_t` sets them (it is a reader, P84).
  Every atom, H included, must be mapped, and both sides must have the same map
  numbers; the default spin is the lower of the two
  sides' radical counts.
- `stereoisomers(g)` for `StereoMolGraph` (P65): the distinct
  determined stereoisomers, both mirror images kept, with `g`'s atom indices. Every
  undetermined LS takes each configuration, determined ones are kept, and the results
  are deduplicated up to atom numbering. It takes stereo graphs only (P83): a
  `MolGraph` or `ReactionGraph` raises `TypeError`, and gets its sites first with
  `stereoisomers(low_t(g))`. Gives StereoMolGraph SI-001's 10 stereoisomers. An
  allene's two collapse to one, as the back-end drops chain LS (P45). On a
  `StereoReactionGraph` (P74), each change's side slots are expanded and its `ts` slot
  follows by the TS-slot rules, so the results are the channels: a rotation's two
  twisted TSs, an open SN2 centre's backside and frontside TSs and their mirror
  images. A bifurcation's `ts` slot stays undetermined (one channel per product).
- `transition_state(srg)` (P74, P5): where the TS-slot rules leave a change's `ts`
  slot undetermined with its sides determined (a bifurcation), the side slots become
  undetermined too, so a bifurcation's channels give one TS graph; any other graph is
  returned as it is.

- `rings(g)` and `reacting_core(g)` (P85, P67), for any graph: `rings` is a minimum
  cycle basis (SSSR) of the condensed graph, each ring in cycle order from its lowest
  atom toward the lower of its ring neighbours, the list sorted (rings are fluxional
  in v1, P88); `reacting_core` is the atoms CREST holds at a TS, those of the
  breaking and forming bonds, or of the changing sites when no bond changes.

- `rotors(g) -> list[Rotor]` and `Rotor(axis, top)`, a frozen model (P63, P85, P86),
  for stereo graphs only (P83): a bond with no bond LS, in no ring, with a neighbour
  beyond each end and no linear (sp) end is a rotor axis; a linear chain gives one
  axis between its outer ends (2-butyne). `top` is the smaller side, with no axis
  atom (MESS's `Group`). At a TS the condensed graph is read, its rings are rigid, a
  transferred atom counts as linear, and a bond LS in any slot of a change holds its
  bond.

- `umbrellas(g) -> list[Umbrella]` and `Umbrella(center, neighbors)`, a frozen model
  (P63, P87), for stereo graphs only: an atom with three neighbours, at no atom LS's
  centre or bond LS's end, that is an N, P or As with a lone pair or a radical C
  (`[CH3]`; a high-T NH3). At a TS the condensed graph's neighbours and every change
  slot count.

- `symmetry_number(g)` (P64, P89, P90), for stereo graphs only: the number of
  stereo-preserving automorphisms, the total σ for MESS's `SymmetryFactor` (every
  rotor at `Symmetry 1`); a TS's on its condensed graph, its change slots included.
  Chain LS count (allene 4), filtered on the back-end's automorphisms. It raises
  `GraphError` for an undetermined LS (an undetermined `ts` slot is allowed) and for a
  flexible ring of 4 or more atoms (a bond no bond LS holds), until a ring model
  exists. Tested on the Experiments-SymmetryNumbers `sigma.csv` and `kinbot.csv`
  sets (`tests/data/symmetry_numbers/`, a `slow` marker), with the species where
  |Aut| differs from the expected value listed with the reason.

### Changed

- TS sites (P67-P74, P80, P81): the `ts` slot of each change at a TS site (an LS with
  an atom in the reacting core: the atoms of the breaking and forming bonds, or of the
  changing site when no bond changes) is now set by rule, where it was always `None`.
  One side only: that side's LS, or undetermined when the other side has a triple
  bond there (a bifurcation); a centre that swaps a neighbour: the backside
  `TrigonalBipyramidal` (inversion) or a `Tetrahedral` with `None` where the leaving
  and attacking atoms meet (retention); a rotation: an `AtropBond`, undetermined,
  whose two parities `stereoisomers` gives; a lone-pair inversion: `None`. The rules
  are the low-T scheme's (P84): `low_t` and the reader `from_reaction_smiles` set the
  slots, while `ts_graphs` and `reaction_graph` (which build a reaction graph from its
  sides) and the constructors leave them empty. The pipeline for a TS is
  `ts_graphs` → `low_t` → `stereoisomers`, so `ts_graphs` gives one channel per
  topology and side stereo, and a rotation's two twisted TSs are
  `stereoisomers(low_t(ch))`. A TS's graph from `low_t`, and so its canonical JSON,
  changes (`examples.abstraction_ts()`, which is `low_t` of its channel, among them);
  species graphs don't.
- `geometry_mismatches` takes a reaction graph's geometry to be its TS's (P69, P82):
  it reads the determined `ts` slots too (a `TrigonalBipyramidal` as stereomolgraph
  reads one: the widest angle is axial), and its new `reacting_bonds` field lists the
  breaking and forming bonds that aren't partial (a full bond, up to 1.05 times the
  covalent-radius sum, or longer than twice it). An end point is checked on its side,
  `geometry_mismatches(products(ts), geo)`.
- `canonical_form`, `canonical_json`, `relabel` and `canonical_direction` accept a
  union argument (`AnyGraph`, or `ReactionGraph | StereoReactionGraph` for
  `canonical_direction`), which ty rejected before; a precise argument still gives the
  precise type back (P59). So do `reverse` and `remove_stereo` (P76). Typing only.

## [0.0.3] - 2026-11-25

### Added

- `low_t(g)` for `MolGraph | StereoMolGraph` (giving a `StereoMolGraph`) and
  `ReactionGraph | StereoReactionGraph` (giving a `StereoReactionGraph`): the low-T
  scheme's sites, perceived on a Lewis structure of the graph. A site the graph has
  keeps its LS and parity, a site the scheme drops loses its LS, and an added site is
  undetermined, or fixed if trivial. A reaction graph's sides are reassigned
  separately; each `StereoChange` slot follows its side's site, and the TS slots are
  kept. It is idempotent and a no-op on `from_smiles` and `from_geometry` output, but
  for a carbonyl-oxide radical whose perceived Lewis structure is a peroxy radical
  (open question 11).
- `canonical_direction(gra) -> (graph, reversed)` for a `ReactionGraph` or
  `StereoReactionGraph`: `gra` or `reverse(gra)`, whichever has the smaller
  `canonical_json`, and whether it was reversed (a tie keeps `gra`). Atom indices are
  kept, so an atom map from `canonical_form` of the result applies to the input's atoms.
  A reaction graph and its reverse give the same result, so one TS imported in either
  direction gets one identity.

### Changed

- `from_smiles` and `from_geometry` put a lone-pair `Tetrahedral` on exactly the
  pyramidal atoms of the low-T scheme: N, P or S with three neighbours and one lone pair
  (amines, phosphines, sulfoxides, sulfonium ions), but not an N next to a π system or
  a radical centre (amides, anilines, enamines, nitroxides, α-amino radicals). Phosphines
  and sulfoxides used to get one only from a chiral tag.
- Radicals with formal charges, and vinoxy radicals from their carbonyl form, get an LS
  on each resonating double bond (stereomolgraph's radical resonance, fixed on the fork's
  `protomol` branch).
- `from_smiles` keeps a chiral tag on a pyramidal N (`C[N@](F)Cl`), which RDKit drops.
- A chiral centre with a lone pair that starts its SMILES fragment reads the lone pair
  where an implicit H would go (Open Babel, CDK), not last (RDKit): `[N@](C)(F)Cl` is
  `C[N@@](F)Cl`. This flips atom-first N, P and S centres.
- An acyclic double bond or cumulated chain with a radical end (an alkenyl or allenyl
  radical) gets no LS: the low-T scheme lumps its cis and trans forms.
- A site is filled as trivial only if it is trivial for every configuration of the other
  undetermined sites: the centres of 1,4-dimethylcyclohexane (cis/trans) and the
  pseudoasymmetric C of 2,3,4-trihydroxyglutaric acid stay undetermined.
- Every site InChI keeps is a low-T site: arsines, selenoxides and selenonium ions get a
  lone-pair `Tetrahedral`, and so does an N in a three-membered ring even when it is
  conjugated (N-acyl, N-aryl aziridines). `embed` makes such a centre pyramidal when
  ETKDG leaves it flat.
- A σ-radical C in a three-membered ring gets a `Tetrahedral` with its unpaired
  electron in the `None` slot if the ring has a heteroatom (oxiranyl, aziridinyl) or the
  C bears an N, O, F or Cl (α-fluoro cyclopropyl); a plain cyclopropyl radical does not.
  `from_smiles` keeps a chiral tag on such a centre (`C[C@H]1O[C@]1C`).
- An alkenyl or allenyl radical whose radical C bears an N, O, F or Cl keeps its bond or
  chain LS (`F[C]=CC`), with the unpaired electron in a `None` slot.
- A single bond with a closed-shell partial double bond gets a `PlanarBond`: an N with
  three neighbours (not in a three-membered ring) on a C=O, C=S or N=O (amides,
  thioamides, carbamates, ureas, imides, hydroxamic acids, nitrosamines), and the C-C of
  a vinyl carbonyl oxide (acrolein oxide's s-cis/s-trans). A ring of seven or fewer
  atoms holds it cis (lactams, caprolactam included). Esters, amidines, enamines and
  enones get none.
- A ring of seven atoms holds a double bond cis, as InChI does: a cycloheptene C=C is
  trivial, not undetermined (stereomolgraph's ring cutoff, fixed on the fork's
  `protomol` branch).

## [0.0.2] - 2026-11-24

### Added

- `canonical_form(gra) -> (canonical, atom_map)` for the four graph types, with
  `atom_map[k]` the input index of canonical atom k (a tuple), and `canonical_json(gra)`,
  the JSON of the canonical graph. The numbering is stereomolgraph's `canon_atom_num`;
  it doesn't see chain LS yet.
- `isomorphism(g1, g2)`: an atom map `m` with `relabel(g1, m) == g2`, or `None`
  (stereomolgraph's VF2++, comparing stereo, breaking and forming bonds, stereo changes,
  charge and spin), and `deduplicate(graphs)`: the first graph of each isomorphism class,
  in input order.
- `from_geometry(geo)`: the `StereoMolGraph` of an `autogeom.Geometry`, keeping its atom
  order, charge and spin. Bonds come from covalent radii and a Lewis structure from
  autogeom's solver. The LS sites are the low-T ones `from_smiles` gives, and every
  parity is read from the coordinates (undetermined only for a flat centre or a double
  bond twisted by about 90°).
- `embed(gra)`: an `autogeom.Geometry` of a `MolGraph` or `StereoMolGraph`, in its atom
  order, from RDKit's ETKDG on a perceived Lewis structure (autogeom's solver, so
  radicals work), with the determined LS as constraints. Every determined LS is checked
  on the result, so `from_geometry(embed(gra)) == gra` for a determined graph. Fixed
  seeds make it reproducible; fragments are set 3 Å apart.

### Changed

- protomol depends on autogeom 0.0.5 or later (from the `avcopan/automech` channel on
  prefix.dev), whose Lewis solver keeps onium octets, so `from_geometry` keeps the C=O⁺ and
  C=N⁺ `PlanarBond` of Criegee intermediates and nitrones.

- `ts_graphs` compares and deduplicates its channels with `isomorphism` and
  `deduplicate`.

### Fixed

- `AtropBond`'s permutation group: an end swap now keeps the helicity (the axis's C2),
  so a 1,3-disubstituted allene or a symmetric twisted TS no longer equals its mirror
  image. The normal form, and so the JSON, of an `AtropBond` may change. The vendored
  stereomolgraph now tracks the fork's `protomol` branch, which has the same fix.

## [0.0.1] - 2026-11-23

### Added

- The four graph types, `MolGraph`, `StereoMolGraph`, `ReactionGraph` and
  `StereoReactionGraph`: frozen pydantic models with keyword-only constructors that
  normalize and validate, and `AnyGraph`, their union discriminated by `type`.
- Local stereodescriptors: `Tetrahedral`, `SquarePlanar`, `TrigonalBipyramidal`,
  `Octahedral`, `PlanarBond` and `AtropBond` (with a `chain` for cumulated chains), and
  `StereoChange` for a reaction graph's changing sites; `invert`, `isomers` and `site`.
- `with_stereo`, `remove_stereo`, `stereo_at`, `neighbors` and `is_determined`.
- `to_json` and `from_json`: one compact, deterministic JSON string per graph.
- `from_smiles`, with every atom explicit in SMILES order, the low-T stereo scheme
  (trivial sites filled, unspecified ones left undetermined), and one LS per cumulated
  chain.
- `reaction_graph`, `reactants`, `products`, `reverse`, `relabel` and `without_stereo`.
- `ts_graphs`: the transition-state graphs of a reaction, fewest bonds first (ported from
  autoccv), each one elementary step that changes something: a degenerate reaction gives
  its bond-changing channels, and a stereoisomerization its one rotation or lone-pair
  inversion.
- `display` and Jupyter drawings of the four types.
- `protomol.examples`: `species`, `abstraction_ts` and `stereoisomerization_ts`.
