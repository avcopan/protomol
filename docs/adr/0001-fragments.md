# Fragments: explicit records on the flat graph; charge defaults to 0, spin never

A disconnected graph (a bimolecular side, a van der Waals complex) loses information if it
keeps only a total charge and spin: CH3• + CH3• (singlet) and CH3⁺ + CH3⁻ have the same
totals, and the total spin (2S) isn't fixed by the fragment spins (two doublets couple to 0
or 2). So every graph stores `fragments: tuple[Fragment, ...]`, with
`Fragment(atoms, charge, spin)`, beside its totals `charge` and `spin`; a reaction graph
stores `reactant_fragments` and `product_fragments` and one `spin` (both sides' and the
TS's). The validator holds each fragment's `atoms` to exactly one connected component (of
its side), sorted, the fragments ordered by lowest atom; the total charge to their sum; and
the total spin to a value their spins can couple to. The fields are always present (a
connected graph has one fragment) and count in `==`, `isomorphism`, the canonical form and
the JSON. The fragments fields come last in every graph type. Decided by the maintainer on
2026-12-17 (protomol#11); field order on 2026-12-18.

**A single fragment is left out of the JSON and the repr.** Any fragments field that holds
one Fragment (`fragments`, and `reactant_fragments` or `product_fragments` alike) is
omitted: the totals say all it does, so a connected graph's JSON and repr stay as they were
before fragments. In memory the field stays uniform (always present). `from_json` reads a
single fragment written out too, and writes it back without. Decided by the maintainer on
2026-12-17 (PR protomol#26); this needs pydantic 2.12 (`Field(exclude_if=...)`).

The atom lists are redundant with the bonds, like the total charge with the fragment
charges. They are stored on purpose: a reader sees which atoms carry which charge and spin
without solving for connected components, and since the graphs are frozen and validated
(and stereomol's Rust types keep their fields private), a stored list can never disagree with
the bonds.

**A piece is read as a connected graph would be.** What is assumed of a connected graph
is assumed of each piece of a disconnected one, no more and no less: the charge defaults to
0, and the spin is never defaulted. When `fragments` is left out (the constructors, a
reaction side, `from_geometry`), each connected piece gets charge 0; a nonzero total charge
then raises, since which piece carries it isn't fixed. An ion pair (CH3⁺ + CH3⁻) is stated
by giving `fragments`, as an ion is by giving `charge`.

**Spin is never defaulted.** Each piece allows the spins of its *unused valence* u, the
valence its atoms have left after the bonds, summed: u, u − 2, … down to 0 or 1, since two
of the electrons can always pair (a π bond, a lone pair or an open-shell singlet). A bare
graph's bonds have no orders. A SMILES adds bond orders and formal charges, and its drawn
radicals are its u, not its spin: `[CH3]` allows 1, `[CH2]` and `[CH2][CH2]` allow 0 or 2,
and `O=O`, drawn closed-shell, allows 0. A bare piece whose u depends on which atom carries
a charge (a charged piece, an atom bonded beyond its lowest standard valence) allows any
spin. A SMILES's spin, given or inferred, total or per fragment, must be one its drawing
allows, with no fallback to the connectivity: `O=O` allows only 0, so triplet O2 is drawn
`[O][O]`. The constructors, `from_geometry` and the JSON have no bond orders, so they check
against the connectivity. The fragment spins and the total spin are filled in when exactly
one assignment fits everything given (the total `spin`, any given fragment spins, and for a
reaction the other side, since a reaction graph has one spin), and otherwise construction
raises. A side whose pieces allow any spin adds no constraint; if nothing fixes the spin, it
raises.

| input | result |
|---|---|
| ethane; CH3 | 0; 1 |
| `O=O`; `O=O` with `spin=2`; `[O][O]` with `spin=2` | 0; raises; 2 |
| O–O, CH2, `[CH2]`, without `spin` | raises |
| bare O + H2, `spin=2` | O 2, H2 0 |
| bare CH3 + O2, `spin=3` | CH3 1, O2 2 (without `spin`: 1 or 3, raises) |
| bare CH3 + CH3 → C2H6 | fragments (0, 1) and (0, 1); spin 0 |
| `C=C>>[CH2][CH2]` | {0} ∩ {0, 2}: 0 |
| CH3 + HO2 → CH3O + OH, without `spin` | {0, 2} on both sides: raises |
| NH3 + H⁺ → NH4⁺, reactant fragments given | 0 (the bare charged side adds no constraint) |

Where the total doesn't settle each piece (`[CH2].[CH2]` with spin 2), the caller gives
the fragment spins: `from_smiles(fragment_spins=...)` and
`from_reaction_smiles(reactant_fragment_spins=..., product_fragment_spins=...)`, one value
per fragment in SMILES order, each one its fragment allows. These are input arguments;
what is stored is still the `Fragment` records. There is no `fragment_charges`: formal
charges already draw every charge. Fragment values otherwise come from the caller
(`fragments`) or the graphs given to `combine`. Decided by the maintainer on 2026-12-17
(protomol#25, #27) and revised on 2026-12-18 in the review of PR protomol#28.

## Considered options

- **A separate complex type** holding connected graphs: a geometry's atoms can come in any
  order and a bimolecular TS is connected while its sides aren't, so every call would convert
  back and forth through an atom map.
- **Per-atom charges and radical sites**: that is a Lewis structure, which says more than
  the electronic structure supports.
- **Parallel `fragment_charges` and `fragment_spins` tuples** with the atoms derived (the
  first draft, archived pm P120): the partition was invisible in the data.
- **Lowest-spin defaults for each fragment** (neutral pieces are kept: a connected graph's
  charge defaults to 0 too): a CH3···O2 complex would silently get singlet O2, with a total
  spin that looks unambiguous. Likewise the lowest total spin as a
  tiebreak (pm P119): CH3 + HO2 → CH3O + OH would silently be a singlet reaction.
- **The lowest spin as the default for a bare graph** (kept until protomol#25): right for
  ordinary closed-shell molecules and silently wrong exactly where spin matters (singlet
  O–O and CH2), and spin is part of the stored identity. A Lewis solver inside the
  constructor wouldn't help: choosing between O=O and •O–O• is the same guess.
- **A disconnected graph without `fragments` always raises** (until the review of PR #28):
  it assumed less of a piece than of a connected graph, and made every bare bimolecular
  input spell out its fragments.
- **A SMILES's radicals as its spin** (Hund's rule; until the review of PR #28): `[CH2]`
  was read as a triplet, which the drawing doesn't say, and C=C → `[CH2][CH2]` found no
  common spin.
- **A spin per side on reaction graphs**, for intersystem crossing now: a second number on
  every reaction graph for a rare case. When it is needed, an optional product-side spin
  can be added with an explicit opt-in; the crossing point then has no single spin.

## Consequences

- Lewis structures are solved one fragment at a time, with that fragment's charge and spin,
  so electrons never move between fragments (singlet `[CH2]O.[CH3]` solved as a whole reads
  as `C=[OH+].[CH3-]`). Any replacement of the Lewis solver keeps this.
- `ts_graphs` carries the product fragments through its atom map, and matching respects
  fragment values, so A⁺ + B⁻ and A⁻ + B⁺ are different channels.
- Only a disconnected graph's canonical JSON changes, so only its stored identity values
  change with the release; JSON of a disconnected graph from before fragments no longer
  reads.
