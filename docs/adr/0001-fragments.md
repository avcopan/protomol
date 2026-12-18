# Fragments: explicit records on the flat graph, never guessed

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
the JSON. Decided by the maintainer on 2026-12-17 (protomol#11).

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

**Nothing is guessed.** A disconnected graph built without `fragments` raises, in the
constructors and `from_geometry` (which takes `fragments=`, full records checked against the
perceived components). Fragment values come only from a source that has them: the caller,
a SMILES as drawn (formal charges, and each fragment's radicals as its spin), or the graphs
given to `combine`. The total spin is inferred only when exactly one value is reachable (for
a reaction, reachable from both sides), and otherwise raises.

## Considered options

- **A separate complex type** holding connected graphs: a geometry's atoms can come in any
  order and a bimolecular TS is connected while its sides aren't, so every call would convert
  back and forth through an atom map.
- **Per-atom charges and radical sites**: that is a Lewis structure, which says more than
  the electronic structure supports.
- **Parallel `fragment_charges` and `fragment_spins` tuples** with the atoms derived (the
  first draft, archived pm P120): the partition was invisible in the data.
- **Neutral, lowest-spin defaults for each fragment**: a CH3···O2 complex would silently get
  singlet O2, with a total spin that looks unambiguous. Likewise the lowest total spin as a
  tiebreak (pm P119): CH3 + HO2 → CH3O + OH would silently be a singlet reaction.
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
