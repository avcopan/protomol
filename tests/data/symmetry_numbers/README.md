# Symmetry-number benchmark sets

`sigma.csv` and `kinbot.csv` are copied unchanged from Experiments-SymmetryNumbers
(`data/`, MIT License, Copyright (c) 2026 Maxim Papusha and Andreas V. Copan): InChIs
with an expected symmetry number (`sigma_expected`, `expected_value`). `kinbot.csv`
escapes the commas inside an InChI with `\`.

`known_differences.csv` lists the species where protomol's |Aut| differs from the
expected value, with the reason; `tests/test_symmetry_benchmark.py` marks them as strict
xfails. Species with a flexible ring of 4 or more atoms are refused (P90) and are not
listed.
