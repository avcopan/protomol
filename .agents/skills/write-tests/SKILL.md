---
name: write-tests
description: Plans and writes pytest tests for this package, keeping the suite small and high-signal (a test plan the user approves first, invariants and independent values over recomputed ones). Use whenever writing, adding, or reviewing tests, including the test for a bug fix.
---

# Writing tests

The goal is a suite that a person can read in one sitting, in which every test catches a real
failure. A few strong tests beat many weak ones: a suite too big to read is too big to maintain.

## 1. Propose a test plan, then write it

Before writing any test, list the tests you propose and wait for the user's approval. Ask
even when the user has asked you to write the tests, or a guide or plan already lists them:
the approval is of the specific tests. Give a numbered list, ordered by module and feature,
with each test's node ID on one line and, on the next, the bug it catches (and what it leaves
untested, if that isn't obvious):

```
1. test_types.py::test_shape_match_gives_named_dim_sizes
   A named dim not recorded, or `...` splitting the shape wrong.
2. test_types.py::test_shaped_rejects_a_named_dim_that_differs_between_fields
   Named dims not compared across fields.
```

Ask in plain text, not with a multiple-choice tool, so the user can answer about the whole
plan ("drop 2", "merge 3 and 5 into one simpler test"). Write only the approved tests. If you
find another test worth having while you work, propose it; never add it silently.

For a bug fix, the plan is the one test (two at most) that fails without the fix: name it in
one line and go ahead.

Before you finish, check that each test can fail: break the behavior it claims to catch (delete
a check, return early, skip a conversion), run the suite, and put the code back. A test that
still passes catches nothing: fix it or drop it. Code that no test notices is either untested
behavior (propose a test) or dead code (propose removing it).

When you finish, list the tests you wrote in the same numbered format.

## 2. Keep to a small budget

- Each test must catch a plausible bug that no other test catches, doctests included. If you
  can't name the bug, don't write the test.
- By default, write 1 to 3 tests per public function or feature. Write more only when the user
  asks or approves.
- Test each piece of logic once, at the layer that owns it, and parametrize it there. A layer
  built on it gets one case showing that it uses it, not the lower layer's cases again.
- Test only the behaviors the feature is for. An edge case of the design (a corner the code
  happens to handle) goes in the plan as a separate, optional line.
- Delete scaffolding tests (ones that drove development) once they no longer protect lasting
  behavior.

## 3. Choose what to assert

In order of preference:

1. **An invariant or relation** that must hold: a result unchanged when atoms are renumbered,
   a symmetry, a conservation law, idempotence (`canonical(canonical(x)) == canonical(x)`),
   agreement with a limiting case or with a second route to the same quantity.
   When the output is indexed by the input (one row per input temperature, atom or species),
   assert that the output's index matches the input's, and name the test for it
   (`test_decode_temperatures_match_the_input_temperatures`).
2. **A known value from an independent source**: a worked example, the literature, another
   program's output, a hand calculation. Say where it comes from in the docstring.

Never write a tautological test, whose expected value is computed the same way the code
computes it. It passes by construction and can never disagree with the code:

```python
# Bad: recomputes the answer the way the code does
assert total_mass(WATER) == sum(atom.mass for atom in WATER.atoms)

# Good: an independent value (H2O, standard atomic weights)
assert total_mass(WATER) == pytest.approx(18.015, abs=0.001)
```

## 4. Choose the inputs

- **Generic code gets generic inputs.** For a utility that isn't about the domain (a type,
  a validator, a container), use plain names and the smallest values that show the behavior
  (fields `a`, `b`, `c`; `np.zeros((2, 3))`), not invented domain objects. A made-up domain
  model invites domain mistakes (a `bond` field that holds one bond) and hides what is
  tested. Use realistic data only to test domain code, and then get it right.
- **As few test classes and constants as the tests need:** one, and another only when a test
  needs a different setup. To test a feature that adds to a base (a mixin, a subclass, a
  decorator), derive the second from the first, so the two differ by the feature alone.
- **Isolate what each test checks.** Run it where nothing else would catch the same bug: a
  check of one layer goes through an object without the layer above it, which would mask a
  failure (the break-it check above finds this).
- **Show a feature by contrast** where you can: the same input passes without the feature and
  fails with it, in one test.

## 5. Test through the public interface

- Call what a user of the package calls. Don't test private (`_name`) functions: a test should
  break only when behavior changes, not when the code is refactored.
- Mock only system boundaries: external programs (quantum-chemistry codes, job schedulers), the
  network, the clock. Seed randomness instead of mocking it. Never mock this package's own
  modules.
- Check a result through the package's own interface, not a side channel. To check what a
  writer wrote, read it back with the package's reader, not by parsing the file
  in the test.

## 6. What not to test

The commit hooks already run ty (types), ruff (lint and format), and import-linter (import
rules). Tests don't repeat them, so don't test:

- types, signatures, or `isinstance` (unless the type is the behavior), or that a function
  returns something
- an object built and its attributes read back
- an error message (its wording is not behavior)
- the behavior of Python, numpy, pydantic, pytest, or another library (test your own
  validator, not that pydantic rejects a wrong type)
- private helpers and other implementation details

## 7. Use doctests for usage

pytest runs with `--doctest-modules`, so every `Examples` block in a docstring runs as a test.
Use one to show how a function is called; use a pytest test for what the function must get
right. Don't repeat a docstring example as a test. An example shows the exact `repr` Python
prints, needs no network and no file outside the repository, and never uses
`# doctest: +SKIP`. Leave the example out when no small, self-contained call exists.

## 8. Style

- Tests go in `tests/test_<module>.py`, named for the module under test (`test_species.py`
  for `species.py`), never for the package as a whole (`test_mypkg.py`). They are plain
  functions, never classes.
- A test's docstring summary states the behavior checked.
- Name a test for the behavior it checks, as a phrase starting with the thing tested:
  `test_smiles_parser_keeps_stereo`, not `test_parse`, `test__parse` or
  `test_parse_works`.
- Name what is checked, not a vague noun: `test_decode_matches_mess_output`, not
  `test_decode_returns_the_table`.
- Collapse tests that differ only in inputs and expected outputs with
  `@pytest.mark.parametrize`.
- Shared inputs are module-level constants, built once and never mutated. Use a fixture only
  for expensive setup (`scope="module"`), teardown, `tmp_path`, or `monkeypatch`. Keep a
  fixture in the file that uses it; `conftest.py` is for one shared across files.
- Compare floats with `pytest.approx` at its default tolerance. A looser one is a named
  constant with its unit and a comment saying why.
- Use `pytest.raises` with the most specific exception class, without `match=`: matching the
  message tests its wording. ruff's `PT011` rejects a bare broad class such as `ValueError`;
  propose an exception subclass for the package (`ShapeError(ValueError)`) rather than
  matching the message.
- Skip visibly, never with an early `return` (pytest counts it as a pass):
  `@pytest.mark.skipif(..., reason="...")` or `pytest.importorskip("package")`.
- Mark a test that takes more than a few seconds `@pytest.mark.slow`. The pre-commit hook
  skips slow tests, and CI runs them.

## 9. Run

- `pixi run test` runs the suite, doctests included.
- `pixi run test-one test_<module>.py::test_<name>` runs one test and shows what it prints.
