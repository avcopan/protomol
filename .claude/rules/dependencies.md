# Dependency version bounds

This file comes from the copier template and is updated by `pixi run copier-update`.

## In-house packages: exact pins

A dependency on one of your own packages (an in-house package, developed alongside this one) is pinned to its release with `==`, in `pyproject.toml` and in any version spec in `pixi.toml` (such as a `# local:false` line in `[pypi-dependencies]`) alike.
In-house packages change together, so each release should run against the versions it was tested with.
- `pixi run add <package>==<version>` writes the pin directly.
- Raise the pin when this package switches to a new release of the dependency, and keep it in sync between `pyproject.toml` and `pixi.toml`.
- With a `# local:true` path dependency, the local checkout's version must equal the pin, so bump the version in the dependency's repo before raising the pin.
- `test-lowest` keeps these pins as they are: an `==` pin allows only one version, so the lowest solve uses that release.
  Never lower or loosen a pin to make `test-lowest` pass.

The sections below are for external packages.

## Run dependencies (`pyproject.toml`)

Lower bounds follow [SPEC 0](https://scientific-python.org/specs/spec-0000/).
- `requires-python`: at least the oldest Python minor version released in the last 3 years.
- Core scientific packages (numpy, scipy, matplotlib, pandas, scikit-image, networkx, scikit-learn, xarray, ipython, zarr): `>=` the oldest feature release (X.Y.0) from the last 2 years.
  The SPEC page has the current drop schedule.
- Other packages: the lowest version the code works with.
- Raise a bound above these minimums only when the code needs a newer feature, and say why in a comment.
- `pixi run add` (`uv add`) writes `>=<latest>`.
  Lower that bound afterwards.
- `pixi run test-lowest` tests against the lower bounds, so run it after changing them.
  Revisit the bounds at each release, or when `test-lowest` fails.

## No upper bounds

Don't add upper bounds (`<X`, `==`, `~=`) to external packages unless there is a specific reason, such as a known breaking release.
Put the reason in a comment next to the bound.

## Dev and test tools (`pixi.toml` features)

Tools that aren't run dependencies (ruff, ty, pytest, …) should be the newest versions: `"*"`, or the `>=<latest>` floor that `pixi add` writes.
Don't lower their bounds to SPEC 0; the floors also keep `test-lowest` from picking old tool versions.
Refresh them with `pixi update`.
