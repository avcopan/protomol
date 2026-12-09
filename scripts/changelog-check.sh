#!/usr/bin/env bash
set -euo pipefail

# Stop a release whose CHANGELOG.md has no entries under [Unreleased]: the release would
# turn the empty section into an empty version entry and empty GitHub release notes.
changelog="${1:-CHANGELOG.md}"

if ! awk '/^## \[Unreleased\]/ { s = 1; next } /^## \[/ { s = 0 } s && NF { found = 1 } END { exit !found }' "$changelog"; then
  echo "Error: $changelog has no entries under [Unreleased]. Describe the changes there before releasing." >&2
  exit 1
fi
