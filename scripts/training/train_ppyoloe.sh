#!/usr/bin/env bash
set -euo pipefail

# Resolve the repository so this wrapper works from any current directory.
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

exec python reproduce.py train --model ppyoloe --device gpu "$@"
