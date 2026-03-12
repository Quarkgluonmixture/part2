#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

# 1) setup env
./scripts/dgx_setup_env.sh

# 2) run main experiment
./scripts/dgx_run_main.sh

# 3) optional full suite
# ./scripts/dgx_run_all_experiments.sh

echo "Quickstart finished."
