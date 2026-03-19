#!/usr/bin/env bash

resolve_python_bin() {
  local repo_root="${1:-$(pwd)}"

  if [[ -x "$repo_root/.venv/bin/python" ]]; then
    printf '%s\n' "$repo_root/.venv/bin/python"
    return 0
  fi

  if command -v python >/dev/null 2>&1; then
    command -v python
    return 0
  fi

  if command -v python3 >/dev/null 2>&1; then
    command -v python3
    return 0
  fi

  echo "No Python interpreter found. Install python3 or run scripts/dgx_setup_env.sh first." >&2
  return 1
}
