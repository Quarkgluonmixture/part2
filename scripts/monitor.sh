#!/usr/bin/env bash
set -euo pipefail

# One-command tmux dashboard:
# - Left top: htop (CPU/memory block usage)
# - Left bottom: GPU bars/processes
# - Right: training log tail
#
# Usage:
#   ./scripts/monitor.sh [log_file]
#
# Exit:
#   Ctrl+b then d (detach), or close panes.

LOG="${1:-/home/jiaming/workspace/part2/run_main.log}"
SESSION="mon"
REPO="/home/jiaming/workspace/part2"

if ! command -v tmux >/dev/null 2>&1; then
  echo "tmux is required. Please install tmux first."
  exit 1
fi

# Some IDE terminals export TERM=dumb, which can break tmux startup.
if [[ -z "${TERM:-}" || "${TERM}" == "dumb" ]]; then
  export TERM="xterm-256color"
fi

tmux kill-session -t "$SESSION" 2>/dev/null || true
TERM_W="${COLUMNS:-240}"
TERM_H="${LINES:-60}"
if [[ "${TERM_W}" -lt 120 ]]; then TERM_W=120; fi
if [[ "${TERM_H}" -lt 30 ]]; then TERM_H=30; fi
tmux new-session -d -s "$SESSION" -x "${TERM_W}" -y "${TERM_H}"

# Split into left/right. Keep right wider for logs.
tmux split-window -h -t "$SESSION:0.0" -l 58%

# Split left pane into top/bottom.
tmux split-window -v -t "$SESSION:0.0" -l 45%

# Pane 0 (left-top): htop gives the block-style CPU view.
tmux send-keys -t "$SESSION:0.0" "htop" Enter

# Pane 2 (left-bottom): custom GPU dashboard.
tmux send-keys -t "$SESSION:0.2" "bash ${REPO}/scripts/_mon_gpu.sh" Enter

# Pane 1 (right): training logs.
tmux send-keys -t "$SESSION:0.1" "tail -n 80 -f '${LOG}'" Enter

# UI polish.
tmux set-option -t "$SESSION" status-style "fg=white,bg=black"
tmux set-option -t "$SESSION" pane-border-style "fg=colour240"
tmux set-option -t "$SESSION" pane-active-border-style "fg=colour81"
tmux set-option -t "$SESSION" pane-border-status top
tmux select-pane -t "$SESSION:0.0" -T "CPU / MEM (htop)"
tmux select-pane -t "$SESSION:0.2" -T "GPU"
tmux select-pane -t "$SESSION:0.1" -T "TRAIN LOG"

# Focus log pane by default.
tmux select-pane -t "$SESSION:0.1"

if [[ -t 1 ]]; then
  exec tmux attach-session -t "$SESSION"
fi

echo "tmux session '${SESSION}' is running."
echo "Attach with: tmux attach-session -t ${SESSION}"
