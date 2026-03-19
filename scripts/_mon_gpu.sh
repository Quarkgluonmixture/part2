#!/usr/bin/env bash
set -euo pipefail

bar() {
  local pct="$1"
  local width="${2:-30}"
  local full=$((pct * width / 100))
  local empty=$((width - full))
  local f e
  f="$(printf '%*s' "$full" '' | tr ' ' '█')"
  e="$(printf '%*s' "$empty" '' | tr ' ' '░')"
  printf "%s%s" "$f" "$e"
}

to_int() {
  local raw="$1"
  local digits
  digits="$(echo "${raw}" | tr -cd '0-9')"
  if [[ -z "${digits}" ]]; then
    echo "0"
  else
    echo "${digits}"
  fi
}

while true; do
  if ! clear 2>/dev/null; then
    printf '\033[H\033[2J'
  fi

  echo "━━━━━━━━━━━━━━━━━━━━━━━━━━ GPU DASHBOARD ━━━━━━━━━━━━━━━━━━━━━━━━━━"

  line="$(nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw --format=csv,noheader,nounits 2>/dev/null | head -n1 || true)"
  if [[ -z "${line}" ]]; then
    echo "GPU info unavailable (nvidia-smi failed)."
    sleep 1
    continue
  fi

  IFS=',' read -r raw_name raw_util raw_mem_used raw_mem_total raw_temp raw_power <<< "${line}"
  name="$(echo "${raw_name}" | xargs)"
  util="$(to_int "$(echo "${raw_util}" | xargs)")"
  mem_used="$(to_int "$(echo "${raw_mem_used}" | xargs)")"
  mem_total="$(to_int "$(echo "${raw_mem_total}" | xargs)")"
  temp="$(echo "${raw_temp}" | xargs)"
  power="$(echo "${raw_power}" | xargs)"
  if [[ -z "${temp}" ]]; then temp="N/A"; fi
  if [[ -z "${power}" ]]; then power="N/A"; fi

  if [[ "${mem_total}" == "0" ]]; then mem_total=1; fi
  mem_pct=$((mem_used * 100 / mem_total))

  printf "GPU   : %s\n" "${name}"
  printf "UTIL  : [%s] %3d%%\n" "$(bar "${util}" 34)" "${util}"
  printf "VRAM  : [%s] %3d%%  (%s MiB / %s MiB)\n" "$(bar "${mem_pct}" 34)" "${mem_pct}" "${mem_used}" "${mem_total}"
  printf "TEMP  : %s C\n" "${temp}"
  printf "POWER : %s W\n" "${power}"
  echo

  echo "━━━━━━━━━━━━━━━━━━━━━━ GPU COMPUTE PROCESSES ━━━━━━━━━━━━━━━━━━━━━━"
  procs="$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null || true)"
  if [[ -z "${procs}" ]]; then
    echo "No active CUDA compute processes."
  else
    printf "%-8s %-40s %-12s\n" "PID" "PROCESS" "GPU MEM"
    while IFS=',' read -r pid pname mem; do
      pid="$(echo "${pid}" | xargs)"
      pname="$(echo "${pname}" | xargs)"
      mem="$(echo "${mem}" | xargs)"
      printf "%-8s %-40s %-12s\n" "${pid}" "${pname}" "${mem}"
    done <<< "${procs}"
  fi

  sleep 1
done
