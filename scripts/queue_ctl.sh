#!/usr/bin/env bash
# Control script for the LUCID Dynamic GPU Job Queue (start | stop | status | watchdog | install-cron).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-${CONDA_PREFIX:-$HOME/miniconda3/envs/cdr-gpu}/bin/python}"
QDIR="$ROOT/runs/queue"
PIDFILE="$QDIR/daemon.pid"
LOGFILE="$QDIR/daemon.log"
GPUS="${GPUS:-0,1,2,3,4,5,6,7}"
MIN_FREE_MB="${MIN_FREE_MB:-4500}"
MAX_PER_GPU="${MAX_PER_GPU:-1}"
RESERVATION_START="${RESERVATION_START:-2026-11-01 00:00:00}"
FORCE_NOW="${FORCE_NOW:-0}"

mkdir -p "$QDIR" "$ROOT/.cache/tmp"

is_running() {
  if [[ -f "$PIDFILE" ]]; then
    local pid
    pid="$(cat "$PIDFILE" 2>/dev/null || true)"
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
      return 0
    fi
  fi
  if pgrep -f "cdr.gpu_queue daemon" >/dev/null 2>&1; then
    return 0
  fi
  return 1
}

is_reservation_active() {
  if [[ "$FORCE_NOW" == "1" ]]; then
    return 0
  fi
  local now_ts start_ts
  now_ts="$(date +%s)"
  start_ts="$(date -d "$RESERVATION_START" +%s)"
  [[ "$now_ts" -ge "$start_ts" ]]
}

kill_all_jobs() {
  pkill -9 -u "$(id -un)" -f "cdr\.gpu_queue" 2>/dev/null || true
  pkill -9 -u "$(id -un)" -f "cdr\.(clevr_train|cogent_gen|lucid_3hop|clip_bind)" 2>/dev/null || true
  rm -f "$PIDFILE"
}

cmd="${1:-status}"
case "$cmd" in
  start)
    if ! is_reservation_active; then
      echo "Reservation starts at $RESERVATION_START (now: $(date '+%Y-%m-%d %H:%M:%S %Z')). Not starting GPU jobs before reservation."
      exit 0
    fi
    if is_running; then
      echo "Queue daemon already running."
      "$PY" -m cdr.gpu_queue status
      exit 0
    fi
    extra_args=(--not-before "$RESERVATION_START")
    if [[ "$FORCE_NOW" == "1" ]]; then
      extra_args+=(--force-now)
    fi
    if command -v systemd-run >/dev/null 2>&1 && systemd-run --user --scope true >/dev/null 2>&1; then
      systemd-run --user --scope --unit="lucid-gpu-queue-$$" \
        setsid nohup "$PY" -m cdr.gpu_queue daemon \
        --gpus "$GPUS" --min-free-mb "$MIN_FREE_MB" --max-per-gpu "$MAX_PER_GPU" "${extra_args[@]}" \
        >> "$LOGFILE" 2>&1 < /dev/null &
    else
      setsid nohup "$PY" -m cdr.gpu_queue daemon \
        --gpus "$GPUS" --min-free-mb "$MIN_FREE_MB" --max-per-gpu "$MAX_PER_GPU" "${extra_args[@]}" \
        >> "$LOGFILE" 2>&1 < /dev/null &
    fi
    sleep 2
    echo "Started GPU queue daemon (pid=$(cat "$PIDFILE" 2>/dev/null || echo unknown))."
    "$PY" -m cdr.gpu_queue status
    ;;
  stop)
    kill_all_jobs
    echo "Stopped GPU queue daemon and killed all active LUCID GPU jobs."
    ;;
  status)
    if is_running; then
      echo "Queue daemon is RUNNING (pid=$(cat "$PIDFILE" 2>/dev/null || pgrep -f "cdr.gpu_queue daemon" | head -1))."
    else
      echo "Queue daemon is NOT running (scheduled start: $RESERVATION_START on GPUs $GPUS)."
    fi
    "$PY" -m cdr.gpu_queue status
    tail -n 10 "$LOGFILE" 2>/dev/null || true
    ;;
  watchdog)
    if ! is_reservation_active; then
      if is_running; then
        kill_all_jobs
      fi
      exit 0
    fi
    if ! is_running; then
      "$0" start >/dev/null 2>&1 || true
    fi
    ;;
  install-cron)
    # Fires every minute starting Nov 1 00:00 through Nov 15 23:59 on all 8 GPUs (0-7)
    cron_line="* * 1-15 11 * GPUS=0,1,2,3,4,5,6,7 $ROOT/scripts/queue_ctl.sh watchdog"
    existing="$(crontab -l 2>/dev/null | grep -v "queue_ctl.sh" || true)"
    if [[ -n "$existing" ]]; then
      printf "%s\n%s\n" "$existing" "$cron_line" | crontab -
    else
      printf "%s\n" "$cron_line" | crontab -
    fi
    echo "Installed scheduled cron watchdog for Nov 1 00:00 - Nov 15 23:59 across GPUs 0-7:"
    crontab -l | grep "queue_ctl.sh"
    ;;
  *)
    echo "Usage: $0 {start|stop|status|watchdog|install-cron}" >&2
    exit 1
    ;;
esac
