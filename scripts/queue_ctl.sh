#!/usr/bin/env bash
# Control script for the LUCID Dynamic GPU Job Queue (start | stop | status | watchdog | install-cron).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="/home/achinda1/miniconda3/envs/cdr-gpu/bin/python"
QDIR="$ROOT/runs/queue"
PIDFILE="$QDIR/daemon.pid"
LOGFILE="$QDIR/daemon.log"
GPUS="${GPUS:-4,5,6,7}"
MIN_FREE_MB="${MIN_FREE_MB:-4500}"
MAX_PER_GPU="${MAX_PER_GPU:-1}"

mkdir -p "$QDIR" "$ROOT/.cache/tmp"

is_running() {
  if [[ -f "$PIDFILE" ]]; then
    local pid
    pid="$(cat "$PIDFILE" 2>/dev/null || true)"
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
      return 0
    fi
  fi
  return 1
}

cmd="${1:-status}"
case "$cmd" in
  start)
    if is_running; then
      echo "Queue daemon already running (pid=$(cat "$PIDFILE"))."
      "$PY" -m cdr.gpu_queue status
      exit 0
    fi
    setsid nohup "$PY" -m cdr.gpu_queue daemon \
      --gpus "$GPUS" --min-free-mb "$MIN_FREE_MB" --max-per-gpu "$MAX_PER_GPU" \
      >> "$LOGFILE" 2>&1 < /dev/null &
    sleep 2
    echo "Started GPU queue daemon (pid=$(cat "$PIDFILE" 2>/dev/null || echo unknown))."
    "$PY" -m cdr.gpu_queue status
    ;;
  stop)
    if is_running; then
      kill "$(cat "$PIDFILE")" && rm -f "$PIDFILE"
      echo "Stopped GPU queue daemon."
    else
      echo "Queue daemon is not running."
    fi
    ;;
  status)
    if is_running; then
      echo "Queue daemon is RUNNING (pid=$(cat "$PIDFILE"))."
    else
      echo "Queue daemon is NOT running."
    fi
    "$PY" -m cdr.gpu_queue status
    tail -n 10 "$LOGFILE" 2>/dev/null || true
    ;;
  watchdog)
    if ! is_running; then
      "$0" start >/dev/null 2>&1 || true
    fi
    ;;
  install-cron)
    cron_line="*/5 * * * * $ROOT/scripts/queue_ctl.sh watchdog"
    (crontab -l 2>/dev/null | grep -v "queue_ctl.sh" || true; echo "$cron_line") | crontab -
    echo "Installed cron watchdog:"
    crontab -l | grep "queue_ctl.sh"
    ;;
  *)
    echo "Usage: $0 {start|stop|status|watchdog|install-cron}" >&2
    exit 1
    ;;
esac
