#!/usr/bin/env bash
# Stop the worker. The running job is re-queued; RL training resumes from its last checkpoint.
cd "$(dirname "$0")"
if systemctl --user is-active --quiet mhrl-portfolio 2>/dev/null; then
  systemctl --user stop mhrl-portfolio && echo "Stopped (systemd service)."
  exit 0
fi
if [ -f state/daemon.pid ] && kill -0 "$(cat state/daemon.pid)" 2>/dev/null; then
  kill -TERM "$(cat state/daemon.pid)" && echo "Stopping pid $(cat state/daemon.pid)..."
else
  echo "Not running."
fi
