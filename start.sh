#!/usr/bin/env bash
# Start the worker in the background (survives closing the terminal, not a reboot;
# use ./install_service.sh for that).
cd "$(dirname "$0")"
mkdir -p logs state
if [ -f state/daemon.pid ] && kill -0 "$(cat state/daemon.pid)" 2>/dev/null; then
  echo "Already running (pid $(cat state/daemon.pid)). Status: ./status.sh"
  exit 0
fi
nohup .venv/bin/python -m mhrl.daemon >> logs/daemon.log 2>&1 &
sleep 2
echo "Started (pid $(cat state/daemon.pid 2>/dev/null)). Log: logs/daemon.log   Status: ./status.sh"
