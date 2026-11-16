#!/usr/bin/env bash
# Install a systemd *user* service so the worker starts at boot and restarts if it crashes.
set -e
DIR="$(cd "$(dirname "$0")" && pwd)"
UNIT_DIR="$HOME/.config/systemd/user"
mkdir -p "$UNIT_DIR" "$DIR/logs"
# stop a manually started worker first
if [ -f "$DIR/state/daemon.pid" ] && kill -0 "$(cat "$DIR/state/daemon.pid")" 2>/dev/null; then
  kill -TERM "$(cat "$DIR/state/daemon.pid")"; sleep 3
fi
cat > "$UNIT_DIR/mhrl-portfolio.service" <<EOF
[Unit]
Description=MH-RL portfolio worker

[Service]
Type=simple
ExecStart=/bin/bash -c 'cd "$DIR" && exec .venv/bin/python -m mhrl.daemon >> logs/daemon.log 2>&1'
Restart=on-failure
RestartSec=30
Nice=10
KillSignal=SIGTERM
TimeoutStopSec=60

[Install]
WantedBy=default.target
EOF
systemctl --user daemon-reload
systemctl --user enable --now mhrl-portfolio
# keep running when you are logged out / after reboot without logging in
loginctl enable-linger "$USER" 2>/dev/null || echo "(optional) run: sudo loginctl enable-linger $USER"
echo "Service installed and running. Check: systemctl --user status mhrl-portfolio   or ./status.sh"
