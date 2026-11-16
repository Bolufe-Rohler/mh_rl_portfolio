#!/usr/bin/env bash
# One-time setup: creates .venv in this folder and installs dependencies (~5 GB with CUDA torch).
set -e
cd "$(dirname "$0")"
chmod +x ./*.sh
if ! python3 -m venv --help >/dev/null 2>&1; then
  echo "python3-venv is missing. Run:  sudo apt install python3-venv   then re-run ./setup.sh"
  exit 1
fi
[ -d .venv ] || python3 -m venv .venv
. .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
echo
echo "Running a 1-minute self-test..."
python -m mhrl.selftest
echo
echo "Setup OK. Start the worker with ./start.sh  (or ./install_service.sh to survive reboots)"
