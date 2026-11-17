#!/bin/bash
# Preflight (experiments doc §7): one whole node, about 45 minutes (limit 1.5 h).
#
#     ACCOUNT=<cpu-account> bash slurm/narval/01-preflight.sh      # from a login node: submits
#
# Runs python -m mhrl.preflight: versions and seed ledger; function values against the desktop
# references; unit tests; smoke run of every job kind through the real runner (stages A-C at a
# mini budget, then the analysis); timing pilot = development-band re-evaluation of five tuned
# arms against their desktop results, which sets the speed factor used to size the slices.
# Report: $MHRL_RUN/campaign/preflight/report.md (exit status 0 = PASS).
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=0
#SBATCH --time=1:30:00
#SBATCH --job-name=mhrl-preflight

set -euo pipefail
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    : "${ACCOUNT:?set ACCOUNT=<cpu account>}"
    source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib.sh"
    mkdir -p "$MHRL_RUN/logs"
    sbatch --account="$ACCOUNT" --output="$MHRL_RUN/logs/preflight-%j.out" \
        --export=ALL,PROJECT_ROOT="$PROJECT_ROOT",MHRL_RUN="$MHRL_RUN",VENV="$VENV",PYVER="$PYVER" \
        "${BASH_SOURCE[0]}"
    echo "log: $MHRL_RUN/logs/preflight-<jobid>.out; report: $MHRL_RUN/campaign/preflight/report.md"
    exit 0
fi
source "${PROJECT_ROOT:?}/slurm/narval/lib.sh"
mhrl_activate
mhrl_banner
python -m mhrl.preflight "$@"
