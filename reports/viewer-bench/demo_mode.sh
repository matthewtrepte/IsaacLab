#!/bin/bash
# Demo mode: Anymal-D rough, 128 envs, head RGB + depth cameras, Isaac Sim viewer, 9999999 iterations.
# Usage: bash reports/viewer-bench/demo_mode.sh   (NUM_ENVS=..., UI=browser, MODE=play, CHECKPOINT=... to override)
# OSIM_ROOT is an omni_isaac_sim checkout at 44566f2 (matches the dev60559 wheels) with client/dist built.
# VENV is the Python environment with those wheels.
OSIM_ROOT=${OSIM_ROOT:-$HOME/projects/osim-44566f2}
cd "$(dirname "$0")/../.." || exit 1
VENV=${VENV:-.venv-is7-60559}
export OMNI_KIT_ACCEPT_EULA=YES DISPLAY=${DISPLAY:-:0} PYTHONUNBUFFERED=1
# Vulkan needs the X auth file when launched from a non-desktop shell (e.g. over SSH)
GDM_AUTH=/run/user/$(id -u)/gdm/Xauthority
[ -z "${XAUTHORITY:-}" ] && [ -f "$GDM_AUTH" ] && export XAUTHORITY=$GDM_AUTH
H=$OSIM_ROOT/source/applications/apps/sim_viewer
export ISAACLAB_ISAAC_SIM_APP_CLIENT_ROOT=$H/client/dist
export PYTHONPATH=$H/host:$(ls -d $PWD/source/*/ | sed 's:/$::' | tr '\n' ':' | sed 's/:$//')
exec "$VENV/bin/python" reports/viewer-bench/demo_mode.py "$@"
