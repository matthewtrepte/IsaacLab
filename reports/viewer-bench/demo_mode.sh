#!/bin/bash
# Demo mode: Anymal-D rough, 128 envs, head RGB + depth cameras, Isaac Sim viewer, 9999999 iterations.
# Usage: bash reports/viewer-bench/demo_mode.sh   (NUM_ENVS=..., UI=browser to override)
# OSIM_ROOT is an omni_isaac_sim checkout at 44566f2 (matches the dev60559 wheels) with client/dist built.
OSIM_ROOT=${OSIM_ROOT:-$HOME/projects/osim-44566f2}
cd /home/horde/projects/IsaacLab
export OMNI_KIT_ACCEPT_EULA=YES DISPLAY=${DISPLAY:-:0} XAUTHORITY=${XAUTHORITY:-/run/user/1001/gdm/Xauthority} PYTHONUNBUFFERED=1
H=$OSIM_ROOT/source/applications/apps/sim_viewer
export ISAACLAB_ISAAC_SIM_APP_CLIENT_ROOT=$H/client/dist
export PYTHONPATH=$H/host:$(ls -d $PWD/source/*/ | sed 's:/$::' | tr '\n' ':' | sed 's/:$//')
exec .venv-is7-60559/bin/python reports/viewer-bench/demo_mode.py "$@"
