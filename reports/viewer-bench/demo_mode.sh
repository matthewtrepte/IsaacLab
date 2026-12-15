#!/bin/bash
# Demo mode: Anymal-D rough, 128 envs, head RGB + depth cameras, Isaac Sim viewer, 9999999 iterations.
# Usage: bash reports/viewer-bench/demo_mode.sh   (NUM_ENVS=..., UI=browser to override)
OSIM=${OSIM:-/tmp/claude-1001/-home-horde-projects-IsaacLab/8bdfe06f-d82b-4f82-a745-a694c7215807/scratchpad}
cd /home/horde/projects/IsaacLab
export OMNI_KIT_ACCEPT_EULA=YES DISPLAY=${DISPLAY:-:0} XAUTHORITY=${XAUTHORITY:-/run/user/1001/gdm/Xauthority} PYTHONUNBUFFERED=1
H=$OSIM/osim-develop/source/applications/apps/sim_viewer
export ISAACLAB_ISAAC_SIM_APP_CLIENT_ROOT=$H/client/dist
export PYTHONPATH=$H/host:$(ls -d $PWD/source/*/ | sed 's:/$::' | tr '\n' ':')$OSIM/extra_pkgs
exec .venv-is7-60559/bin/python reports/viewer-bench/demo_mode.py "$@"
