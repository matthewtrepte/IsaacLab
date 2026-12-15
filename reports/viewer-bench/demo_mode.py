"""Demo mode: train Anymal-D rough with head-mounted RGB and depth cameras, shown in the Isaac Sim viewer.

Runs RSL-RL training for a practically endless number of iterations, or with MODE=play, plays CHECKPOINT
in real time (no PPO update pauses, so the viewer stays smooth for recordings). Env vars: NUM_ENVS (default 128),
HEAD_CAM_SIZE (default 128), UI (desktop or browser), TASK, MODE (train or play), CHECKPOINT.
"""

import os
import sys

from isaaclab_rl.entrypoints.backends import play_rsl_rl, train_rsl_rl

PLAY = os.environ.get("MODE", "train") == "play"
CHECKPOINT = os.environ.get("CHECKPOINT", "logs/rsl_rl/anymal_d_rough/2026-12-15_05-24-45/model_600.pt")
entrypoint = play_rsl_rl if PLAY else train_rsl_rl
_resolve = entrypoint.resolve_task_config


def _resolve_with_head_cams(task, agent, *args, **kwargs):
    env_cfg, agent_cfg = _resolve(task, agent, *args, **kwargs)
    import isaaclab.sim as sim_utils
    from isaaclab.sensors import CameraCfg
    from isaaclab.visualizers import PerspectiveCameraCfg, SceneCameraCfg
    from isaaclab_visualizers.isaac_sim import IsaacSimBackendCfg

    viz = env_cfg.sim.visualizer_cfgs
    viz.backend = IsaacSimBackendCfg(ui=os.environ.get("UI", "desktop"))
    size = int(os.environ.get("HEAD_CAM_SIZE", "128"))
    cameras = list(viz.cameras or [PerspectiveCameraCfg(eye=viz.eye, lookat=viz.lookat, focal_length=viz.focal_length)])
    # 128x128 RGB and depth cameras on each robot's base, looking ahead; each is a viewport source in the viewer.
    for name, data_types in (("head_rgb_camera", ["rgb"]), ("head_depth_camera", ["distance_to_image_plane"])):
        setattr(
            env_cfg.scene,
            name,
            CameraCfg(
                prim_path=f"{{ENV_REGEX_NS}}/Robot/base/{name}",
                update_period=0.0,
                width=size,
                height=size,
                data_types=data_types,
                renderer_cfg=viz.backend.renderer_cfg,
                spawn=sim_utils.PinholeCameraCfg(focal_length=12.0, clipping_range=(0.05, 20.0)),
                offset=CameraCfg.OffsetCfg(pos=(0.45, 0.0, 0.1), rot=(0.0, 0.1305, 0.0, 0.9914), convention="world"),
            ),
        )
        cameras.append(SceneCameraCfg(prim_path=f"{{ENV_REGEX_NS}}/Robot/base/{name}"))
    viz.cameras = cameras
    return env_cfg, agent_cfg


entrypoint.resolve_task_config = _resolve_with_head_cams

if __name__ == "__main__":
    argv = [
        "--task", os.environ.get("TASK", "Isaac-Velocity-Rough-AnymalD"),
        "--num_envs", os.environ.get("NUM_ENVS", "128"),
        *(["--checkpoint", CHECKPOINT, "--real-time"] if PLAY else ["--max_iterations", "9999999"]),
        *sys.argv[1:],
    ]  # fmt: skip
    entrypoint.run(argv)
