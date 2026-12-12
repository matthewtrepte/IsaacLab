# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the Isaac Sim viewer's Controls tab: what it describes and how the client's edits apply."""

from __future__ import annotations

from types import SimpleNamespace

from isaaclab_visualizers.isaac_sim.isaac_sim_controls import ViewerControls


class _Follower:
    """A tracking camera follower with one asset, ``robot``, whose bodies are ``base`` and ``foot``."""

    def __init__(self):
        self.cfg = SimpleNamespace(
            eye=(1.0, 0.0, 1.0),
            lookat=(0.0, 0.0, 0.0),
            track_path="robot",
            follow_heading=True,
            heading_smoothing_time_constant=0.2,
        )
        self.env = 0

    def asset_names(self):
        return ["robot"]

    def body_names(self, asset):
        return ["base", "foot"]

    def set_env(self, env):
        self.env = env

    def set_track_path(self, path):
        if path and path.partition("/")[0] != "robot":
            raise ValueError(f"unknown asset {path!r}")
        self.cfg.track_path = path


class _Marker:
    def __init__(self, path):
        self.cfg = SimpleNamespace(prim_path=path)
        self.visible = True

    def is_visible(self):
        return self.visible

    def set_visibility(self, visible):
        self.visible = visible


class _Viewer:
    """The visualizer hooks the Controls tab calls."""

    simulation_paused = False

    def __init__(self):
        self.calls = []

    def is_rendering_paused(self):
        return False

    def set_simulation_paused(self, paused):
        self.calls.append(("pause", paused))

    def set_rendering_paused(self, paused):
        self.calls.append(("render", paused))

    def request_reset(self):
        self.calls.append(("reset",))

    def show_envs(self, env_ids):
        self.calls.append(("envs", env_ids))

    def invalidate_source(self, source):
        pass

    def camera_info(self):
        self.calls.append(("camera_info",))
        return (0.0, 0.0, 1.0), 0.0, 0.0, 60.0


def _controls(viewer, follower=None, markers=()):
    followers = {"isaaclab:sensor_0": ("Tracking camera", follower)} if follower else {}
    return ViewerControls(viewer, 4, "newton", (0, 0, -9.81), followers, {}, markers, None)


def _by_id(description):
    return {c["id"]: c for section in description["sections"] for c in section["controls"] if c.get("id")}


def test_controls_follow_the_newton_panel_and_plots_have_their_own_page():
    controls = _controls(_Viewer(), _Follower())
    titles = [section["title"] for section in controls.describe()["sections"]]
    assert titles == ["Simulation", "Model Overlays", "Visualization Markers", "Rendering Options", "Controls"]
    (plots,) = controls.describe("isaaclab-plots")["sections"]
    assert plots["controls"][0]["label"].startswith("TODO")


def test_the_free_camera_is_read_on_isaac_labs_thread_only():
    # Reading a camera samples it, which writes the stage, so the host's thread must not.
    viewer = _Viewer()
    controls = _controls(viewer)
    assert not any("Position" in c.get("label", "") for c in _labels(controls.describe()))
    assert viewer.calls == []
    controls.apply()
    assert viewer.calls == [("camera_info",)]
    assert any(c.get("label", "").startswith("Position: (0.00, 0.00, 1.00)") for c in _labels(controls.describe()))


def _labels(description):
    return [c for section in description["sections"] for c in section["controls"]]


def test_edits_apply_between_steps_and_reset_restores_the_task_default():
    viewer, follower, markers = _Viewer(), _Follower(), {}
    controls = _controls(viewer, follower, markers.values())
    # Markers registered after the viewer starts are listed.
    markers["arrows"] = _Marker("/Visuals/command_arrows")

    for control, value in [
        ("render.camera_source", "Tracking camera"),
        ("tracking.isaaclab:sensor_0.env", 3),
        ("tracking.isaaclab:sensor_0.body", "foot"),
        ("tracking.isaaclab:sensor_0.eye", [2, 3, 4]),
        ("tracking.env_only", True),
        ("marker.0", False),
        ("sim.pause", True),
        ("sim.reset", True),
    ]:
        controls.submit(control, value)
    assert follower.env == 0 and not viewer.calls  # the host's thread only queues
    controls.apply()
    assert follower.env == 3 and follower.cfg.track_path == "robot/foot" and follower.cfg.eye == (2.0, 3.0, 4.0)
    assert not markers["arrows"].visible
    assert ("pause", True) in viewer.calls and ("reset",) in viewer.calls
    assert viewer.calls[-3] == ("envs", [3])  # only the tracked environment is drawn

    described = _by_id(controls.describe())
    assert described["tracking.isaaclab:sensor_0.body"]["value"] == "foot"
    assert described["marker.0"]["value"] is False
    assert described["sim.visible_envs"]["disabled"]

    controls.submit("tracking.isaaclab:sensor_0.reset", True)
    controls.submit("render.camera_source", "Perspective")
    controls.apply()
    assert follower.env == 0 and follower.cfg.track_path == "robot" and follower.cfg.eye == (1.0, 0.0, 1.0)
    assert viewer.calls[-1] == ("envs", None)  # the Perspective shows every environment again


def test_limited_envs_keep_the_tracking_cameras_env():
    viewer = _Viewer()
    controls = _controls(viewer, _Follower())
    controls.submit("tracking.isaaclab:sensor_0.env", 3)
    controls.submit("sim.visible_envs", 2)
    controls.submit("render.camera_source", "Tracking camera")
    controls.apply()
    assert viewer.calls[-2:] == [("envs", [0, 1]), ("envs", [0, 3])]


def test_an_unknown_asset_shows_an_error_instead_of_raising():
    controls = _controls(_Viewer(), _Follower())
    controls.submit("render.camera_source", "Tracking camera")
    controls.submit("tracking.isaaclab:sensor_0.asset", "table")
    controls.apply()
    errors = [c for s in controls.describe()["sections"] for c in s["controls"] if c["type"] == "error"]
    assert errors and "table" in errors[0]["label"]
