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

    def __init__(self):
        self.calls = []

    def show_envs(self, env_ids):
        self.calls.append(("envs", env_ids))

    def invalidate_source(self, source):
        pass

    def focal_length(self, source):
        return 24.0

    def set_focal_length(self, source, focal_length):
        self.calls.append(("focal", source, focal_length))


def _controls(viewer, follower=None, markers=()):
    followers = {"isaaclab:sensor_0": ("Tracking Camera", follower)} if follower else {}
    return ViewerControls(viewer, 4, "newton", followers, {}, markers, None)


def _by_id(description):
    return {c["id"]: c for section in description["sections"] for c in section["controls"] if c.get("id")}


def test_controls_follow_the_newton_workspace_and_plots_have_their_own_page():
    controls = _controls(_Viewer(), _Follower())
    sections = controls.describe()["sections"]
    titles = [section["title"] for section in sections]
    assert titles == ["Simulation", "Camera", "Debug Visuals", "Selection API", "Key Bindings"]
    # Pause, rendering and reset are the toolbar's buttons only, and each viewport's dropdown picks its camera.
    controls_ = _labels(controls.describe())
    assert not [c for c in controls_ if c["type"] == "button" and c["id"].startswith("sim.")]
    assert not [c for c in controls_ if c.get("id") == "render.camera_source"]
    # The Camera section shows the camera in front: the Perspective Camera, then the tracking camera once its tab is.
    assert {"type": "heading", "label": "Perspective Camera"} in controls_
    controls.submit("camera.active", "isaaclab:sensor_0")
    controls.apply()
    controls_ = _labels(controls.describe())
    assert {"type": "heading", "label": "Tracking Camera"} in controls_
    assert {"type": "heading", "label": "Perspective Camera"} not in controls_
    (plots,) = controls.describe("isaaclab-plots")["sections"]
    assert plots["controls"][0]["label"].startswith("TODO")


def _labels(description):
    return [c for section in description["sections"] for c in section["controls"]]


def test_edits_apply_between_steps_and_reset_restores_the_task_default():
    viewer, follower, markers = _Viewer(), _Follower(), {}
    controls = _controls(viewer, follower, markers.values())
    # Markers registered after the viewer starts are listed.
    markers["arrows"] = _Marker("/Visuals/command_arrows")

    for control, value in [
        ("camera.active", "isaaclab:sensor_0"),
        ("tracking.isaaclab:sensor_0.env", 3),
        ("tracking.isaaclab:sensor_0.body", "foot"),
        ("tracking.isaaclab:sensor_0.eye", [2, 3, 4]),
        ("tracking.isaaclab:sensor_0.env_only", True),
        ("marker.0", False),
    ]:
        controls.submit(control, value)
    assert follower.env == 0 and not viewer.calls  # the host's thread only queues
    controls.apply()
    assert follower.env == 3 and follower.cfg.track_path == "robot/foot" and follower.cfg.eye == (2.0, 3.0, 4.0)
    assert not markers["arrows"].visible
    assert viewer.calls[-1] == ("envs", [3])  # only the tracked environment is drawn

    described = _by_id(controls.describe())
    assert described["tracking.isaaclab:sensor_0.body"]["value"] == "foot"
    assert described["marker.0"]["value"] is False
    assert described["render.visible_envs"]["disabled"]

    controls.submit("tracking.isaaclab:sensor_0.reset", True)
    controls.submit("tracking.isaaclab:sensor_0.env_only", False)
    controls.apply()
    assert follower.env == 0 and follower.cfg.track_path == "robot" and follower.cfg.eye == (1.0, 0.0, 1.0)
    assert viewer.calls[-1] == ("envs", None)  # every environment is drawn again


def test_limited_envs_keep_the_tracking_cameras_env():
    viewer = _Viewer()
    controls = _controls(viewer, _Follower())
    controls.submit("tracking.isaaclab:sensor_0.env", 3)
    controls.submit("render.visible_envs", 2)
    controls.apply()
    assert viewer.calls[-1] == ("envs", [0, 3])


def test_an_unknown_asset_shows_an_error_instead_of_raising():
    controls = _controls(_Viewer(), _Follower())
    controls.submit("camera.active", "isaaclab:sensor_0")
    controls.submit("tracking.isaaclab:sensor_0.asset", "table")
    controls.apply()
    errors = [c for s in controls.describe()["sections"] for c in s["controls"] if c["type"] == "error"]
    assert errors and "table" in errors[0]["label"]


def test_the_perspective_and_tracking_cameras_have_a_lens_and_the_perspective_a_speed():
    viewer = _Viewer()
    controls = _controls(viewer, _Follower())
    described = _by_id(controls.describe())
    assert described["camera.focal_length."]["value"] == 24.0
    assert described["camera.fly_speed"]["publish"] == "isaaclabFlySpeed"  # the client's WASD speed reads it
    controls.submit("camera.active", "isaaclab:sensor_0")
    controls.submit("camera.focal_length.isaaclab:sensor_0", 100.0)
    controls.submit("camera.fly_speed", 12.0)
    controls.apply()
    assert viewer.calls[-1] == ("focal", "isaaclab:sensor_0", 64.0)  # clamped to the slider's range
    assert controls.fly_speed == 12.0
    assert "camera.focal_length.isaaclab:sensor_0" in _by_id(controls.describe())


def test_physics_overlays_switch_from_the_debug_visuals_section():
    from types import SimpleNamespace

    overlays = SimpleNamespace(
        error=None, shown={"joints": False, "com": False, "inertia_boxes": False, "springs": False}
    )
    overlays.set = lambda key, value: overlays.shown.__setitem__(key, value)
    controls = ViewerControls(_Viewer(), 4, "newton", {}, {}, (), None, physics_overlays=overlays)
    toggles = _by_id(controls.describe())
    assert {"overlay.physics.joints", "overlay.physics.com", "overlay.physics.inertia_boxes"} <= set(toggles)
    assert not toggles["overlay.physics.joints"].get("disabled")
    controls.submit("overlay.physics.joints", True)
    controls.apply()
    assert overlays.shown["joints"] and _by_id(controls.describe())["overlay.physics.joints"]["value"]
    # Without a Newton model of the scene the toggles stay listed, disabled, with the reason.
    overlays.error = "Physics overlays are unavailable: no model"
    labels = {c["label"]: c for c in _labels(controls.describe()) if c.get("label")}
    assert labels["Show Joints"]["disabled"] and labels["Show Joints"]["tip"] == overlays.error
