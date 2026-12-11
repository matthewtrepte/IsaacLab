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


def _by_id(description):
    return {c["id"]: c for section in description["sections"] for c in section["controls"] if "id" in c}


def test_edits_apply_between_steps_and_reset_restores_the_task_default():
    follower, markers, resets = _Follower(), {}, []
    controls = ViewerControls(4, {"Tracking camera": follower}, markers.values(), None, lambda: resets.append(1))
    # Markers registered after the viewer starts are listed.
    markers["arrows"] = _Marker("/Visuals/command_arrows")

    for control, value in [
        ("tracking.0.env", 3),
        ("tracking.0.body", "foot"),
        ("tracking.0.eye", [2, 3, 4]),
        ("marker.0", False),
        ("sim.reset", True),
    ]:
        controls.submit(control, value)
    assert follower.env == 0 and not resets  # the host's thread only queues
    controls.apply()
    assert follower.env == 3 and follower.cfg.track_path == "robot/foot" and follower.cfg.eye == (2.0, 3.0, 4.0)
    assert not markers["arrows"].visible and resets == [1]

    described = _by_id(controls.describe())
    assert described["tracking.0.body"]["value"] == "foot"
    assert described["marker.0"]["value"] is False

    controls.submit("tracking.0.reset", True)
    controls.apply()
    assert follower.env == 0 and follower.cfg.track_path == "robot" and follower.cfg.eye == (1.0, 0.0, 1.0)


def test_an_unknown_asset_shows_an_error_instead_of_raising():
    controls = ViewerControls(1, {"Tracking camera": _Follower()}, (), None, lambda: None)
    controls.submit("tracking.0.asset", "table")
    controls.apply()
    errors = [c for s in controls.describe()["sections"] for c in s["controls"] if c["type"] == "error"]
    assert errors and "table" in errors[0]["label"]
