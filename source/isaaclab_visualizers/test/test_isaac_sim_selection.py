# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the Isaac Sim viewer's Articulation Selector: matching, filtering, and the values it shows."""

from __future__ import annotations

from types import SimpleNamespace

import torch
from isaaclab_visualizers.isaac_sim.isaac_sim_selection import ArticulationSelector


def _robot(num_envs: int = 3) -> SimpleNamespace:
    joints = ["hip_fl", "knee_fl", "hip_fr", "knee_fr"]
    data = SimpleNamespace(joint_pos=torch.arange(num_envs * 4, dtype=torch.float32).reshape(num_envs, 4))
    return SimpleNamespace(joint_names=joints, body_names=["base", "foot"], is_fixed_base=False, data=data)


def _labels(controls):
    return [control["label"] for control in controls]


def test_selector_filters_joints_and_shows_one_environment():
    selector = ArticulationSelector({"robot": _robot(), "door": _robot()}, num_envs=3)
    for field, value in (("pattern", "rob*"), ("include_joints", "hip_*, knee_fl"), ("exclude_joints", "hip_fr")):
        selector.apply(field, value)
    selector.apply("create", True)
    selector.apply("show_values", True)
    selector.apply("env", 2)
    selector.sample()

    labels = _labels(selector.controls())
    assert "Articulations: robot" in labels and "Count: 3" in labels and "Joints: 2" in labels
    # environment 2's hip_fl and knee_fl (joint_pos row 2 is 8..11)
    assert "hip_fl: 8." in labels and "knee_fl: 9." in labels
    assert not any(label.startswith("hip_fr") for label in labels)


def test_selector_reports_a_pattern_that_matches_nothing():
    selector = ArticulationSelector({"robot": _robot()}, num_envs=3)
    selector.apply("pattern", "arm")
    selector.apply("create", True)
    controls = selector.controls()
    assert controls[0]["type"] == "error" and "'arm'" in controls[0]["label"]
    assert "Show Values" not in _labels(controls)
