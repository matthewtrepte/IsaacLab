# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the contact arrows both viewers draw from a scene's contact sensors."""

from types import SimpleNamespace

import torch
from isaaclab_visualizers.contact_arrows import CONTACT_ARROW_LENGTH, contact_sensor_arrows


def _sensor(forces: torch.Tensor, positions: torch.Tensor, threshold: float = 1.0):
    data = SimpleNamespace(
        net_normal_forces_w=SimpleNamespace(torch=forces),
        pos_w=SimpleNamespace(torch=positions),
        contact_pos_w=None,
        normal_force_matrix_w=None,
    )
    return SimpleNamespace(data=data, cfg=SimpleNamespace(force_threshold=threshold))


def test_arrows_start_at_bodies_in_contact_and_point_along_the_force():
    forces = torch.tensor([[[0.0, 0.0, 5.0], [0.0, 0.0, 0.1]], [[0.0, 3.0, 0.0], [0.0, 0.0, 0.0]]])
    positions = torch.arange(12, dtype=torch.float32).reshape(2, 2, 3)
    starts, ends = contact_sensor_arrows([_sensor(forces, positions)], None, "physx")
    assert torch.equal(starts, positions[[0, 1], [0, 0]])
    assert torch.allclose(ends - starts, torch.tensor([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]) * CONTACT_ARROW_LENGTH)


def test_environments_are_filtered_and_no_contact_returns_none():
    forces = torch.tensor([[[0.0, 0.0, 5.0]], [[0.0, 0.0, 5.0]]])
    positions = torch.zeros(2, 1, 3)
    sensor = _sensor(forces, positions)
    assert len(contact_sensor_arrows([sensor], [1], "physx")[0]) == 1
    assert contact_sensor_arrows([_sensor(forces * 0.0, positions)], None, "physx") is None


class _Meshes:
    """Stands in for the overlay publisher, recording what the overlay asks of it."""

    def __init__(self):
        self.calls = []

    def record(self, name, starts, ends, colors, width, hidden, arrow):
        self.calls.append(("record", name, starts is not None))

    def publish(self, renderers):
        self.calls.append(("publish",))

    def hide_all(self, renderers):
        self.calls.append(("hide_all",))


def test_contact_overlay_writes_meshes_only_from_update_and_hides_after_the_switch_goes_off():
    from isaaclab_visualizers.isaac_sim.isaac_sim_contacts import ContactOverlay

    overlay = ContactOverlay(renderer=object(), prefix="test")
    overlay._meshes = meshes = _Meshes()
    sim = SimpleNamespace(
        get_scene_data_provider=lambda: SimpleNamespace(get_contact_sensors=lambda: {})  # nothing in contact
    )
    assert overlay.toggle() is True
    assert meshes.calls == []  # the host's thread only flips the switch
    assert overlay.update(sim, None, "physx") is True  # the first draw needs a render even if nothing moved
    assert overlay.update(sim, None, "physx") is False
    assert meshes.calls[0] == ("record", "contacts", False)
    assert overlay.toggle() is False
    assert overlay.update(sim, None, "physx") is True and meshes.calls[-1] == ("hide_all",)
    assert overlay.update(sim, None, "physx") is False
