# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the Isaac Sim 7 viewer visualizer: registration, its scene stage and the host's writes."""

from __future__ import annotations

import numpy as np
import pytest
from isaaclab_visualizers.isaac_sim import IsaacSimBackendCfg
from isaaclab_visualizers.isaac_sim.isaac_sim_host_stage import SceneWriter

from isaaclab.scene_data.scene_data_provider import REQUIRES_STAGE_AND_MODEL
from isaaclab.visualizers.visualizer_cfg import VISUALIZER_TYPES

_SCENE = """#usda 1.0
def "World"
{
    def "envs"
    {
        def Xform "env_0"
        {
            def Cube "box"
            {
            }
        }
    }
    over "ground"
    {
    }
}
"""


def test_isaac_sim_is_registered():
    assert "isaac_sim" in VISUALIZER_TYPES
    assert REQUIRES_STAGE_AND_MODEL["isaac_sim"] == (True, False)
    cfg = IsaacSimBackendCfg()
    assert cfg.visualizer_type == "isaac_sim"
    # The viewer's cameras render on a scene stage whose context the host attaches to, so its panes read it.
    assert cfg.renderer_cfg.usd_context


def test_viewer_camera_moves_go_to_the_sensor():
    moved = []
    writer = SceneWriter(scene=None, cameras={"/World/viewer_camera_0_0": moved.append})
    pose = np.eye(4)
    pose[3, :3] = (1.0, 2.0, 3.0)
    writer.write(["/World/viewer_camera_0_0"], "omni:xform", pose.reshape(1, 16))
    assert len(moved) == 1
    np.testing.assert_allclose(moved[0], pose)


def test_driven_camera_writes_are_ignored():
    # A tracking camera is Isaac Lab's: the host's restore and navigation writes must not move it or reach the stage.
    moved = []
    writer = SceneWriter(
        scene=None, cameras={"/World/viewer_camera_0_0": moved.append, "/World/envs/env_0/Robot/tracker": None}
    )
    writer.write(["/World/envs/env_0/Robot/tracker"], "omni:xform", np.eye(4).reshape(1, 16))
    writer.write(["/World/envs/env_0/Robot/tracker"], "focusDistance", np.array([1.0], dtype=np.float32))
    assert moved == []
    pose = np.eye(4)
    writer.write(
        ["/World/envs/env_0/Robot/tracker", "/World/viewer_camera_0_0"],
        "omni:xform",
        np.stack([pose, pose]).reshape(2, 16),
    )
    assert len(moved) == 1


def test_patched_client_adds_the_buttons_and_camera_sources(tmp_path):
    client_module = pytest.importorskip("isaacsim.application.client.impl.launch")
    from isaaclab_visualizers.isaac_sim.isaac_sim_camera_controls import (
        CAMERA_SOURCE_PREFIX,
        CONTACTS_ROUTE,
        RENDER_PAUSE_ROUTE,
        patched_client,
    )

    patched = patched_client(client_module.client_directory(), tmp_path, camera_controls=False)
    assert patched is not None
    toolbar = (patched / "renderer" / "panes" / "toolbar.js").read_text()
    assert "renderpause" in toolbar and RENDER_PAUSE_ROUTE in toolbar
    assert "contacts" in toolbar and CONTACTS_ROUTE in toolbar
    viewport = (patched / "renderer" / "panes" / "viewport.js").read_text()
    assert "Isaac Lab cameras" not in viewport and "Perspective Camera" in viewport
    assert CAMERA_SOURCE_PREFIX in viewport
    cameras = (patched / "renderer" / "panes" / "viewport-cameras.js").read_text()
    assert "return [];" in cameras and "STANDARD_VIEWS = ['perspective'];" in cameras
    dock = (patched / "renderer" / "dock.js").read_text()
    assert "openPaneAsTab" in dock and "'Perspective Camera'" in dock
    assert "Reset Episode" in toolbar and "Pause Simulation" in toolbar
    window = (patched / "electron" / "main-process-contract.cjs").read_text()
    assert "icon: env.ISAACLAB_WINDOW_ICON" in window
    camera = (patched / "renderer" / "panes" / "viewport-camera.js").read_text()
    assert "globalThis.isaaclabFlySpeed" in camera  # the Controls tab's Camera Speed


def test_host_attaches_to_the_stage_isaac_lab_owns():
    pytest.importorskip("isaacsim.context.usd")
    from isaaclab_ov.stage import OvstageBackend, OvstageBackendCfg

    from isaacsim.common.interfaces import Query
    from isaacsim.context.usd import Backend, make_usd_context

    backend = OvstageBackend(OvstageBackendCfg(usd_context=True))
    try:
        backend.populate(_SCENE)
        host = make_usd_context(Backend.OVSTAGE)
        host.attach(backend.usd_context.stage_id)
        assert host.stage_pointer == backend.usd_context.stage_pointer
        # Isaac Lab's typeless containers are listed once typed.
        assert host.read(Query("/World"), "usd-prim-type")[0] == "Xform"
        assert "/World" in host.read(Query("/"), "usd-children")[0]
        assert host.read(Query("/World/envs"), "usd-children")[0] == ["/World/envs/env_0"]
        host.close()
    finally:
        backend.close()


class _FakeAsset:
    """Root poses per environment and the writes the viewer's gizmo makes, in Isaac Lab's (x, y, z, w) order."""

    def __init__(self, prim_path: str, poses):
        import torch

        self.cfg = type("Cfg", (), {"prim_path": prim_path})()
        self._poses = torch.tensor(poses, dtype=torch.float32)
        self.data = type("Data", (), {})()
        self.data.root_link_pose_w = type("Pose", (), {"torch": self._poses})()
        self.data.root_link_vel_w = type("Velocity", (), {"torch": torch.zeros((len(poses), 6))})()
        self.velocities = []

    def write_root_link_pose_to_sim_index(self, *, root_pose, env_ids):
        self._poses[env_ids.long()] = root_pose

    def write_root_link_velocity_to_sim_index(self, *, root_velocity, env_ids):
        self.velocities.append((env_ids.tolist(), root_velocity.tolist()))


def _backend():
    from types import SimpleNamespace

    from isaaclab_visualizers.isaac_sim.isaac_sim_manipulation import AssetOwners, AssetPoseBackend

    robot = _FakeAsset("/World/envs/env_.*/Robot", [[0, 0, 0, 0, 0, 0, 1], [5, 0, 0, 0, 0, 0, 1]])
    owners = AssetOwners(SimpleNamespace(articulations={"robot": robot}, rigid_objects={}))
    forwards = []
    bodies = ["/World/envs/env_0/Robot/pelvis", "/World/envs/env_1/Robot/pelvis"]
    roots = ["/World/envs/env_0/Robot", "/World/envs/env_1/Robot"]
    return robot, owners, AssetPoseBackend(owners, bodies, roots, lambda: forwards.append(1)), forwards


def test_any_prim_of_an_asset_resolves_to_its_instance():
    _, owners, backend, _ = _backend()
    owner = owners("/World/envs/env_1/Robot/torso_link/visuals/mesh_0")
    assert owner.env_id == 1 and owner.root == "/World/envs/env_1/Robot"
    assert owners("/World/ground") is None
    # The selection manipulation reads body world matrices and moves instance roots.
    assert {"/World/envs/env_1/Robot/pelvis", "/World/envs/env_1/Robot"} <= backend.paths


def test_pose_backend_places_the_instance_at_rest_and_restores_it():
    robot, _, backend, forwards = _backend()
    root = "/World/envs/env_1/Robot"
    captured = backend.capture(root)
    np.testing.assert_allclose(captured[0], [[5, 0, 0]])
    turn = np.array([[0.0, 0.0, np.sin(np.pi / 4), np.cos(np.pi / 4)]])
    backend.hold(root, np.array([[5.0, 0.0, 1.0]]), turn, view=None)
    backend.flush(view=None)
    np.testing.assert_allclose(robot._poses[1].numpy(), [5, 0, 1, *turn[0]], atol=1e-6)
    np.testing.assert_allclose(robot._poses[0].numpy(), [0, 0, 0, 0, 0, 0, 1])
    assert robot.velocities[-1] == ([1], [[0.0] * 6]) and forwards == [1]
    backend.restore(root, captured, view=None)
    np.testing.assert_allclose(robot._poses[1].numpy(), [5, 0, 0, 0, 0, 0, 1])


def test_only_instance_roots_are_moved():
    _, _, backend, _ = _backend()
    with pytest.raises(ValueError, match="asset instances"):
        backend.hold("/World/envs/env_1/Robot/pelvis", np.zeros((1, 3)), np.array([[0, 0, 0, 1.0]]), view=None)
    with pytest.raises(ValueError, match="asset instances"):
        backend.capture("/World/ground")


def test_selection_outline_covers_the_selected_prims_descendants(monkeypatch):
    from isaaclab_visualizers.isaac_sim import isaac_sim_host_adapter
    from isaaclab_visualizers.isaac_sim.isaac_sim_host_adapter import SelectionOutline

    monkeypatch.setattr(isaac_sim_host_adapter, "_query", lambda paths: list(paths))

    tree = {"/env_0": ["/env_0/Robot"], "/env_0/Robot": ["/env_0/Robot/base", "/env_0/Robot/leg"]}

    class Context:
        def read(self, query, attribute):
            assert attribute == "usd-children"
            return [tree.get(path, []) for path in query]

    outlined = []
    renderer = type("Renderer", (), {"set_selection_outline": lambda self, paths: outlined.append(paths)})()
    SelectionOutline(renderer, context=Context()).set_selection_outline(["/env_0"])
    assert outlined == [["/env_0", "/env_0/Robot", "/env_0/Robot/base", "/env_0/Robot/leg"]]


def test_launch_declares_tracking_cameras_beside_a_free_view():
    from isaaclab.app.sim_launcher import _declare_isaac_sim_cameras
    from isaaclab.visualizers import SceneCameraCfg, TrackingCameraCfg, VisualizerCfg

    tracker = TrackingCameraCfg(eye=(2.0, 0.0, 1.0), track_path="robot")
    cfg = VisualizerCfg(cameras=[tracker], backend=IsaacSimBackendCfg())
    scene = type("Scene", (), {})()
    _declare_isaac_sim_cameras(scene, 0, cfg)
    # The free perspective view comes first and the tracker keeps its follower settings under its own camera.
    assert [camera.prim_path for camera in cfg.cameras] == ["/World/viewer_camera_0_0", "/World/viewer_camera_0_1"]
    assert all(isinstance(camera, SceneCameraCfg) for camera in cfg.cameras)
    assert cfg.backend.tracking_cameras == {"/World/viewer_camera_0_1": tracker}
    # Both are declared at the shape of the layout's docked viewport, squarer than the window, as in the Newton viewer.
    width, height = cfg.window.fit_to_display()
    declared = vars(scene)["viewer_camera_0_1"]
    assert (declared.width, declared.height) == (round((width - 44) * 0.595), height - 76)
    assert declared.width / declared.height < width / height


def test_renderer_switches_apply_on_isaac_labs_thread(tmp_path):
    pytest.importorskip("isaacsim.viewports.authoring")
    from concurrent.futures import Future
    from types import SimpleNamespace

    from isaaclab_visualizers.isaac_sim.isaac_sim_host_world import HostWorldOpener

    scene = tmp_path / "scene.usda"
    scene.write_text(_SCENE)
    opener = HostWorldOpener(scene, None, None, (), None, None, (0, 0, 1), 1.0, (), None, None, None)
    rtx, gl, vk = (
        SimpleNamespace(mode=SimpleNamespace(renderer=name, label=name)) for name in ("ovrtx", "opengl", "vulkan")
    )
    world = SimpleNamespace(renderers=(rtx, gl, vk), product_renderers={})
    opener._world = world
    product = "/IsaacLabViewer/Viewport_0"
    started = []

    def start(name):
        if name == "vulkan":
            raise RuntimeError("no Vulkan device")
        started.append(name)

    def switch(target):
        future = Future()
        opener._moves.append((product, target, future))
        return future, opener.apply_moves(start)

    # The Isaac Sim renderer starts with the switch, and the host then reads the product's renderer from the world.
    future, moved = switch(gl)
    assert future.result() is None and moved == [product] and started == ["opengl"]
    assert opener.renderer_of(product) == "opengl" and world.product_renderers[product] is gl
    # A renderer that cannot start leaves the viewport where it was and tells the client why.
    future, moved = switch(vk)
    assert isinstance(future.exception(), RuntimeError) and moved == []
    assert opener.renderer_of(product) == "opengl"
    # Back on Isaac Lab's OVRTX, the world's default renderer.
    future, moved = switch(rtx)
    assert moved == [product] and opener.renderer_of(product) == "ovrtx" and product not in world.product_renderers


def test_render_share_must_be_a_fraction():
    from isaaclab_visualizers.isaac_sim.isaac_sim_visualizer import IsaacSimVisualizer

    from isaaclab.visualizers.visualizer_cfg import VisualizerCfg

    for share in (0.0, -0.5, 1.5):
        with pytest.raises(ValueError, match="max_render_share"):
            IsaacSimVisualizer(VisualizerCfg(backend=IsaacSimBackendCfg(max_render_share=share)))


def test_idle_render_share_spaces_frames_and_a_client_interaction_ends_the_gap(monkeypatch):
    from types import SimpleNamespace

    from isaaclab_visualizers.isaac_sim import isaac_sim_visualizer as module

    clock = [100.0]
    monkeypatch.setattr(module.time, "monotonic", lambda: clock[0])
    viewer = object.__new__(module.IsaacSimVisualizer)
    viewer.cfg = SimpleNamespace(window=SimpleNamespace(fps=30.0))
    viewer.backend_cfg = IsaacSimBackendCfg(max_render_share=0.25)
    viewer._next_render = viewer._next_fps_render = 0.0
    viewer._last_interaction = -np.inf
    pending = [False]
    viewer._opener = SimpleNamespace(has_user_commands=lambda: pending[0])
    frames = []

    def draw(now, cost=0.2):
        frames.append(now)
        clock[0] += cost  # the frame's render time

    viewer._draw_frame = draw
    viewer._render_frame()
    # A 0.2 s frame at a 25% share waits 0.6 s before the next one, not the 1/30 s of window.fps.
    assert frames == [100.0]
    assert viewer._next_render == pytest.approx(100.8)
    clock[0] = 100.5
    viewer._render_frame()
    assert len(frames) == 1
    # A client's camera move ends the gap early.
    pending[0] = True
    viewer._render_frame()
    assert frames[-1] == 100.5
    # One very slow frame (a shader compile) holds the next one back by a second at most.
    viewer._draw_frame = lambda now: draw(now, cost=10.0)
    pending[0] = False
    clock[0] = 102.0
    viewer._render_frame()
    assert viewer._next_render == pytest.approx(113.0)
