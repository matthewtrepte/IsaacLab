# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for the Isaac Sim 7 viewer visualizer."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar, Literal

from isaaclab_ov.renderers import OVRTXRendererCfg

from isaaclab.utils import configclass
from isaaclab.visualizers.visualizer_cfg import VisualizerBackendCfg

if TYPE_CHECKING:
    from .isaac_sim_visualizer import IsaacSimVisualizer


@configclass
class IsaacSimRecordingCfg:
    """Output settings of the Recording section in the Isaac Sim viewer's Controls tab, as in the Newton viewer.

    Every output lands in ``<output_dir>/<kind>/``, where ``kind`` is ``video`` or ``screenshot``. The Controls tab
    edits a copy of these values while the viewer is open.
    """

    output_dir: str = "recording"
    """Root folder of all recordings. A relative path resolves against the repository in a source checkout, else the
    working directory."""

    filename_prefix: str = "isaac_sim"
    """Start of every recording's file name."""

    auto_increment: bool = True
    """Append a counter (``_0001``, ``_0002``, ...) so a new recording never overwrites an earlier one."""

    timestamp: bool = False
    """Append the start date and time (``YYYYmmdd-HHMMSS``) to the file name."""

    video_fps: int | None = None
    """Frame rate of a video without the HUD [Hz]. ``None`` uses the window's update rate (``window.fps``)."""


@configclass
class IsaacSimBackendCfg(VisualizerBackendCfg):
    """Configuration for the Isaac Sim 7 viewer attached to an Isaac Lab simulation.

    Isaac Lab keeps its own physics and loop. The viewer shows Isaac Lab's own OVRTX scene: launch preparation declares
    the viewer's perspective cameras as ordinary scene cameras on :attr:`renderer_cfg`, whose scene stage the Isaac Sim
    7 host attaches to, so its stage tree and property panes read it. Isaac Lab creates and populates that stage and
    owns its ordinals; the host runs no scheduler. The shared
    :class:`~isaaclab.visualizers.visualizer_cfg.VisualizerCfg` supplies the viewport size (``window.size``), the frame
    rate (``window.fps``) and ``headless``, which serves the viewer without a client.
    """

    class_type: type[IsaacSimVisualizer] | str = "{DIR}.isaac_sim_visualizer:IsaacSimVisualizer"
    """Visualizer implementation class."""

    visualizer_type: str = "isaac_sim"
    """Type identifier for the Isaac Sim 7 viewer."""

    launcher_type: ClassVar[str] = "isaaclab_ov.app:OvrtxLauncher"
    """Registers the OVRTX runtime before the stage is created."""

    renderer_cfg: OVRTXRendererCfg = OVRTXRendererCfg(usd_context=True)
    """Renderer of the viewer's cameras. Its USD context lets the host's panes attach to Isaac Lab's scene stage.

    Scene cameras with the same configuration share the instance and its stage.
    """

    isaac_sim_renderers: list[Literal["opengl", "vulkan"]] = ["opengl", "vulkan"]
    """Isaac Sim renderers each viewer viewport can switch to from its renderer menu, besides RTX.

    RTX is always :attr:`renderer_cfg` (Isaac Lab's OVRTX), the default and fastest mode; Isaac Sim's own OVRTX cannot
    attach to the same stage. The listed renderers start on a viewport's first switch to them and are left out when
    their ``isaacsim.rendering`` package is not installed. An empty list hides the menu.
    """

    max_render_share: float | None = None
    """Largest share of wall time the viewer's frames may take while no client interacts with it, in ``(0, 1]``.

    A frame renders, seals the stage and waits for the image, which the simulation loop waits on. When a frame takes
    longer than ``window.fps`` allows, the viewer renders on every environment step and dominates the step time. With a
    share, the next frame waits until the last one took at most this share of the time since it started, so training
    keeps at least ``1 - share`` of its speed. While a client moves the camera or edits the scene (and for
    :attr:`interaction_hold` seconds after), frames follow ``window.fps`` alone. ``None`` uses ``window.fps`` alone.
    """

    interaction_hold: float = 1.0
    """Time after the last client command that the viewer keeps rendering at ``window.fps`` [s]."""

    render_settings: dict[str, Any] = dict()
    """RTX attributes to author on the viewer cameras' render products, as ``{name: (usd_type_name, value)}``."""

    camera_controls: Literal["newton", "isaac_sim"] = "newton"
    """Viewport camera bindings.

    ``"newton"`` matches Isaac Lab's Newton viewer: left-drag looks, middle-drag orbits, Shift+middle-drag pans and
    Ctrl+middle-drag dollies; a left click still selects. ``"isaac_sim"`` keeps the client's Kit-style bindings:
    Alt+left-drag orbits, middle-drag pans and right-drag looks. See :mod:`.isaac_sim_camera_controls`.
    """

    ui: Literal["desktop", "browser"] = "desktop"
    """Where the viewer is presented: the Electron window attached to the host, or a logged browser URL."""

    presentation: Literal["gpu", "http"] = "http"
    """How the desktop client receives frames. ``"http"`` sends encoded CPU images; ``"gpu"`` streams the viewer
    cameras' CUDA images through the callback source without a host copy."""

    tracking_cameras: dict[str, Any] = {}
    """Tracking cameras by the prim path of the scene camera that renders each, which launch preparation fills in.

    The viewer moves each of these cameras to its :class:`~isaaclab.visualizers.camera_follower.CameraFollower` pose
    every frame, and offers it as a viewport source beside the free perspective view."""

    port: int = 0
    """Port of the host's HTTP service; zero picks a free one."""

    recording: IsaacSimRecordingCfg = IsaacSimRecordingCfg()
    """Output settings of the Controls tab's Recording section."""

    window_icon: str | None = None
    """PNG for the desktop window's icon. ``None`` uses the Isaac Sim icon of an installed Isaac Sim application, if
    one is found; the viewer app ships none of its own."""

    app_client_root: str | None = None
    """Directory with the built ``sim_viewer`` application client: ``renderer/`` (``index.js``,
    ``manifest.js``) and, for ``ui="desktop"``, ``main.cjs``.

    The renderer supplies the stage, property and content panes. ``None`` uses the
    ``ISAACLAB_ISAAC_SIM_APP_CLIENT_ROOT`` environment variable, or serves only the shared shell when it is unset.
    """
