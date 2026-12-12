# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The Isaac Sim viewer's Controls and Live Plots tabs, laid out like the Newton viewer's panel.

The client's panels (``isaaclab-controls.js``) know no Isaac Lab settings. Each draws whatever
:meth:`ViewerControls.describe` lists for its page, a sequence of sections of typed controls, and posts each edit back.
The host answers those requests on its own thread, so edits are queued and :meth:`ViewerControls.apply` runs them on
Isaac Lab's thread, between steps.

The Controls page mirrors the Newton viewer's sections, names and tooltips: Simulation, Model Overlays, Visualization
Markers, Rendering Options and Controls. A Newton control that this viewer cannot do yet is listed disabled, with the
reason as its tooltip, so the two panels stay alike.

TODO(live plots): the Live Plots page is a stub until the viewer client can draw plots.
"""

from __future__ import annotations

import copy
import math
import threading
import time
from collections.abc import Iterable
from typing import Any

from isaaclab.utils.images import display_channels, sensor_key_for_gt_type
from isaaclab.visualizers.base_visualizer import _VISUALIZER_MAX_TILES as MAX_TILED_ENVS
from isaaclab.visualizers.camera_follower import CameraFollower

CONTROLS_ROUTE = "/isaaclab/controls"
"""Host route the panels read their page from (GET, ``?page=``) and post their edits to (POST)."""

PAGES = {"isaaclab-controls": "Controls", "isaaclab-plots": "Live Plots"}
"""Client panel id and title of each page."""

PERSPECTIVE = "Perspective"
"""Camera Source label of the viewer's free camera."""

_NOT_YET = "Not available in the Isaac Sim viewer yet"
_PLOTS_TODO = "TODO: live plots of the task's rewards and manager terms, as in the Newton viewer."
_NO_ASSET = "None (fixed in environment)"
_ROOT = "Root"
_PHYSICS_NAMES = {"physx": "PhysX", "ovphysx": "OVPhysX", "newton": "Newton MJWarp"}
_CHANNEL_LABELS = {"rgb": "RGB", "depth": "Depth", "normals": "Normals", "segmentation": "Segmentation"}

_BINDINGS = (
    (
        "Camera",
        (
            "Left Click - Look around",
            "WASD - Move while looking around",
            "Middle Click - Orbit",
            "Alt + Left Click - Orbit",
            "Shift + Middle Click - Pan",
            "Ctrl + Middle Click - Dolly",
            "Scroll - Dolly",
        ),
    ),
    (
        "Objects",
        (
            "Left Click - Select",
            "Shift / Ctrl + Left Drag - Select by region",
            "Q / W / E - Select / move / rotate tool",
        ),
    ),
    ("Playback", ("Space - Pause / resume the simulation", "Toolbar screen button - Pause / resume rendering")),
)
"""The Newton viewer's ``Controls`` help, with this viewer's bindings."""


class _Tracking:
    """One tracking camera's follower, with what the task declared for it."""

    def __init__(self, label: str, follower: CameraFollower):
        self.label = label
        self.follower = follower
        self.default = copy.copy(follower.cfg)
        self.default_env = follower.env
        self.error = ""

    def set_path(self, track_path: str | None) -> None:
        """Follow ``track_path``, keeping an unknown asset or an ambiguous body as an error to show."""
        try:
            self.follower.set_track_path(track_path)
            self.error = ""
        except ValueError as exc:
            self.error = str(exc)

    def reset(self) -> None:
        """Restore what the task declared."""
        cfg, default = self.follower.cfg, self.default
        cfg.eye, cfg.lookat = default.eye, default.lookat
        cfg.follow_heading = default.follow_heading
        cfg.heading_smoothing_time_constant = default.heading_smoothing_time_constant
        self.follower.set_env(self.default_env)
        self.set_path(default.track_path)


class ViewerControls:
    """The Controls and Live Plots pages of one Isaac Sim viewer.

    Args:
        viewer: The visualizer. It provides ``simulation_paused``, ``set_simulation_paused``, ``is_rendering_paused``,
            ``set_rendering_paused``, ``request_reset``, ``show_envs`` (environment ids, or ``None`` for all),
            ``camera_info`` (the free camera's position, pitch, yaw and vertical FOV, or ``None``; called on Isaac
            Lab's thread only) and
            ``invalidate_source`` (redraw a sensor source after its view changed).
        num_envs: Number of environments of the scene.
        physics: Name of the physics backend.
        gravity: Gravity vector of the simulation.
        followers: Tracking camera followers by source id and label.
        sensors: Scene sensor image views by source id and label.
        marker_groups: Visualization marker groups, each with ``is_visible``/``set_visibility``; a live view, since
            tasks register their groups after the viewer starts.
        contacts: The contact overlay (``shown``, ``toggle``, ``length_scale``, ``width_scale``), or ``None``.
    """

    def __init__(
        self,
        viewer: Any,
        num_envs: int,
        physics: str | None,
        gravity: Iterable[float],
        followers: dict[str, tuple[str, CameraFollower]],
        sensors: dict[str, tuple[str, Any]],
        marker_groups: Iterable[Any],
        contacts: Any,
    ):
        self._viewer = viewer
        self._num_envs = num_envs
        self._physics = _PHYSICS_NAMES.get(physics or "", physics or "Unknown")
        self._gravity = tuple(float(g) for g in gravity)
        self._tracking = {source: _Tracking(label, follower) for source, (label, follower) in followers.items()}
        self._sensors = dict(sensors)
        self._marker_groups = marker_groups
        self._contacts = contacts
        self.camera_source: str | None = None
        """Source id of the camera whose settings the Rendering Options show; ``None`` for the Perspective."""
        self._visible_env_count: int | None = None
        self._track_env_only = False
        self._pending: list[tuple[str, Any]] = []
        self._lock = threading.Lock()
        self._camera_info: tuple | None = None
        """The free camera's pose and FOV, read on Isaac Lab's thread: reading the camera samples it, which writes the
        stage, so the host's thread must not."""
        self._camera_info_wanted = False
        self._next_camera_info = 0.0

    # Pages.

    def describe(self, page: str = "isaaclab-controls") -> dict[str, Any]:
        """Return one page's sections and their controls' current values.

        A page is ``{"sections": [{"title", "open", "controls": [...]}]}``; a section without a title is drawn without
        a header. Each control has a ``type`` (``text``, ``info``, ``note``, ``warning``, ``error``, ``heading``,
        ``help``, ``button``, ``bool``, ``int``, ``slider``, ``vector`` or ``select``), a ``label`` and, depending
        on the type, an ``id``, ``value``, ``min``/``max``/``step``/``unit``, ``options``, ``sources``, ``disabled`` and
        ``tip``.
        """
        if page == "isaaclab-plots":
            return {
                "sections": [
                    {
                        "title": "",
                        "open": True,
                        "controls": [
                            {
                                "type": "note",
                                "label": _PLOTS_TODO,
                            }
                        ],
                    }
                ]
            }
        return {
            "sections": [
                self._simulation(),
                self._model_overlays(),
                self._visualization_markers(),
                self._rendering_options(),
                {
                    "title": "Controls",
                    "open": False,
                    "controls": [{"type": "help", "label": title, "value": list(lines)} for title, lines in _BINDINGS],
                },
            ]
        }

    def submit(self, control: str, value: Any) -> None:
        """Queue the client's edit of ``control``; it applies on Isaac Lab's thread with :meth:`apply`."""
        with self._lock:
            self._pending.append((control, value))

    def apply(self) -> None:
        """Apply the queued edits and refresh what the pages read from the scene. Isaac Lab calls this between steps."""
        with self._lock:
            pending, self._pending = self._pending, []
        for control, value in pending:
            self._apply(control, value)
        now = time.monotonic()
        if self._camera_info_wanted and now >= self._next_camera_info:
            # a few times a second, and only while a page shows the free camera
            self._camera_info_wanted = False
            self._next_camera_info = now + 0.25
            self._camera_info = self._viewer.camera_info()

    # Sections, in the Newton viewer's order.

    def _simulation(self) -> dict[str, Any]:
        gx, gy, gz = self._gravity
        paused, rendering_paused = self._viewer.simulation_paused, self._viewer.is_rendering_paused()
        controls = [
            {"type": "text", "label": f"Physics: {self._physics}"},
            {"type": "text", "label": "Up Axis: Z"},
            {"type": "text", "label": f"Gravity: ({gx:.2f}, {gy:.2f}, {gz:.2f})"},
            {
                "id": "sim.pause",
                "type": "button",
                "value": not paused,
                "label": "Resume Simulation" if paused else "Pause Simulation",
                "tip": "Stop or resume stepping the simulation. The window keeps updating",
            },
            {
                "id": "sim.render",
                "type": "button",
                "value": not rendering_paused,
                "label": "Resume Rendering" if rendering_paused else "Pause Rendering",
                "tip": "Freeze or resume the viewport images. The simulation keeps running",
            },
            {
                "id": "sim.reset",
                "type": "button",
                "label": "Reset Episode",
                "tip": "Reset every environment on the next step",
            },
        ]
        if self._num_envs > 1:
            following = self._tracking_env_only
            controls.append({"type": "text", "label": "Visible Envs"})
            controls.append(
                {
                    "id": "sim.visible_envs",
                    "type": "slider",
                    "label": "",
                    "value": self.visible_env_count,
                    "min": 1,
                    "max": self._num_envs,
                    "step": 1,
                    "disabled": following,
                    "tip": "Number of environments drawn in the viewer; simulation is unaffected",
                }
            )
            if following:
                controls.append({"type": "info", "label": "Showing only the tracking camera's env"})
            controls.append({"type": "note", "label": "Note: this also changes the scene's sensor cameras."})
        return {"title": "Simulation", "open": True, "controls": controls}

    def _model_overlays(self) -> dict[str, Any]:
        def unavailable(label: str) -> dict[str, Any]:
            return {"id": "", "type": "bool", "label": label, "value": False, "disabled": True, "tip": _NOT_YET}

        controls = [unavailable("Show Joints")]
        contacts = self._contacts
        controls.append(
            {
                "id": "overlay.contacts",
                "type": "bool",
                "label": "Show Contacts",
                "value": bool(contacts and contacts.shown),
                "disabled": contacts is None,
                "tip": "Draw contacts as arrows" if contacts else "No contact sensors in this environment",
            }
        )
        if contacts is not None and contacts.shown:
            controls += [
                {
                    "id": "overlay.contact_length",
                    "type": "slider",
                    "label": "Contact Length",
                    "value": contacts.length_scale,
                    "min": 0.25,
                    "max": 5.0,
                    "step": 0.05,
                    "tip": "Length of the contact arrows",
                },
                {
                    "id": "overlay.contact_width",
                    "type": "slider",
                    "label": "Contact Width",
                    "value": contacts.width_scale,
                    "min": 0.25,
                    "max": 5.0,
                    "step": 0.05,
                    "tip": "Width of the contact arrows",
                },
            ]
        for label in ("Show Lidar Hits", "Show Springs", "Show Center of Mass", "Show Inertia Boxes"):
            controls.append(unavailable(label))
        return {"title": "Model Overlays", "open": False, "controls": controls}

    def _visualization_markers(self) -> dict[str, Any]:
        markers = list(self._marker_groups)
        controls: list[dict[str, Any]] = [
            {"type": "note", "label": "Note: markers also show in the scene's sensor cameras."}
        ]
        if not markers:
            controls.append(
                {
                    "type": "info",
                    "label": "This task registers no visualization markers",
                    "tip": "Markers such as velocity-command arrows appear when a task enables debug visualization",
                }
            )
        for index, marker in enumerate(markers):
            name = marker.cfg.prim_path.rsplit("/", 1)[-1].replace("_", " ")
            controls.append(
                {
                    "id": f"marker.{index}",
                    "type": "bool",
                    "label": f"Show {name}",
                    "value": bool(marker.is_visible()),
                    "tip": marker.cfg.prim_path,
                }
            )
        if len(markers) > 1:
            controls.append(
                {
                    "id": "marker.all",
                    "type": "button",
                    "label": "Show All",
                    "value": True,
                    "tip": "Show every marker group",
                }
            )
            controls.append(
                {
                    "id": "marker.all",
                    "type": "button",
                    "label": "Hide All",
                    "value": False,
                    "tip": "Hide every marker group",
                    "inline": True,
                }
            )
        return {"title": "Visualization Markers", "open": False, "controls": controls}

    def _rendering_options(self) -> dict[str, Any]:
        controls: list[dict[str, Any]] = [
            {
                "type": "text",
                "label": "Renderer: RTX",
                "tip": "OVRTX path-traced rendering of the scene, through Isaac Lab's renderer",
            },
            {
                "type": "heading",
                "label": "Lighting & Appearance",
                "disabled": True,
                "tip": "Not available for this renderer yet: its scene stage is shared with the Isaac Sim host",
            },
            {
                "id": "",
                "type": "slider",
                "label": "Focal Length",
                "value": None,
                "min": 5,
                "max": 64,
                "unit": "mm",
                "disabled": True,
                "tip": _NOT_YET,
            },
        ]
        labels = {PERSPECTIVE: None}
        labels |= {tracking.label: source for source, tracking in self._tracking.items()}
        labels |= {label: source for source, (label, _view) in self._sensors.items()}
        current = next(label for label, source in labels.items() if source == self.camera_source)
        controls.append(
            {
                "id": "render.camera_source",
                "type": "select",
                "label": "Camera Source",
                "value": current,
                "options": list(labels),
                "sources": {k: v for k, v in labels.items() if v},
                "tip": "Camera whose settings show below; choosing a camera also opens its viewport tab",
            }
        )
        if self.camera_source in self._tracking:
            controls += self._tracking_controls(self.camera_source, self._tracking[self.camera_source])
        elif self.camera_source in self._sensors:
            controls += self._sensor_controls(self.camera_source, self._sensors[self.camera_source][1])
        else:
            self._camera_info_wanted = True
            info = self._camera_info
            if info is not None:
                (x, y, z), pitch, yaw, fov = info
                controls += [
                    {
                        "type": "info",
                        "label": f"Position: ({x:.2f}, {y:.2f}, {z:.2f})",
                        "tip": "World position of the camera [m]",
                    },
                    {
                        "type": "info",
                        "label": f"Rotation: (pitch {pitch:.1f}, yaw {yaw:.1f}) deg",
                        "tip": "Look direction: pitch up or down, yaw around the vertical axis",
                    },
                    {"type": "info", "label": f"FOV: {fov:.1f} deg", "tip": "Vertical field of view"},
                ]
        return {"title": "Rendering Options", "open": True, "controls": controls}

    def _tracking_controls(self, source: str, tracking: _Tracking) -> list[dict[str, Any]]:
        cfg = tracking.follower.cfg
        asset, _, body = (cfg.track_path or "").partition("/")
        key = f"tracking.{source}"
        controls = [
            {"type": "heading", "label": "Tracking Camera"},
            {
                "id": f"{key}.env",
                "type": "int",
                "label": "Environment",
                "value": tracking.follower.env,
                "min": 0,
                "max": self._num_envs - 1,
                "tip": "Environment the camera follows",
            },
            {
                "id": f"{key}.asset",
                "type": "select",
                "label": "Asset",
                "value": asset or _NO_ASSET,
                "options": [_NO_ASSET, *tracking.follower.asset_names()],
                "tip": "Scene asset the camera follows. None keeps it fixed relative to the environment",
            },
        ]
        if asset:
            controls.append(
                {
                    "id": f"{key}.body",
                    "type": "select",
                    "label": "Body",
                    "value": body or _ROOT,
                    "options": [_ROOT, *tracking.follower.body_names(asset)],
                    "tip": "Body of the asset the camera follows. Root follows the asset itself",
                }
            )
        controls += [
            {
                "id": "tracking.env_only",
                "type": "bool",
                "label": "Show Only This Env",
                "value": self._track_env_only,
                "tip": "Draw only the camera's environment, following it when the environment changes",
            },
            {
                "id": f"{key}.eye",
                "type": "vector",
                "label": "Eye (m)",
                "value": list(cfg.eye),
                "tip": "Camera position, as an offset from the followed asset or the environment origin",
            },
            {
                "id": f"{key}.lookat",
                "type": "vector",
                "label": "Look At (m)",
                "value": list(cfg.lookat),
                "tip": "Point the camera looks at, as an offset from the followed asset or the environment origin",
            },
        ]
        if asset:
            controls.append(
                {
                    "id": f"{key}.follow_heading",
                    "type": "bool",
                    "label": "Follow Heading",
                    "value": cfg.follow_heading,
                    "tip": "Turn with the asset's heading, so the camera stays behind it and level",
                }
            )
            if cfg.follow_heading:
                controls.append(
                    {
                        "id": f"{key}.smoothing",
                        "type": "slider",
                        "label": "Smoothing",
                        "value": cfg.heading_smoothing_time_constant,
                        "min": 0.0,
                        "max": 2.0,
                        "step": 0.01,
                        "unit": "s",
                        "tip": "Heading filter time constant; larger values damp turns more but lag",
                    }
                )
        controls.append(
            {
                "id": f"{key}.reset",
                "type": "button",
                "label": "Reset to Task Default",
                "tip": "Restore what the task declared for this camera",
            }
        )
        if tracking.error:
            controls.append({"type": "error", "label": tracking.error})
        return controls

    def _sensor_controls(self, source: str, view: Any) -> list[dict[str, Any]]:
        key = f"sensor.{source}"
        camera = view.camera
        controls: list[dict[str, Any]] = [{"type": "heading", "label": "Camera Sensor"}]
        options = self._channel_options(view)
        if options:
            current = tuple(view.cfg.channels)
            labels = [label for label, channels in options]
            value = next((label for label, channels in options if channels == current), None)
            if value is None:
                labels.append(value := "Custom")
            controls.append(
                {
                    "id": f"{key}.channel",
                    "type": "select",
                    "label": "Channel",
                    "value": value,
                    "options": labels,
                    "tip": "Which output of the sensor is shown: its color image, depth, normals, or segmentation",
                }
            )
            if "depth" in view.cfg.channels:
                controls.append(
                    {
                        "id": f"{key}.depth_range",
                        "type": "vector",
                        "label": "Depth Range (m)",
                        "value": list(view.cfg.depth_range),
                        "tip": "Distances mapped to the ends of the depth color scale",
                    }
                )
        count = getattr(camera, "num_instances", 1)
        if count > 1:
            limit = min(count, MAX_TILED_ENVS)
            shown = len(view.cfg.envs)
            controls.append(
                {
                    "id": f"{key}.tiles",
                    "type": "int",
                    "label": "Tiled Envs",
                    "value": shown,
                    "min": 1,
                    "max": limit,
                    "tip": "How many environments are shown side by side, from"
                    f" environment 0 (up to {limit}). 1 shows one.",
                }
            )
            controls.append(
                {
                    "id": f"{key}.env",
                    "type": "int",
                    "label": "Environment",
                    "value": view.cfg.envs[0] if view.cfg.envs else 0,
                    "min": 0,
                    "max": count - 1,
                    "disabled": shown > 1,
                    "tip": "Environment whose camera is shown when Tiled Envs is 1",
                }
            )
        return controls

    @staticmethod
    def _channel_options(view: Any) -> list[tuple[str, tuple[str, ...]]]:
        """The sensor's display channels by label, as the Newton viewer offers them."""
        data_types = view.camera.cfg.data_types
        available = display_channels(data_types)
        options = []
        for channel in available:
            key = sensor_key_for_gt_type(channel, frozenset(data_types))
            label = key if channel == "rgb" and key not in ("rgb", "rgba") else _CHANNEL_LABELS[channel]
            options.append((label, (channel,)))
        if len(available) > 1:
            options.append(("All", tuple(available)))
        return options

    # Visible environments.

    @property
    def _tracking_env_only(self) -> bool:
        return self._track_env_only and self.camera_source in self._tracking

    @property
    def visible_env_count(self) -> int:
        """Number of environments shown."""
        if self._tracking_env_only:
            return 1
        return self._visible_env_count if self._visible_env_count is not None else self._num_envs

    def _apply_visible_envs(self) -> None:
        if self._tracking_env_only:
            ids = [self._tracking[self.camera_source].follower.env]
        elif self._visible_env_count is not None and self._visible_env_count < self._num_envs:
            ids = list(range(self._visible_env_count))
            tracking = self._tracking.get(self.camera_source)
            if tracking is not None and tracking.follower.env not in ids:
                # the Tracking Camera's own environment is always drawn: it takes the place of the last one counted
                ids = sorted([*ids[:-1], tracking.follower.env])
        else:
            ids = None
        self._viewer.show_envs(ids)

    # Edits.

    def _apply(self, control: str, value: Any) -> None:
        """Apply one edit; an edit of a control that no longer exists is dropped."""
        kind, _, rest = control.partition(".")
        viewer, contacts = self._viewer, self._contacts
        if control == "sim.pause":
            viewer.set_simulation_paused(bool(value))
        elif control == "sim.render":
            viewer.set_rendering_paused(bool(value))
        elif control == "sim.reset":
            viewer.request_reset()
        elif control == "sim.visible_envs":
            self._visible_env_count = max(1, min(int(value), self._num_envs))
            self._apply_visible_envs()
        elif control == "overlay.contacts" and contacts is not None:
            if bool(value) != contacts.shown:
                contacts.toggle()
        elif control == "overlay.contact_length" and contacts is not None:
            contacts.length_scale = min(max(float(value), 0.25), 5.0)
        elif control == "overlay.contact_width" and contacts is not None:
            contacts.width_scale = min(max(float(value), 0.25), 5.0)
        elif kind == "marker":
            markers = list(self._marker_groups)
            for marker in markers if rest == "all" else markers[int(rest) : int(rest) + 1]:
                marker.set_visibility(bool(value))
        elif control == "render.camera_source":
            self.camera_source = None if value == PERSPECTIVE else self._source_for(str(value))
            self._apply_visible_envs()
        elif control == "tracking.env_only":
            self._track_env_only = bool(value)
            self._apply_visible_envs()
        elif kind == "tracking":
            source, _, field = rest.rpartition(".")
            if source in self._tracking:
                self._apply_tracking(self._tracking[source], field, value)
                viewer.invalidate_source(source)
        elif kind == "sensor":
            source, _, field = rest.rpartition(".")
            if source in self._sensors:
                self._apply_sensor(self._sensors[source][1], field, value)
                viewer.invalidate_source(source)

    def _source_for(self, label: str) -> str | None:
        for source, tracking in self._tracking.items():
            if tracking.label == label:
                return source
        return next((source for source, (name, _view) in self._sensors.items() if name == label), None)

    def _apply_tracking(self, tracking: _Tracking, field: str, value: Any) -> None:
        follower, cfg = tracking.follower, tracking.follower.cfg
        asset = (cfg.track_path or "").partition("/")[0]
        if field == "env" and 0 <= int(value) < self._num_envs:
            follower.set_env(int(value))
            self._apply_visible_envs()  # a camera that shows only its environment follows it
        elif field == "asset":
            tracking.set_path(None if value == _NO_ASSET else str(value))
        elif field == "body" and asset:
            tracking.set_path(asset if value == _ROOT else f"{asset}/{value}")
        elif field in ("eye", "lookat") and len(value) == 3:
            setattr(cfg, field, tuple(float(v) for v in value))
        elif field == "follow_heading":
            cfg.follow_heading = bool(value)
        elif field == "smoothing":
            cfg.heading_smoothing_time_constant = min(max(float(value), 0.0), 2.0)
        elif field == "reset":
            tracking.reset()
            self._apply_visible_envs()

    def _apply_sensor(self, view: Any, field: str, value: Any) -> None:
        cfg = view.cfg
        count = getattr(view.camera, "num_instances", 1)
        if field == "channel":
            channels = dict(self._channel_options(view)).get(str(value))
            if channels is not None:
                cfg.channels = channels
        elif field == "depth_range" and len(value) == 2 and 0.0 <= float(value[0]) < float(value[1]):
            cfg.depth_range = (float(value[0]), float(value[1]))
        elif field == "tiles":
            tiles = max(1, min(int(value), count, MAX_TILED_ENVS))
            cfg.envs = tuple(range(tiles)) if tiles > 1 else (cfg.envs[0] if len(cfg.envs) == 1 else 0,)
        elif field == "env" and len(cfg.envs) == 1 and 0 <= int(value) < count:
            cfg.envs = (int(value),)


def camera_info(position: Any, forward: Any, vertical_fov: float) -> tuple:
    """Return the Newton viewer's camera readout: position, pitch and yaw [deg] of ``forward``, and the FOV [deg]."""
    fx, fy, fz = (float(v) for v in forward)
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, fz))))
    yaw = math.degrees(math.atan2(fy, fx))
    return tuple(float(v) for v in position), pitch, yaw, vertical_fov
