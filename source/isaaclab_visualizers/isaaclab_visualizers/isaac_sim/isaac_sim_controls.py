# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The Isaac Sim viewer's Controls tab: Isaac Lab's settings, described for the client and applied on the sim thread.

The client's Controls panel (``isaaclab-controls.js``) knows no Isaac Lab settings. It draws whatever
:meth:`ViewerControls.describe` lists, a sequence of sections of typed controls, and posts each edit back. The host
answers those requests on its own thread, so edits are queued and :meth:`ViewerControls.apply` runs them on Isaac
Lab's thread, between steps.

TODO(live plots): the Newton viewer draws its live plots in its panel. The Isaac Sim client offers no plotting widget,
so the plots are an image source (``Viewport > Viewport from source``) for now, and the Controls tab only says so.
"""

from __future__ import annotations

import copy
import threading
from collections.abc import Callable, Iterable
from typing import Any

from isaaclab.visualizers.camera_follower import CameraFollower

CONTROLS_ROUTE = "/isaaclab/controls"
"""Host route the Controls panel reads its controls from (GET) and posts its edits to (POST)."""

CONTROLS_PANEL = "isaaclab-controls"
"""Panel id of the Controls tab in the client."""

_NO_ASSET = "None (fixed in environment)"
_ROOT = "Root"

_BINDINGS = (
    ("Camera", ("Left drag: look around", "Middle drag: orbit", "Shift + middle drag: pan",
                "Ctrl + middle drag: dolly", "Scroll: dolly", "WASD while dragging: fly")),
    ("Objects", ("Left click: select", "Shift / Ctrl + left drag: select by region",
                 "Q / W / E: select / move / rotate tool")),
    ("Playback", ("Space: play / pause the simulation", "Toolbar screen button: pause / resume rendering")),
)  # fmt: skip


class _Tracking:
    """One tracking camera's follower, with the pose the task declared for it."""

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
    """The Controls tab of one Isaac Sim viewer.

    Args:
        num_envs: Number of environments of the scene.
        followers: Tracking camera followers by label.
        marker_groups: Visualization marker groups of the task, each with ``is_visible``/``set_visibility``; a live
            view, since tasks register their groups after the viewer starts.
        contacts: The contact overlay, with ``shown`` and ``toggle``, or ``None``.
        request_reset: Called to reset every environment on the next step.
        on_edit: Called after edits were applied, to redraw cameras that do not move on their own while paused.
    """

    def __init__(
        self,
        num_envs: int,
        followers: dict[str, CameraFollower],
        marker_groups: Iterable[Any],
        contacts: Any,
        request_reset: Callable[[], None],
        on_edit: Callable[[], None] = lambda: None,
    ):
        self._num_envs = num_envs
        self._tracking = [_Tracking(label, follower) for label, follower in followers.items()]
        self._marker_groups = marker_groups
        self._contacts = contacts
        self._request_reset = request_reset
        self._on_edit = on_edit
        self._pending: list[tuple[str, Any]] = []
        self._lock = threading.Lock()

    def describe(self) -> dict[str, Any]:
        """Return the controls and their current values: ``{"sections": [{"title", "controls": [...]}]}``.

        Each control has an ``id``, a ``type`` (``button``, ``bool``, ``int``, ``float``, ``float3``, ``select``,
        ``text``, ``note`` or ``error``), a ``label`` and, depending on the type, ``value``, ``min``/``max``/``step``,
        ``options`` and ``tip``.
        """
        sections = [self._simulation()]
        sections += [self._tracking_section(index, tracking) for index, tracking in enumerate(self._tracking)]
        sections.append(self._overlays())
        sections.append({
            "title": "Live Plots",
            "open": False,
            "controls": [{
                "type": "note",
                "label": "TODO: plots in this tab need a plotting widget in the Isaac Sim client. Meanwhile they"
                " open as an image through Viewport > Viewport from source > Live plots.",
            }],
        })  # fmt: skip
        sections.append(
            {
                "title": "Help",
                "open": False,
                "controls": [
                    {"type": "text", "label": title, "value": "\n".join(lines), "heading": True}
                    for title, lines in _BINDINGS
                ],
            }
        )
        return {"sections": sections}

    def submit(self, control: str, value: Any) -> None:
        """Queue the client's edit of ``control``; it applies on Isaac Lab's thread with :meth:`apply`."""
        with self._lock:
            self._pending.append((control, value))

    def apply(self) -> None:
        """Apply the queued edits. Isaac Lab calls this between steps."""
        with self._lock:
            pending, self._pending = self._pending, []
        if not pending:
            return
        for control, value in pending:
            self._apply(control, value)
        self._on_edit()

    def _simulation(self) -> dict[str, Any]:
        return {
            "title": "Simulation",
            "open": True,
            "controls": [
                {"type": "text", "label": "Environments", "value": str(self._num_envs)},
                {"id": "sim.reset", "type": "button", "label": "Reset Episode",
                 "tip": "Reset every environment on the next step"},
            ],
        }  # fmt: skip

    def _tracking_section(self, index: int, tracking: _Tracking) -> dict[str, Any]:
        cfg = tracking.follower.cfg
        asset, _, body = (cfg.track_path or "").partition("/")
        key = f"tracking.{index}"
        controls = [
            {"id": f"{key}.env", "type": "int", "label": "Environment", "value": tracking.follower.env,
             "min": 0, "max": self._num_envs - 1, "tip": "Environment the camera follows"},
            {"id": f"{key}.asset", "type": "select", "label": "Asset", "value": asset or _NO_ASSET,
             "options": [_NO_ASSET, *tracking.follower.asset_names()],
             "tip": "Scene asset the camera follows. None keeps it fixed relative to the environment"},
        ]  # fmt: skip
        if asset:
            controls.append({
                "id": f"{key}.body", "type": "select", "label": "Body", "value": body or _ROOT,
                "options": [_ROOT, *tracking.follower.body_names(asset)],
                "tip": "Body of the asset the camera follows. Root follows the asset itself",
            })  # fmt: skip
        controls += [
            {"id": f"{key}.eye", "type": "float3", "label": "Eye (m)", "value": list(cfg.eye),
             "tip": "Camera position, as an offset from the followed asset or the environment origin"},
            {"id": f"{key}.lookat", "type": "float3", "label": "Look At (m)", "value": list(cfg.lookat),
             "tip": "Point the camera looks at, as an offset from the followed asset or the environment origin"},
        ]  # fmt: skip
        if asset:
            controls.append({
                "id": f"{key}.follow_heading", "type": "bool", "label": "Follow Heading", "value": cfg.follow_heading,
                "tip": "Turn with the asset's heading, so the camera stays behind it and level",
            })  # fmt: skip
            if cfg.follow_heading:
                controls.append({
                    "id": f"{key}.smoothing", "type": "float", "label": "Smoothing (s)",
                    "value": cfg.heading_smoothing_time_constant, "min": 0.0, "max": 2.0, "step": 0.05,
                    "tip": "Heading filter time constant; larger values damp turns more but lag",
                })  # fmt: skip
        controls.append({"id": f"{key}.reset", "type": "button", "label": "Reset to Task Default",
                         "tip": "Restore what the task declared for this camera"})  # fmt: skip
        if tracking.error:
            controls.append({"type": "error", "label": tracking.error})
        return {"title": tracking.label, "open": True, "controls": controls}

    @property
    def _markers(self) -> list[Any]:
        return list(self._marker_groups)

    def _overlays(self) -> dict[str, Any]:
        controls = []
        markers = self._markers
        if self._contacts is not None:
            controls.append({"id": "overlay.contacts", "type": "bool", "label": "Show Contacts",
                             "value": self._contacts.shown,
                             "tip": "Contact force arrows of the scene's contact sensors"})  # fmt: skip
        if not markers:
            controls.append({"type": "note", "label": "This task registers no visualization markers"})
        for index, marker in enumerate(markers):
            name = marker.cfg.prim_path.rsplit("/", 1)[-1].replace("_", " ")
            controls.append({"id": f"marker.{index}", "type": "bool", "label": f"Show {name}",
                             "value": bool(marker.is_visible()), "tip": marker.cfg.prim_path})  # fmt: skip
        if len(markers) > 1:
            controls.append({"id": "marker.all", "type": "button", "label": "Show All Markers", "value": True})
            controls.append({"id": "marker.all", "type": "button", "label": "Hide All Markers", "value": False})
        return {"title": "Overlays", "open": True, "controls": controls}

    def _apply(self, control: str, value: Any) -> None:
        """Apply one edit; an edit of a control that no longer exists is dropped."""
        kind, _, rest = control.partition(".")
        if control == "sim.reset":
            self._request_reset()
        elif control == "overlay.contacts" and self._contacts is not None:
            if bool(value) != self._contacts.shown:
                self._contacts.toggle()
        elif kind == "marker":
            markers = self._markers
            groups = markers if rest == "all" else markers[int(rest) : int(rest) + 1]
            for marker in groups:
                marker.set_visibility(bool(value))
        elif kind == "tracking":
            index, _, field = rest.partition(".")
            if int(index) < len(self._tracking):
                self._apply_tracking(self._tracking[int(index)], field, value)

    def _apply_tracking(self, tracking: _Tracking, field: str, value: Any) -> None:
        follower, cfg = tracking.follower, tracking.follower.cfg
        asset = (cfg.track_path or "").partition("/")[0]
        if field == "env" and 0 <= int(value) < self._num_envs:
            follower.set_env(int(value))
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
