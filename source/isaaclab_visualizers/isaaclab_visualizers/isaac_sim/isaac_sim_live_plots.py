# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Live plots drawn into an image, which the Isaac Sim viewer offers as a viewport source.

The viewer client has no plotting pane, so the scalar histories that environments register (episode reward, manager
terms) are drawn into one RGBA image, a grid with one line chart per term, and streamed like a sensor's image.

Open points:

* The plots are only reachable through ``Viewport > Viewport from source``. A toolbar button that opens them, and
  ideally a plotting pane in the client (an Isaac Sim ask), would replace that.
* Reward and termination manager terms are not registered yet, only actions and observations.
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PLOTS_SOURCE = "isaaclab:plots"
"""Viewport source identifier of the plot image."""

MAX_CELLS = 16
"""Most charts drawn; an environment with more terms shows the first ones, scalar groups first."""

MAX_LINES = 8
"""Most components of one term drawn as lines; a term with more shows its first ones."""

_CELL_WIDTH = 330
_CELL_HEIGHT = 170
_ASPECT = 16 / 9
_BACKGROUND = (24, 26, 30, 255)
_CELL = (33, 36, 42, 255)
_GRID = (58, 62, 70, 255)
_TEXT = (214, 218, 224, 255)
_MUTED = (140, 146, 156, 255)
_PALETTE = (
    (102, 178, 255),
    (255, 170, 80),
    (120, 220, 140),
    (240, 110, 130),
    (190, 150, 255),
    (240, 220, 90),
)
"""Line colors; a term with several components cycles through them."""


class LivePlotImage:
    """Histories of scalar terms, drawn as a grid of line charts."""

    def __init__(self, history: int = 300) -> None:
        """Create an empty plot image.

        Args:
            history: Most samples kept per term.
        """
        self._history = history
        self._series: dict[str, list[deque]] = {}
        self._font = ImageFont.load_default(size=15)
        self._small = ImageFont.load_default(size=12)
        self.revision = 0
        """Counts the samples appended, so a caller can tell when the picture changed."""

    @property
    def empty(self) -> bool:
        """Whether no term has been recorded."""
        return not self._series

    def append(self, name: str, values) -> None:
        """Record one sample of a term.

        Args:
            name: Chart title, such as ``"Episode/reward"``.
            values: The term's components this step; a single value for a scalar.
        """
        lines = self._series.get(name)
        if lines is None:
            if len(self._series) >= MAX_CELLS:
                return
            lines = self._series[name] = [deque(maxlen=self._history) for _ in list(values)[:MAX_LINES]]
        for line, value in zip(lines, values):
            line.append(value)
        self.revision += 1

    def render(self) -> np.ndarray:
        """Draw the charts and return the image as a ``uint8`` array of shape ``[H, W, 4]``."""
        names = list(self._series)
        # a wide grid, so the image fits a viewport pane rather than a narrow strip
        columns = max(1, min(len(names), round(math.sqrt(len(names) * _ASPECT * _CELL_HEIGHT / _CELL_WIDTH))))
        rows = max(1, -(-len(names) // columns))
        width, height = columns * _CELL_WIDTH + 8, rows * _CELL_HEIGHT + 8
        image = Image.new("RGBA", (max(width, 480), height), _BACKGROUND)
        draw = ImageDraw.Draw(image)
        if not names:
            draw.text((16, 16), "No live plots: this environment registers none.", fill=_MUTED, font=self._font)
            return np.asarray(image)
        for index, name in enumerate(names):
            left = 8 + (index % columns) * _CELL_WIDTH
            top = 8 + (index // columns) * _CELL_HEIGHT
            self._chart(draw, name, self._series[name], (left, top, left + _CELL_WIDTH - 8, top + _CELL_HEIGHT - 8))
        return np.asarray(image)

    def _chart(self, draw: ImageDraw.ImageDraw, name: str, lines: list[deque], box: tuple[int, int, int, int]) -> None:
        left, top, right, bottom = box
        draw.rectangle(box, fill=_CELL)
        draw.text((left + 8, top + 5), name, fill=_TEXT, font=self._font)
        plot = (left + 8, top + 26, right - 8, bottom - 8)
        arrays = [np.fromiter(line, dtype=np.float32) for line in lines]
        finite = np.concatenate([a[np.isfinite(a)] for a in arrays]) if arrays else np.empty(0)
        if not len(finite):
            return
        low, high = float(finite.min()), float(finite.max())
        if high - low < 1e-9:
            low, high = low - 0.5, high + 0.5
        for y in (plot[1], (plot[1] + plot[3]) // 2, plot[3]):
            draw.line((plot[0], y, plot[2], y), fill=_GRID)
        draw.text(
            (right - 70, top + 5), f"{float(arrays[0][-1]) if len(arrays[0]) else 0.0:.3g}", fill=_TEXT, font=self._font
        )
        draw.text((plot[0] + 2, plot[1] - 1), f"{high:.3g}", fill=_MUTED, font=self._small)
        draw.text((plot[0] + 2, plot[3] - 13), f"{low:.3g}", fill=_MUTED, font=self._small)
        span = max(self._history - 1, 1)
        for number, values in enumerate(arrays):
            if len(values) < 2:
                continue
            x = plot[0] + (plot[2] - plot[0]) * (np.arange(len(values)) + (self._history - len(values))) / span
            y = plot[3] - (plot[3] - plot[1]) * (np.clip(values, low, high) - low) / (high - low)
            draw.line(list(zip(x.tolist(), y.tolist())), fill=_PALETTE[number % len(_PALETTE)], width=2)
