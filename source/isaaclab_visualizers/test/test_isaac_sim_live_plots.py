# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the live-plot image the Isaac Sim viewer offers as a viewport source."""

import numpy as np
from isaaclab_visualizers.isaac_sim.isaac_sim_live_plots import _CELL_HEIGHT, MAX_CELLS, LivePlotImage


def test_empty_plots_render_a_placeholder():
    image = LivePlotImage()
    assert image.empty
    pixels = image.render()
    assert pixels.dtype == np.uint8 and pixels.shape[-1] == 4 and pixels.shape[1] == 480


def test_height_follows_the_charts_and_lines_are_drawn():
    image = LivePlotImage(history=50)
    for step in range(60):
        image.append("reward/total", [np.sin(step / 5)])
        image.append("action/joints", [step, -step, 0.5 * step])
    pixels = image.render()
    assert pixels.shape[0] == 2 * _CELL_HEIGHT + 8  # two charts stack
    assert image.revision == 120
    # the line colors appear in the chart area
    assert (pixels[..., 0] == 102).any() and (pixels[..., 0] == 255).any()


def test_charts_are_capped():
    image = LivePlotImage()
    for index in range(MAX_CELLS + 5):
        image.append(f"term_{index}", [1.0])
    assert len(image._series) == MAX_CELLS
