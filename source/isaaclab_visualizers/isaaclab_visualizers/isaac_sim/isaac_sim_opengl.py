# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Isaac Sim's OpenGL renderer on Isaac Lab's scene stage, offered as a second view of the viewer camera.

The viewer renders with Isaac Lab's OVRTX renderer. Isaac Sim's own OpenGL renderer can read the same stage, so it is
offered as one more viewport source: a rasterized view of what the main viewport shows, which follows the same camera.
Isaac Lab runs no scheduler, so the renderer is a standalone ``isaacsim.rendering.manager.StageRenderer`` that renders
synchronously when the viewer asks for a frame, and only while a client shows the view.
"""

from __future__ import annotations

import importlib.util
from typing import Any

import numpy as np

OPENGL_SOURCE = "isaaclab:opengl"
"""Viewport source identifier of the OpenGL view."""

_SCOPE = "IsaacLabOpenGL"
_PRODUCT = f"/{_SCOPE}/Product"
_VARIABLE = f"/{_SCOPE}/Vars/LdrColor"


def opengl_available() -> bool:
    """Return whether Isaac Sim's OpenGL renderer (``isaacsim-rendering-opengl``) is installed."""
    try:
        return importlib.util.find_spec("isaacsim.rendering.opengl") is not None
    except ModuleNotFoundError:
        return False


class OpenGLView:
    """A RenderProduct on the scene stage that Isaac Sim's OpenGL renderer draws from one camera."""

    def __init__(self, scene: Any, context: Any, camera: str, resolution: tuple[int, int]) -> None:
        """Author the view's RenderProduct on the scene stage.

        The product is added the way Isaac Lab's OVRTX renderer adds its own: a USD reference applied at the scene's
        open ordinal, which Isaac Lab owns. Writing it through the host's context instead would move the write floor
        past Isaac Lab's next write.

        Args:
            scene: Isaac Lab's scene stage (an ``isaaclab_ov.stage.OvstageBackend``).
            context: The host's USD context attached to that stage, which reads the rendered image.
            camera: Prim path of the camera the product renders.
            resolution: Image width and height [px].
        """
        import ovstage

        width, height = resolution
        usd = f'''#usda 1.0
(defaultPrim = "{_SCOPE}")

def Scope "{_SCOPE}"
{{
    def RenderProduct "Product"
    {{
        rel camera = [<{camera}>]
        rel orderedVars = [<{_VARIABLE}>]
        uniform int2 resolution = ({width}, {height})
    }}

    def "Vars"
    {{
        def RenderVar "LdrColor"
        {{
            uniform string sourceName = "LdrColor"
        }}
    }}
}}
'''
        self._scene, self._context = scene, context
        self._reference = ovstage.population.add_usd_reference_from_string(scene.stage, usd, f"/{_SCOPE}")
        ovstage.population.apply_usd_changes(scene.stage, ordinal=scene.ordinal)
        # USD references drop external camera targets, so the relationship is authored in Fabric.
        with scene.query([_PRODUCT]) as query:
            scene.stage.write_attribute(
                query,
                "camera",
                ordinal=scene.ordinal,
                tensors=np.array([scene.paths.intern_path(camera).raw_id], dtype=np.uint64),
                is_array=True,
                semantic=ovstage.AttributeSemantic.RELATIONSHIP_PATH_ID,
            ).wait()
        self._renderer = None

    def render(self) -> np.ndarray:
        """Render the current stage and return the image.

        The renderer is created on the first call, so a view that no client opens costs nothing.

        Returns:
            The image as a ``uint8`` array of shape ``[H, W, 4]``.
        """
        from isaacsim.common.frames import frame_attribute

        if self._renderer is None:
            from isaacsim.rendering import manager, opengl

            config = manager.RendererConfig()
            config.render_products = [_PRODUCT]
            config.provider_config = opengl.OpenGLConfig()
            self._renderer = manager.StageRenderer(self._scene.usd_context.stage_id, config)
        self._renderer.render()
        _, image = self._context.read(_VARIABLE, frame_attribute(_PRODUCT))
        return image.numpy()[0]

    def close(self) -> None:
        """Release the renderer and remove the product from the stage."""
        import ovstage

        renderer, self._renderer = self._renderer, None
        if renderer is not None:
            renderer.close()
        ovstage.population.remove_usd(self._scene.stage, self._reference)
        ovstage.population.apply_usd_changes(self._scene.stage, ordinal=self._scene.ordinal)
