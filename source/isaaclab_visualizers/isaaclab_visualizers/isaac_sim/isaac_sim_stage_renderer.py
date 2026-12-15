# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Isaac Sim renderers (OpenGL, Vulkan) that draw the viewer cameras from Isaac Lab's scene stage.

The viewer's RTX mode is Isaac Lab's own OVRTX renderer, which renders the viewer cameras like any scene camera. The
other modes are Isaac Sim ``StageRenderer`` instances on the same OVStage, created when a viewport first switches to
them. They render render products of their own that see the same cameras, so OVRTX's renders (picks still use it)
never overwrite their frames. Isaac Lab still owns the stage's ordinals: before each
render it writes its scene state and seals it, and after it moves its open ordinal past the ordinals the Isaac Sim
renderer sealed for its frame.
"""

from __future__ import annotations

import importlib.util
import logging
from typing import Any

import numpy as np
import warp as wp

logger = logging.getLogger(__name__)

STAGE_RENDERERS = {"opengl": "OpenGL", "vulkan": "Lit"}
"""Isaac Sim renderers a viewport can switch to, with the host's mode name of each."""

SCOPE = "IsaacLabViewerIsaacSim"
"""Root scope of the Isaac Sim renderers' render products."""


def available_stage_renderers() -> tuple[str, ...]:
    """Return the Isaac Sim renderers whose packages are installed."""
    return tuple(name for name in STAGE_RENDERERS if importlib.util.find_spec(f"isaacsim.rendering.{name}") is not None)


def render_products_usd(cameras: list[tuple[str, int, int]]) -> str:
    """Return a USD layer with one LDR color render product per ``(camera path, width, height)``.

    The camera relationships are authored too, but a USD reference drops targets outside the layer, so the caller
    writes them again on the stage.
    """
    blocks = []
    for index, (camera, width, height) in enumerate(cameras):
        blocks.append(f"""    def RenderProduct "Product_{index}"
    {{
        rel camera = [<{camera}>]
        rel orderedVars = [</{SCOPE}/Vars_{index}/LdrColor>]
        uniform int2 resolution = ({width}, {height})
    }}

    def "Vars_{index}"
    {{
        def RenderVar "LdrColor"
        {{
            uniform string sourceName = "LdrColor"
        }}
    }}""")
    body = "\n\n".join(blocks)
    return f'#usda 1.0\n(defaultPrim = "{SCOPE}")\n\ndef Scope "{SCOPE}"\n{{\n{body}\n}}\n'


class StageRenderers:
    """Isaac Sim renderers of the viewer cameras on Isaac Lab's scene stage, one per renderer name, created lazily.

    Constructing it authors the render products the Isaac Sim renderers draw, so call it before the host lists the
    stage's roots.

    Args:
        scene: Isaac Lab's OVRTX scene, which owns the stage and its open ordinal.
        context: The host's stage context over the same stage, to read rendered frames.
        cameras: Camera prim path and resolution of each viewer camera, keyed by the host's viewport product.
        update_scene: Writes Isaac Lab's latest scene state (transforms, geometry, markers) at the open ordinal.
    """

    def __init__(self, scene: Any, context: Any, cameras: dict[str, tuple[str, int, int]], update_scene: Any):
        import ovstage

        self._scene = scene
        self._context = context
        self._update_scene = update_scene
        self._renderers: dict[str, Any] = {}
        self._frames: dict[str, wp.array] = {}
        self._products = {
            product: (f"/{SCOPE}/Product_{index}", f"/{SCOPE}/Vars_{index}/LdrColor")
            for index, product in enumerate(cameras)
        }
        stage = scene.stage
        self._reference = ovstage.population.add_usd_reference_from_string(
            stage, render_products_usd(list(cameras.values())), f"/{SCOPE}"
        )
        ovstage.population.apply_usd_changes(stage, ordinal=scene.ordinal)
        for (path, _), (camera, _, _) in zip(self._products.values(), cameras.values()):
            with scene.query([path]) as query:
                stage.write_attribute(
                    query,
                    "camera",
                    ordinal=scene.ordinal,
                    tensors=np.array([scene.paths.intern_path(camera).raw_id], dtype=np.uint64),
                    is_array=True,
                    semantic=ovstage.AttributeSemantic.RELATIONSHIP_PATH_ID,
                ).wait()

    def ensure(self, name: str) -> None:
        """Create the Isaac Sim renderer ``name`` if it does not run yet.

        Raises:
            ValueError: ``name`` is not an Isaac Sim renderer the viewer offers.
            Exception: The renderer's own error when it cannot start on this stage.
        """
        if name in self._renderers:
            return
        if name not in STAGE_RENDERERS:
            raise ValueError(f"Unknown Isaac Sim renderer {name!r}; expected one of {sorted(STAGE_RENDERERS)}")
        import isaacsim.rendering.manager as manager

        config = manager.RendererConfig()
        if name == "opengl":
            from isaacsim.rendering import opengl

            config.provider_config = opengl.OpenGLConfig()
        else:
            from isaacsim.rendering import vulkan

            config.provider_config = vulkan.VulkanConfig()
        config.render_products = [path for path, _ in self._products.values()]
        # Isaac Sim's renderer only reads sealed data, so the writes since the last seal go first.
        self._scene.commit()
        self._renderers[name] = manager.StageRenderer(self._scene.usd_context.stage_id, config)
        self._resync()
        logger.info("[IsaacSimVisualizer] Started the Isaac Sim %s renderer for the viewer cameras.", name)

    def render(self, name: str, product: str, physics_step: int) -> wp.array:
        """Render the viewer cameras with ``name`` and return ``product``'s RGBA frame as a CPU array.

        Args:
            name: Isaac Sim renderer, already created with :meth:`ensure`.
            product: The host's viewport product.
            physics_step: Isaac Lab's physics step count, for the scene state update.
        """
        # TODO(Isaac Sim): StageRenderer activates its renderer with no input start, so every render re-reads the
        # whole stage (StageRenderer.cpp, owned_stage.cpp); only renderers inside an Isaac Sim run get incremental
        # updates. The re-read is worst on marker instancers: at 64 envs OpenGL takes ~2.1 s a frame with the task
        # markers and ~0.6 s without, for a ~15 ms draw. Once StageRenderer.render() can take an input window for an
        # external writer, these modes should cost about their draw time. The fix belongs in
        # isaacsim.rendering.manager, not here.
        from isaacsim.common.frames import frame_attribute
        from isaacsim.common.interfaces import Query

        self._update_scene(physics_step)
        self._scene.commit()
        self._renderers[name].render()
        self._resync()
        path, var = self._products[product]
        pixels = self._context.read(Query(var), frame_attribute(path))[1].numpy()[0]
        self._frames[product] = wp.array(np.ascontiguousarray(pixels), dtype=wp.uint8, device="cpu")
        return self._frames[product]

    def last(self, product: str) -> wp.array | None:
        """Return ``product``'s last frame from an Isaac Sim renderer, or ``None``."""
        return self._frames.get(product)

    def close(self) -> None:
        """Stop every Isaac Sim renderer and remove their render products."""
        import ovstage

        renderers, self._renderers = self._renderers, {}
        for name, renderer in renderers.items():
            try:
                renderer.close()
            except Exception:  # noqa: BLE001 - the others still need closing
                logger.exception("[IsaacSimVisualizer] The Isaac Sim %s renderer did not close cleanly.", name)
        self._frames.clear()
        if self._reference is not None:
            reference, self._reference = self._reference, None
            ovstage.population.remove_usd(self._scene.stage, reference)
            ovstage.population.apply_usd_changes(self._scene.stage, ordinal=self._scene.ordinal)

    def _resync(self) -> None:
        """Move Isaac Lab's open ordinal past the ordinals the Isaac Sim renderer sealed."""
        query = self._scene.stage.get_attribute_write_floor()
        try:
            floor = query.fetch()
        finally:
            query.release()
        if self._scene.ordinal <= floor:
            self._scene.ordinal = floor + 1
