* Added :attr:`~isaaclab_ov.renderers.OVRTXRendererCfg.usd_context` and
  :attr:`~isaaclab_ov.stage.OvstageBackendCfg.usd_context`, which create the OVStage that an OVRTX renderer's scene is
  populated into through an Isaac Sim USD context that Isaac Lab owns. An application such as a viewer attaches its own
  context to the stage with ``attach(usd_context.stage_id)`` and reads it through its panes.
* Added :meth:`~isaaclab_ov.renderers.OVRTXRenderer.request_pick` and
  :meth:`~isaaclab_ov.renderers.OVRTXRenderer.set_selection_outline`: viewport picking of a camera's next render and a
  selection outline in every render product.
