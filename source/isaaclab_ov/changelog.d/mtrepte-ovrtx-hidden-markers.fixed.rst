* Fixed hidden visualization markers in :class:`~isaaclab_ov.renderers.OVRTXRenderer` still writing their poses every
  frame. Hiding a marker group now skips its pose writes, which made the Isaac Sim viewer train about 35% faster on
  Anymal-D with 2048 environments.
