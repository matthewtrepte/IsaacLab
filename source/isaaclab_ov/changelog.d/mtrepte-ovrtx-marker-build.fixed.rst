* Fixed :class:`~isaaclab_ov.renderers.OVRTXRenderer` taking seconds to build visualization markers. The marker
  instances are now authored in one USD change block instead of one prim edit at a time, which cut the build of a
  2048-marker group from about 3.3 s to 1.2 s at startup.
