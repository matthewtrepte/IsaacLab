* Added a prototype ``isaac_sim`` visualizer backend (``--viz isaac-sim``,
  :class:`~isaaclab_visualizers.isaac_sim.IsaacSimBackendCfg`) that shows an Isaac Lab simulation in the Isaac Sim 7
  viewer application, with its stage tree, property and content panes and transport controls. The viewer shows Isaac
  Lab's own OVRTX scene: its cameras are scene cameras on a shared OVRTX renderer whose scene stage Isaac Lab
  creates through a USD context that the application host attaches to, so the host's panes read the stage Isaac Lab
  renders, and whose frames reach the host through a callback source. The host runs no scheduler; Isaac Lab drives
  every update. The perspective view is the host's free camera, and tracking cameras (which follow an asset or frame an
  environment, beside a free view that is added when only tracking cameras are declared) and other scene sensors are
  registered as viewport sources (``Viewport > Viewport from source``) that stream the sensors' images, tiled across
  environments, while a pane shows them.
  Clicking a prim selects and outlines it; the transform gizmo moves and rotates the Isaac Lab asset that owns it
  (an articulation or rigid object, per environment), also while paused.
  A toolbar button pauses and resumes rendering without pausing the simulation, and the viewer also runs in a browser
  (``IsaacSimBackendCfg.ui="browser"``), one client per declared viewer camera.
  A second toolbar button shows contact arrows from the scene's contact sensors as meshes in every viewport.
  The toolbar's first three buttons are the Newton viewer's Pause Simulation, Pause Rendering (right under the
  play/pause button) and Reset Episode (Stop).
  Each viewport's camera dropdown lists the Perspective Camera, the tracking cameras and the sensor cameras; choosing
  one opens that camera's tab in the viewport's own pane group. The first viewport is named ``Perspective Camera``, and
  the tracking cameras' tabs open behind it at start.
  The default layout is the Newton viewer's docked workspace: ``Controls`` and ``Live Plots`` tabs (registered through
  the viewer app's manifest) left of a full-height viewport, and the Stage (with Content as a tab behind it) above the
  Properties. The Controls tab follows the Newton viewer's sections: Simulation (physics and visible-environment
  count), Camera (settings of the camera whose viewport tab is in front, with Focal Length and, for the
  Perspective Camera, Camera Speed; every camera gets a tab at start),
  Debug Visuals (task markers, and contacts with their length and width), Recording (screenshot and video, with or
  without the HUD, with the Newton viewer's output settings, :class:`~isaaclab_visualizers.isaac_sim.IsaacSimRecordingCfg`),
  Selection API (a port of Newton's Selection API over Isaac Lab's articulations, for every physics backend) and Key
  Bindings. Scene sensors are labeled ``Sensor - <name>``. Newton controls the viewer cannot do yet are shown
  disabled; the Live Plots tab is a stub. The camera dropdown offers only the Perspective view of the built-in views,
  and no stage camera prims.
  The desktop window shows the Isaac Sim icon (``IsaacSimBackendCfg.window_icon``, else the icon of an installed
  Isaac Sim application), since the viewer app sets none.
  Each viewport's renderer menu switches between RTX (Isaac Lab's OVRTX, the default) and Isaac Sim's OpenGL and Vulkan
  renderers (``IsaacSimBackendCfg.isaac_sim_renderers``), without resetting the environments; an Isaac Sim renderer
  starts on the first switch to it. Those modes are much slower for now, since Isaac Sim's ``StageRenderer`` re-reads
  the whole stage every frame.
