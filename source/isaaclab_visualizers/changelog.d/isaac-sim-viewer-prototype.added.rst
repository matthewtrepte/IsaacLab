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
  Live plots (episode metrics and manager terms) are drawn into an image offered as a ``Live Plots`` viewport source,
  and the rendering button sits under the play/pause button.
  Each viewport's camera dropdown lists the tracking and sensor cameras under ``Isaac Lab cameras``; choosing one
  opens that camera's tab in the viewport's own pane group.
  ``Controls`` and ``Live Plots`` tabs docked beside the Stage pane, registered through the viewer app's manifest,
  follow the Newton viewer's panel: simulation info, pause and reset buttons and the visible-environment count, model
  overlays (contacts with their length and width), visualization markers, and rendering options with the camera
  source, the tracking camera's and scene sensors' settings and the free camera's pose. Newton controls the viewer
  cannot do yet are shown disabled; the Live Plots tab is still to do. The camera dropdown offers only the Perspective
  view of the built-in views.
