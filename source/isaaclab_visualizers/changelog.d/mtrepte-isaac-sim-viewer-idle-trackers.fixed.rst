* Fixed the Isaac Sim viewer rendering the tracking cameras of hidden panes every frame. A hidden tracking camera is now
  left out of the renderer's steps until its pane is shown, which cut the viewer's frame time by about a third on
  Anymal-D with 256 environments.
