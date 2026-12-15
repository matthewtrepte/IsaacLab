* Changed the Isaac Sim viewer to seal the stage once per frame. Commands from the client (camera moves, edits) are now
  drained after the render and sealed by the next one, so they show up one frame later.
