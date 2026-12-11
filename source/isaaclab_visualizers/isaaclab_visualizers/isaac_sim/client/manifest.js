// Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
// All rights reserved.
//
// SPDX-License-Identifier: BSD-3-Clause

// The Isaac Sim viewer's renderer manifest with Isaac Lab's Controls tab, docked as a tab beside the Stage pane.
//
// Isaac Lab copies the viewer's app client, renames its own manifest to sim-viewer-manifest.js and puts this one in
// its place, so the app registers the panel through the framework's public panel API.

import base from './sim-viewer-manifest.js';
import { controlsPanel } from './isaaclab-controls.js';

/** Put the Controls tab right after the Stage pane wherever a layout has one. */
function withControls(node) {
    if (!node || typeof node !== 'object')
        return node;
    if (node.panel === 'stage') {
        const tabs = { type: 'tabs', panels: ['stage', controlsPanel.id] };
        return node.size === undefined ? tabs : { ...tabs, size: node.size };
    }
    if (node.type === 'tabs' && node.panels.includes('stage')) {
        const panels = [...node.panels];
        panels.splice(panels.indexOf('stage') + 1, 0, controlsPanel.id);
        return { ...node, panels };
    }
    return node.children ? { ...node, children: node.children.map(withControls) } : node;
}

const workspaces = Object.fromEntries(Object.entries(base.workspaces).map(([name, workspace]) => [
    name,
    workspace.layout ? { ...workspace, layout: withControls(workspace.layout) } : workspace,
]));

export default Object.freeze({
    ...base,
    // A namespace of its own, so a layout saved by the stock viewer does not hide the new tab.
    id: `isaaclab-${base.id}`,
    panels: Object.freeze([...base.panels, controlsPanel]),
    workspaces,
});
