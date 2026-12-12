// Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
// All rights reserved.
//
// SPDX-License-Identifier: BSD-3-Clause

// The Isaac Sim viewer's renderer manifest with Isaac Lab's Controls and Live Plots tabs, docked beside the Stage pane.
//
// Isaac Lab copies the viewer's app client, renames its own manifest to sim-viewer-manifest.js and puts this one in
// its place, so the app registers the panels through the framework's public panel API.

import base from './sim-viewer-manifest.js';
import { controlsPanel, plotsPanel } from './isaaclab-controls.js';

const PAGES = [controlsPanel.id, plotsPanel.id];

/** Put the Controls and Live Plots tabs right after the Stage pane wherever a layout has one, with Controls in front. */
function withControls(node) {
    if (!node || typeof node !== 'object')
        return node;
    if (node.panel === 'stage') {
        const tabs = { type: 'tabs', panels: ['stage', ...PAGES], active: 1 };
        return node.size === undefined ? tabs : { ...tabs, size: node.size };
    }
    if (node.type === 'tabs' && node.panels.includes('stage')) {
        const panels = [...node.panels];
        const at = panels.indexOf('stage') + 1;
        panels.splice(at, 0, ...PAGES);
        return { ...node, panels, active: at };
    }
    return node.children ? { ...node, children: node.children.map(withControls) } : node;
}

const workspaces = Object.fromEntries(Object.entries(base.workspaces).map(([name, workspace]) => [
    name,
    workspace.layout ? { ...workspace, layout: withControls(workspace.layout) } : workspace,
]));

export default Object.freeze({
    ...base,
    // A namespace of its own, so a layout saved by the stock viewer (or an older Isaac Lab one) does not override
    // these tabs; bump the version when the default layout changes.
    id: `isaaclab-v2-${base.id}`,
    panels: Object.freeze([...base.panels, controlsPanel, plotsPanel]),
    workspaces,
});
