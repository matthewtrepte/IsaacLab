// Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
// All rights reserved.
//
// SPDX-License-Identifier: BSD-3-Clause

// Isaac Lab's Controls tab in the Isaac Sim viewer: a client panel registered through the app manifest.
//
// The panel knows no Isaac Lab settings. It reads the sections of typed controls that the host's Isaac Lab
// route describes (see isaac_sim_controls.py), draws them, and posts each edit back to the same route.

const ROUTE = '/isaaclab/controls';
const POLL_MS = 500;
const AFTER_EDIT_MS = 120;

function element(tag, props = {}, children = []) {
    const node = Object.assign(document.createElement(tag), props);
    node.append(...children);
    return node;
}

function row(control, input) {
    const label = element('label', { textContent: control.label });
    const line = element('div', { className: 'row' }, [label, input]);
    if (control.tip)
        line.title = control.tip;
    return line;
}

function number(value, control, onChange) {
    const input = element('input', { type: 'number', value: String(value) });
    if (control.min !== undefined)
        input.min = String(control.min);
    if (control.max !== undefined)
        input.max = String(control.max);
    input.step = String(control.step ?? (control.type === 'int' ? 1 : 0.1));
    input.addEventListener('change', () => onChange(Number(input.value)));
    return input;
}

/** Draw one control; `post(id, value)` sends an edit. */
function draw(control, post) {
    switch (control.type) {
        case 'button': {
            const button = element('button', { textContent: control.label, title: control.tip ?? '' });
            button.addEventListener('click', () => post(control.id, control.value ?? true));
            return button;
        }
        case 'bool': {
            const input = element('input', { type: 'checkbox', checked: Boolean(control.value) });
            input.addEventListener('change', () => post(control.id, input.checked));
            return row(control, input);
        }
        case 'int':
        case 'float':
            return row(control, number(control.value, control, (value) => post(control.id, value)));
        case 'float3': {
            const values = [...control.value];
            const inputs = values.map((value, lane) => number(value, control, (next) => {
                values[lane] = next;
                post(control.id, values);
            }));
            return row(control, element('div', { className: 'triple' }, inputs));
        }
        case 'select': {
            const select = element('select', {}, control.options.map((option) => element('option', {
                value: option, textContent: option, selected: option === control.value,
            })));
            select.addEventListener('change', () => post(control.id, select.value));
            return row(control, select);
        }
        case 'text':
            return control.heading
                ? element('div', {}, [element('div', { className: 'heading', textContent: control.label }),
                    element('div', { className: 'note', textContent: control.value })])
                : row(control, element('span', { textContent: control.value }));
        case 'error':
            return element('div', { className: 'error', textContent: control.label });
        default:
            return element('div', { className: 'note', textContent: control.label });
    }
}

export const controlsPanel = Object.freeze({
    id: 'isaaclab-controls',
    title: 'Controls',
    singleton: true,
    mount(root, { api, signal, isVisible }) {
        // A stylesheet file, because the client's content security policy blocks inline styles.
        root.append(element('link', { rel: 'stylesheet', href: new URL('./isaaclab-controls.css', import.meta.url).href }));
        const body = element('div', { className: 'isaaclab-controls' });
        root.append(body);
        const opened = new Map();
        let shown = '';
        let timer = null;

        const route = () => `${ROUTE}?session=${encodeURIComponent(api.session() || '')}`;
        function render(description) {
            const text = JSON.stringify(description);
            // Do not redraw under the user's typing, or when nothing changed.
            if (text === shown || body.contains(document.activeElement))
                return;
            shown = text;
            body.replaceChildren(...description.sections.map((section) => {
                const details = element('details', { open: opened.get(section.title) ?? section.open });
                details.addEventListener('toggle', () => opened.set(section.title, details.open));
                details.append(element('summary', { textContent: section.title }),
                    ...section.controls.map((control) => draw(control, post)));
                return details;
            }));
        }
        async function refresh() {
            try {
                render(await api.request(route(), { signal }));
            }
            catch {
                // the host is not connected yet, or restarting; the next poll retries
            }
        }
        function schedule(delay) {
            clearTimeout(timer);
            if (!signal.aborted)
                timer = setTimeout(poll, delay);
        }
        async function poll() {
            if (isVisible())
                await refresh();
            schedule(POLL_MS);
        }
        async function post(id, value) {
            try {
                await api.request(route(), { method: 'POST', body: JSON.stringify({ id, value }), signal });
            }
            catch {
                // a dropped edit shows as the old value on the next refresh
            }
            document.activeElement?.blur?.();
            schedule(AFTER_EDIT_MS);
        }
        signal.addEventListener('abort', () => clearTimeout(timer));
        poll();
        return () => clearTimeout(timer);
    },
});
