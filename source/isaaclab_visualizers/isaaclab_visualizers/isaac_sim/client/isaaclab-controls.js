// Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
// All rights reserved.
//
// SPDX-License-Identifier: BSD-3-Clause

// Isaac Lab's pages in the Isaac Sim viewer (Controls, Live Plots): client panels registered through the app manifest.
//
// A page knows no Isaac Lab settings. It reads the sections of typed controls that the host's Isaac Lab route
// describes for it (see isaac_sim_controls.py), draws them, and posts each edit back to the same route.

const ROUTE = '/isaaclab/controls';
const POLL_MS = 500;
const AFTER_EDIT_MS = 120;

function element(tag, props = {}, children = []) {
    const node = Object.assign(document.createElement(tag), props);
    node.append(...children);
    return node;
}

function withTip(node, control) {
    if (control.tip)
        node.title = control.tip;
    return node;
}

function row(control, input) {
    const children = control.label ? [element('label', { textContent: control.label }), input] : [input];
    return withTip(element('div', { className: control.label ? 'row' : 'row wide' }, children), control);
}

function number(value, control, onChange) {
    const input = element('input', { type: 'number', value: String(value), disabled: Boolean(control.disabled) });
    if (control.min !== undefined)
        input.min = String(control.min);
    if (control.max !== undefined)
        input.max = String(control.max);
    input.step = String(control.step ?? (control.type === 'int' ? 1 : 0.1));
    input.addEventListener('change', () => onChange(Number(input.value)));
    return input;
}

function format(value, control) {
    if (value === null || value === undefined)
        return '—';
    const digits = (control.step ?? 1) >= 1 ? 0 : 2;
    return `${Number(value).toFixed(digits)}${control.unit ? ` ${control.unit}` : ''}`;
}

/** Draw one control; `post(id, value)` sends an edit. */
function draw(control, post) {
    const disabled = Boolean(control.disabled);
    switch (control.type) {
        case 'button': {
            const button = element('button', { textContent: control.label, disabled });
            button.addEventListener('click', () => post(control.id, control.value ?? true));
            return withTip(button, control);
        }
        case 'bool': {
            const input = element('input', { type: 'checkbox', checked: Boolean(control.value), disabled });
            input.addEventListener('change', () => post(control.id, input.checked));
            const line = withTip(element('label', { className: disabled ? 'check disabled' : 'check' },
                [input, element('span', { textContent: control.label })]), control);
            return line;
        }
        case 'string': {
            const input = element('input', { type: 'text', value: control.value ?? '', disabled, spellcheck: false });
            input.addEventListener('change', () => post(control.id, input.value));
            return row(control, input);
        }
        case 'int':
            return row(control, number(control.value, control, (value) => post(control.id, value)));
        case 'slider': {
            const input = element('input', {
                type: 'range', min: String(control.min), max: String(control.max), step: String(control.step ?? 1),
                value: String(control.value ?? control.min), disabled,
            });
            const shown = element('span', { className: 'value', textContent: format(control.value, control) });
            input.addEventListener('input', () => { shown.textContent = format(input.value, control); });
            input.addEventListener('change', () => post(control.id, Number(input.value)));
            return row(control, element('div', { className: 'slider' }, [input, shown]));
        }
        case 'vector': {
            const values = [...control.value];
            const inputs = values.map((value, lane) => number(value, control, (next) => {
                values[lane] = next;
                post(control.id, values);
            }));
            return row(control, element('div', { className: `lanes lanes-${values.length}` }, inputs));
        }
        case 'select': {
            const select = element('select', { disabled }, control.options.map((option) => element('option', {
                value: option, textContent: option, selected: option === control.value,
            })));
            select.addEventListener('change', () => {
                // The viewports bring that camera's tab to the front, as the viewport's camera dropdown does; a select
                // with camera sources and no source for this option means the Perspective Camera's own tab.
                if (control.sources) {
                    const detail = { id: control.sources[select.value] ?? null, beside: 0 };
                    document.dispatchEvent(new CustomEvent('isaaclab:open-source', { detail }));
                }
                post(control.id, select.value);
            });
            return row(control, select);
        }
        case 'heading':
            return withTip(element('div', { className: disabled ? 'heading disabled' : 'heading',
                textContent: control.label }), control);
        case 'help':
            return element('div', {}, [element('div', { className: 'help-title', textContent: control.label }),
                ...control.value.map((line) => element('div', { className: 'text', textContent: line }))]);
        case 'text':
        case 'info':
        case 'note':
        case 'warning':
        case 'error':
            return withTip(element('div', { className: control.type, textContent: control.label }), control);
        default:
            return element('div', { className: 'note', textContent: control.label });
    }
}

/** Group a section's controls into lines: a button marked `inline` shares the line of the one before it. */
function lines(controls, post) {
    const out = [];
    for (const control of controls) {
        const node = draw(control, post);
        if (control.inline && out.length && out[out.length - 1].tagName === 'BUTTON')
            out.push(element('div', { className: 'buttons' }, [out.pop(), node]));
        else if (control.inline && out.length && out[out.length - 1].className === 'buttons')
            out[out.length - 1].append(node);
        else
            out.push(node);
    }
    return out;
}

/** A panel that shows one page of the host's Isaac Lab route. */
export function hostPage(id, title) {
    return Object.freeze({
        id,
        title,
        singleton: true,
        mount(root, { api, signal, isVisible }) {
            // A stylesheet file, because the client's content security policy blocks inline styles.
            root.append(element('link', { rel: 'stylesheet', href: new URL('./isaaclab-controls.css', import.meta.url).href }));
            const body = element('div', { className: 'isaaclab-controls' });
            root.append(body);
            const opened = new Map();
            let shown = '';
            let timer = null;

            const route = () => `${ROUTE}?page=${id}&session=${encodeURIComponent(api.session() || '')}`;
            function render(description) {
                const text = JSON.stringify(description);
                // Do not redraw under the user's typing or dragging, or when nothing changed.
                if (text === shown || body.contains(document.activeElement))
                    return;
                shown = text;
                const post = (control, value) => edit(control, value);
                body.replaceChildren(...description.sections.map((section) => {
                    if (!section.title)
                        return element('div', {}, lines(section.controls, post));
                    const details = element('details', { open: opened.get(section.title) ?? section.open });
                    details.addEventListener('toggle', () => opened.set(section.title, details.open));
                    details.append(element('summary', { textContent: section.title, title: section.tip ?? '' }), ...lines(section.controls, post));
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
            async function edit(control, value) {
                try {
                    await api.request(route(), { method: 'POST', body: JSON.stringify({ id: control, value }), signal });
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
}

export const controlsPanel = hostPage('isaaclab-controls', 'Controls');
export const plotsPanel = hostPage('isaaclab-plots', 'Live Plots');
