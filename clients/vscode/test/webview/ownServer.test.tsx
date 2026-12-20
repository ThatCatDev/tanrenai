/**
 * The webview side of "use my own server": the entry points exist in every
 * state a user can be stuck in, and the hosted service's controls are not
 * offered when the backend is the user's own machine.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { WebviewOutbound } from '../../src/protocol';

let sent: unknown[];
let root: HTMLDivElement;

const post = (msg: WebviewOutbound) => window.dispatchEvent(new MessageEvent('message', { data: msg }));
const flush = () => new Promise<void>((r) => setTimeout(r, 0));
const button = (name: RegExp) =>
  [...document.querySelectorAll('button')].find((b) => name.test(b.textContent ?? ''));
const menuLabels = () =>
  [...document.querySelectorAll('[role="menuitem"]')].map((b) => (b.textContent ?? '').trim());

beforeEach(async () => {
  sent = [];
  const state: { value: unknown } = { value: undefined };
  (globalThis as { acquireVsCodeApi?: unknown }).acquireVsCodeApi = () => ({
    postMessage: (m: unknown) => sent.push(m),
    getState: () => state.value,
    setState: (v: unknown) => (state.value = v),
  });
  vi.resetModules();
  document.body.innerHTML = '';
  root = document.createElement('div');
  document.body.appendChild(root);
  const preact = await import('preact');
  const { App } = await import('../../webview/App');
  preact.render(<App />, root);
  await flush();
  sent = [];
});

afterEach(() => {
  delete (globalThis as { acquireVsCodeApi?: unknown }).acquireVsCodeApi;
});

async function openMenu() {
  (document.querySelector('.footer-trigger') as HTMLElement).click();
  await flush();
}

describe('large contexts (RLM) toggle', () => {
  const item = () =>
    [...document.querySelectorAll('[role="menuitem"]')].find((b) => /large contexts/i.test(b.textContent ?? ''));

  it.each([
    [true, 'Large contexts (RLM): On'],
    [false, 'Large contexts (RLM): Off'],
    [undefined, 'Large contexts (RLM): Off'],
  ])('connected with rlm=%s shows "%s" and asks the host to toggle', async (rlm, label) => {
    post({ type: 'state', state: { status: 'connected', model: 'm', toolCount: 3, ...(rlm === undefined ? {} : { rlm }) } });
    await flush();
    await openMenu();
    expect(item()!.textContent!.trim()).toBe(label);
    item()!.dispatchEvent(new MouseEvent('click', { bubbles: true }));
    expect(sent).toContainEqual({ type: 'toggle_rlm' });
  });

  it('is not offered while there is no session to apply it to', async () => {
    post({ type: 'state', state: { status: 'no_credentials' } });
    await flush();
    await openMenu();
    expect(item()).toBeUndefined();
  });
});

describe('use my own server', () => {
  it('is offered next to Sign in when there is no login', async () => {
    post({ type: 'state', state: { status: 'no_credentials' } });
    await flush();
    expect(button(/^sign in$/i)).toBeTruthy();
    button(/use my own server/i)!.click();
    expect(sent).toContainEqual({ type: 'use_own_server' });
  });

  it('can be changed from the error screen (wrong URL, server down)', async () => {
    post({ type: 'state', state: { status: 'error', message: 'connection refused' } });
    await flush();
    button(/change server/i)!.click();
    expect(sent).toContainEqual({ type: 'use_own_server' });
  });

  it('hosted session: menu keeps GPU controls and Sign out, and offers the switch', async () => {
    post({ type: 'state', state: { status: 'connected', model: 'm', toolCount: 3 } });
    await flush();
    await openMenu();
    const labels = menuLabels();
    expect(labels).toEqual(expect.arrayContaining(['GPU status', 'Stop GPU', 'Destroy GPU…', 'Sign out', 'Use my own server…']));
  });

  it('own server: no GPU controls, no sign in/out, and a way to change it', async () => {
    post({
      type: 'state',
      state: { status: 'connected', model: 'm', toolCount: 3, ownServer: 'http://192.168.1.50:8080' },
    });
    await flush();
    await openMenu();
    const labels = menuLabels();
    expect(labels).toContain('Change server…');
    for (const hostedOnly of ['GPU status', 'Stop GPU', 'Destroy GPU…', 'Sign out', 'Sign in']) {
      expect(labels).not.toContain(hostedOnly);
    }
    [...document.querySelectorAll('[role="menuitem"]')]
      .find((b) => /change server/i.test(b.textContent ?? ''))!
      .dispatchEvent(new MouseEvent('click', { bubbles: true }));
    expect(sent).toContainEqual({ type: 'use_own_server' });
  });
});
