import { describe, expect, it, vi } from 'vitest';
import { isHostedUrl, listServerModels, normalizeServerUrl, ownServerUrl } from '../src/backend';

describe('ownServerUrl — which setting values skip the sign-in', () => {
  it.each([
    ['http://192.168.1.50:8080', 'http://192.168.1.50:8080'],
    ['http://192.168.1.50:8080/', 'http://192.168.1.50:8080'],
    ['192.168.1.50:8080', 'http://192.168.1.50:8080'],
    ['gpu-box.local:8080', 'http://gpu-box.local:8080'],
    ['https://llm.example.org', 'https://llm.example.org'],
    ['http://localhost:8080', 'http://localhost:8080'],
    ['http://[::1]:8080', 'http://[::1]:8080'],
    ['https://example.org/tanrenai/', 'https://example.org/tanrenai'],
  ])('%s is the user\'s own server', (setting, want) => {
    expect(ownServerUrl(setting)).toBe(want);
  });

  it.each([
    ['', 'empty setting'],
    ['   ', 'blank setting'],
    ['https://api.dev.tanrenai.com', 'hosted API'],
    ['https://dev.tanrenai.com', 'hosted web frontend'],
    ['https://TANRENAI.com/', 'hosted apex, any case'],
    ['ftp://192.168.1.50', 'not http'],
    ['http://', 'no host'],
  ])('%s still needs a sign-in (%s)', (setting) => {
    expect(ownServerUrl(setting)).toBeUndefined();
  });

  it('does not mistake a look-alike domain for the hosted service', () => {
    expect(isHostedUrl('https://tanrenai.com.example.org')).toBe(false);
    expect(isHostedUrl('https://nottanrenai.com')).toBe(false);
    expect(ownServerUrl('https://nottanrenai.com')).toBe('https://nottanrenai.com');
  });
});

describe('normalizeServerUrl', () => {
  it('refuses credentials in the URL', () => {
    expect(normalizeServerUrl('http://me:secret@192.168.1.50:8080')).toHaveProperty('error');
  });

  it('explains what is wrong', () => {
    expect(normalizeServerUrl('')).toHaveProperty('error');
    expect(normalizeServerUrl('ssh://box')).toEqual({ error: 'The URL must start with http:// or https://' });
  });
});

describe('listServerModels', () => {
  const answer = (status: number, body: unknown) =>
    vi.fn().mockResolvedValue({ ok: status < 400, status, json: async () => body }) as unknown as typeof fetch;

  it('asks /v1/models with no Authorization header and returns the ids', async () => {
    const f = answer(200, { object: 'list', data: [{ id: 'model-a' }, { id: 'model-b' }, { id: '' }, {}] });
    await expect(listServerModels('http://box:8080', f)).resolves.toEqual(['model-a', 'model-b']);
    const [url, init] = (f as unknown as ReturnType<typeof vi.fn>).mock.calls[0];
    expect(url).toBe('http://box:8080/v1/models');
    expect(JSON.stringify(init ?? {})).not.toMatch(/authorization/i);
  });

  it('fails on an error status', async () => {
    await expect(listServerModels('http://box:8080', answer(404, {}))).rejects.toThrow('404');
  });

  it('fails when the answer is not a model list', async () => {
    await expect(listServerModels('http://box:8080', answer(200, { hello: 1 }))).rejects.toThrow('not a model list');
  });

  it('gives up on a server that never answers', async () => {
    const hang = ((_u: string, init: RequestInit) =>
      new Promise((_res, rej) => {
        init.signal?.addEventListener('abort', () =>
          rej(Object.assign(new Error('aborted'), { name: 'AbortError' })),
        );
      })) as unknown as typeof fetch;
    await expect(listServerModels('http://box:8080', hang, 20)).rejects.toThrow('no answer');
  });
});
