// Which backend the extension talks to. Two kinds:
//
//   - the hosted Tanrenai service, which needs a sign-in;
//   - the user's own server (`tanrenai serve` on any machine), which is
//     reached by URL alone and needs no account.
//
// Kept free of `vscode` imports so it can be unit-tested directly.

/** True for the hosted service's hosts (tanrenai.com and its subdomains). */
export function isHostedUrl(url: string): boolean {
  try {
    const host = new URL(url).hostname.toLowerCase();

    return host === 'tanrenai.com' || host.endsWith('.tanrenai.com');
  } catch {
    return false;
  }
}

/**
 * Tidy a URL the user typed. Accepts a bare `host:port` (assumes http, the
 * usual case for a machine on the local network) and drops a trailing
 * slash. Returns an error string for anything that is not an http(s) URL.
 */
export function normalizeServerUrl(input: string): { url: string } | { error: string } {
  const raw = input.trim();
  if (!raw) {
    return { error: 'Enter a URL, for example http://192.168.1.50:8080' };
  }
  const withScheme = /^[a-z][a-z0-9+.-]*:\/\//i.test(raw) ? raw : `http://${raw}`;
  let parsed: URL;
  try {
    parsed = new URL(withScheme);
  } catch {
    return { error: 'That is not a valid URL. Example: http://192.168.1.50:8080' };
  }
  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    return { error: 'The URL must start with http:// or https://' };
  }
  if (!parsed.hostname) {
    return { error: 'That is not a valid URL. Example: http://192.168.1.50:8080' };
  }
  if (parsed.username || parsed.password) {
    return { error: 'Leave user names and passwords out of the URL.' };
  }

  return { url: (parsed.origin + parsed.pathname).replace(/\/+$/, '') };
}

/**
 * The user's own server URL, if `tanrenai.serverUrl` names one. Undefined
 * when the setting is empty, unusable, or points at the hosted service —
 * those all go through the sign-in path.
 */
export function ownServerUrl(serverUrlSetting: string): string | undefined {
  const normalized = normalizeServerUrl(serverUrlSetting);
  if ('error' in normalized || isHostedUrl(normalized.url)) {
    return undefined;
  }

  return normalized.url;
}

/**
 * Ask a server which models it has (`GET /v1/models`). Throws if the
 * server cannot be reached or answers with something else, so the caller
 * can tell the user the URL is wrong before a connect attempt.
 */
export async function listServerModels(
  serverUrl: string,
  fetchImpl: typeof fetch = fetch,
  timeoutMs = 5000,
): Promise<string[]> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetchImpl(`${serverUrl}/v1/models`, { signal: controller.signal });
    if (!res.ok) {
      throw new Error(`the server answered ${res.status}`);
    }
    const body = (await res.json()) as { data?: { id?: unknown }[] };
    if (!Array.isArray(body?.data)) {
      throw new Error('the answer was not a model list');
    }

    return body.data.map((m) => m.id).filter((id): id is string => typeof id === 'string' && id !== '');
  } catch (err) {
    if ((err as Error).name === 'AbortError') {
      throw new Error(`no answer within ${Math.round(timeoutMs / 1000)} seconds`);
    }
    throw err;
  } finally {
    clearTimeout(timer);
  }
}
