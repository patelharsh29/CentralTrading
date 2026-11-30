// Thin, typed client for the Central Trading API.

const BASE = (import.meta.env.VITE_API_URL as string | undefined) ?? "";
const TOKEN_KEY = "ct.token";

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

// localStorage can throw (private mode, blocked storage); never let that break the app.
export const tokenStore = {
  get(): string | null {
    try {
      return localStorage.getItem(TOKEN_KEY);
    } catch {
      return null;
    }
  },
  set(token: string | null) {
    try {
      if (token) localStorage.setItem(TOKEN_KEY, token);
      else localStorage.removeItem(TOKEN_KEY);
    } catch {
      /* ignore */
    }
  },
};

function headers(json = true): HeadersInit {
  const h: Record<string, string> = {};
  if (json) h["Content-Type"] = "application/json";
  const token = tokenStore.get();
  if (token) h.Authorization = `Bearer ${token}`;
  return h;
}

async function parse<T>(res: Response): Promise<T> {
  if (res.status === 204) return undefined as T;
  const body = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail = typeof body.detail === "string" ? body.detail : Array.isArray(body.detail) ? body.detail.map((d: { msg: string }) => d.msg).join(", ") : res.statusText;
    throw new ApiError(res.status, detail);
  }
  return body as T;
}

export const api = {
  get: <T,>(path: string) => fetch(`${BASE}/api${path}`, { headers: headers(false) }).then(parse<T>),
  post: <T,>(path: string, body?: unknown) =>
    fetch(`${BASE}/api${path}`, { method: "POST", headers: headers(), body: body === undefined ? undefined : JSON.stringify(body) }).then(parse<T>),
  put: <T,>(path: string, body?: unknown) =>
    fetch(`${BASE}/api${path}`, { method: "PUT", headers: headers(), body: JSON.stringify(body ?? {}) }).then(parse<T>),
  patch: <T,>(path: string, body: unknown) =>
    fetch(`${BASE}/api${path}`, { method: "PATCH", headers: headers(), body: JSON.stringify(body) }).then(parse<T>),
  del: <T,>(path: string) => fetch(`${BASE}/api${path}`, { method: "DELETE", headers: headers(false) }).then(parse<T>),

  /** POST and read a Server-Sent Events stream, calling onDelta per text chunk. */
  async stream(path: string, body: unknown, onDelta: (text: string) => void): Promise<void> {
    const res = await fetch(`${BASE}/api${path}`, { method: "POST", headers: headers(), body: JSON.stringify(body) });
    if (!res.ok || !res.body) await parse(res);
    const reader = res.body!.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let boundary;
      while ((boundary = buffer.indexOf("\n\n")) >= 0) {
        const frame = buffer.slice(0, boundary);
        buffer = buffer.slice(boundary + 2);
        if (!frame.startsWith("data: ")) continue;
        const event = JSON.parse(frame.slice(6));
        if (event.type === "delta") onDelta(event.text);
      }
    }
  },

  /** GET a Server-Sent Events stream (e.g. /portfolio/stream), calling onEvent per JSON frame until it ends or `signal` aborts. */
  async sse<E,>(path: string, onEvent: (event: E) => void, signal: AbortSignal): Promise<void> {
    const res = await fetch(`${BASE}/api${path}`, { headers: { ...headers(false), Accept: "text/event-stream" }, signal });
    if (!res.ok || !res.body) await parse(res);
    const reader = res.body!.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let boundary;
      while ((boundary = buffer.indexOf("\n\n")) >= 0) {
        const frame = buffer.slice(0, boundary);
        buffer = buffer.slice(boundary + 2);
        if (!frame.startsWith("data: ")) continue;
        try {
          onEvent(JSON.parse(frame.slice(6)) as E);
        } catch {
          /* skip a malformed frame rather than dropping the stream */
        }
      }
    }
  },

  googleStartUrl:(tier: string) => `${BASE}/api/auth/google/start?tier=${tier}&client=web`,
};

export const fmt = {
  pct: (x: number, digits = 1) => `${(x * 100).toFixed(digits)}%`,
  money: (x: number) => x.toLocaleString(undefined, { style: "currency", currency: "USD", maximumFractionDigits: 2 }),
  num: (x: number, digits = 2) => x.toFixed(digits),
};
