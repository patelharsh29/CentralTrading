// Live portfolio over Server-Sent Events (GET /portfolio/stream).
// fetch + ReadableStream so the Authorization header is sent (EventSource can't).
// Reconnects with exponential backoff; disconnects while the tab is hidden.

import { useEffect, useRef, useState } from "react";
import { api, ApiError } from "../api";
import type { ActivityOrder, PortfolioEvent, PortfolioSummary } from "../api-types/v2";

export type StreamStatus = "connecting" | "live" | "paused" | "reconnecting" | "error";

export function usePortfolioStream(onActivity: (o: ActivityOrder) => void) {
  const [tick, setTick] = useState<PortfolioSummary | null>(null);
  const [status, setStatus] = useState<StreamStatus>("connecting");
  const [warning, setWarning] = useState<string | null>(null);
  const activityRef = useRef(onActivity);
  activityRef.current = onActivity;

  useEffect(() => {
    let ctrl: AbortController | null = null;
    let timer: ReturnType<typeof setTimeout> | null = null;
    let attempt = 0;
    let stopped = false;

    const connect = () => {
      if (stopped || document.hidden) return;
      ctrl = new AbortController();
      const mine = ctrl;
      setStatus(attempt === 0 ? "connecting" : "reconnecting");
      api.sse<PortfolioEvent>("/portfolio/stream", (ev) => {
        if (ev.type === "tick") {
          attempt = 0;
          setStatus("live");
          setWarning(null);
          setTick(ev);
        } else if (ev.type === "activity") {
          activityRef.current(ev.order);
        } else if (ev.type === "error") {
          setWarning(ev.message);
        }
      }, mine.signal).then(
        () => schedule(),
        (e) => {
          if (mine.signal.aborted) return;
          // Auth errors won't fix themselves by retrying.
          if (e instanceof ApiError && (e.status === 401 || e.status === 403)) {
            setStatus("error");
            setWarning(e.message);
            return;
          }
          schedule();
        },
      );
    };

    const schedule = () => {
      if (stopped || document.hidden) return;
      attempt += 1;
      setStatus("reconnecting");
      const delay = Math.min(30_000, 1000 * 2 ** Math.min(attempt, 5)) * (0.75 + Math.random() * 0.5);
      timer = setTimeout(connect, delay);
    };

    const disconnect = () => {
      ctrl?.abort();
      ctrl = null;
      if (timer) clearTimeout(timer);
      timer = null;
    };

    const onVisibility = () => {
      if (document.hidden) {
        disconnect();
        setStatus("paused");
      } else {
        attempt = 0;
        connect();
      }
    };

    connect();
    document.addEventListener("visibilitychange", onVisibility);
    return () => {
      stopped = true;
      disconnect();
      document.removeEventListener("visibilitychange", onVisibility);
    };
  }, []);

  return { tick, status, warning };
}
