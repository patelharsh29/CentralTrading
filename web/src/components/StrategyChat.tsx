// Talk to a running practice strategy or auto-trader. Replies may carry a
// proposal; nothing changes until the user presses Apply (the backend only
// changes a strategy on /proposals/{id}/apply).

import { useEffect, useRef, useState, type FormEvent } from "react";
import { api } from "../api";
import type { ChatTarget, Proposal, StrategyChatMessage } from "../api-types/v2";
import { errMsg } from "../lib/format";
import { ErrorBox, Skeleton } from "./ui";

const SUGGESTIONS = ["Sell half if it drops 5%", "Pause until next week", "Why did you buy this?"];

interface Props {
  targetType: ChatTarget;
  targetId: string;
  /** Called after a proposal is applied so the parent can refresh. */
  onApplied?: (target: unknown) => void;
  compact?: boolean;
}

export default function StrategyChat({ targetType, targetId, onApplied, compact }: Props) {
  const [messages, setMessages] = useState<StrategyChatMessage[] | null>(null);
  const [input, setInput] = useState("");
  const [sending, setSending] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [busyProposal, setBusyProposal] = useState<string | null>(null);
  const endRef = useRef<HTMLDivElement>(null);
  const base = `/strategy-chat/${targetType}/${targetId}/messages`;

  useEffect(() => {
    setMessages(null);
    api.get<{ messages: StrategyChatMessage[] }>(base).then((r) => setMessages(r.messages)).catch((e) => { setError(e); setMessages([]); });
  }, [base]);

  useEffect(() => { endRef.current?.scrollIntoView({ block: "nearest" }); }, [messages, sending]);

  async function send(text: string) {
    const content = text.trim();
    if (!content || sending) return;
    setSending(true);
    setError(null);
    setInput("");
    // Show the user's message immediately; the server returns the full thread.
    const temp: StrategyChatMessage = { id: `tmp-${Date.now()}`, role: "user", content, proposal_id: null, proposal: null, created_at: new Date().toISOString() };
    setMessages((m) => [...(m ?? []), temp]);
    try {
      const r = await api.post<{ messages: StrategyChatMessage[] }>(base, { content });
      setMessages(r.messages);
    } catch (e) {
      setError(e);
      setInput(content);
      setMessages((m) => (m ?? []).filter((x) => x.id !== temp.id));
    } finally {
      setSending(false);
    }
  }

  function updateProposal(p: Proposal) {
    setMessages((ms) => (ms ?? []).map((m) => (m.proposal?.id === p.id ? { ...m, proposal: p } : m)));
  }

  async function decide(p: Proposal, action: "apply" | "dismiss") {
    setBusyProposal(p.id);
    setError(null);
    try {
      if (action === "apply") {
        const r = await api.post<{ applied: boolean; target: unknown }>(`/strategy-chat/proposals/${p.id}/apply`);
        updateProposal({ ...p, status: "applied" });
        onApplied?.(r.target);
        // Pull the "Applied: ..." confirmation the server adds to the thread.
        api.get<{ messages: StrategyChatMessage[] }>(base).then((x) => setMessages(x.messages)).catch(() => undefined);
      } else {
        const r = await api.post<{ dismissed: boolean; proposal: Proposal }>(`/strategy-chat/proposals/${p.id}/dismiss`);
        updateProposal(r.proposal);
      }
    } catch (e) {
      setError(e);
    } finally {
      setBusyProposal(null);
    }
  }

  function submit(e: FormEvent) {
    e.preventDefault();
    send(input);
  }

  return (
    <div className={`card strategy-chat${compact ? " compact" : ""}`}>
      <h3 style={{ marginBottom: 4 }}>Talk to it</h3>
      <p className="faint" style={{ fontSize: 13 }}>Ask a question or ask for a change. Changes are only made when you press Apply.</p>
      <div className="sc-messages" aria-live="polite">
        {messages === null && <Skeleton lines={2} />}
        {messages?.length === 0 && <div className="faint" style={{ fontSize: 14 }}>No messages yet. Try one of the suggestions below.</div>}
        {messages?.map((m) => (
          <div key={m.id} className={`msg ${m.role}`}>
            <div style={{ whiteSpace: "pre-wrap" }}>{m.content}</div>
            {m.proposal && (
              <div className="proposal">
                <div className="row spread"><strong>{m.proposal.summary}</strong>
                  {m.proposal.status !== "pending" && <span className={`badge ${m.proposal.status === "applied" ? "green" : ""}`}>{m.proposal.status}</span>}
                </div>
                {m.proposal.changes.length > 0 && <ul>{m.proposal.changes.map((c, i) => <li key={i}>{c}</li>)}</ul>}
                {m.proposal.status === "pending" && (
                  <div className="row" style={{ gap: 8 }}>
                    <button className="btn primary small" disabled={busyProposal === m.proposal.id} onClick={() => decide(m.proposal!, "apply")}>
                      {busyProposal === m.proposal.id ? "Applying…" : "Apply"}
                    </button>
                    <button className="btn ghost small" disabled={busyProposal === m.proposal.id} onClick={() => decide(m.proposal!, "dismiss")}>Dismiss</button>
                  </div>
                )}
              </div>
            )}
          </div>
        ))}
        {sending && <div className="msg assistant faint">Thinking…</div>}
        <div ref={endRef} />
      </div>
      {error ? <div style={{ marginTop: 8 }}><ErrorBox error={errMsg(error)} /></div> : null}
      <div className="row" style={{ gap: 6, margin: "10px 0" }}>
        {SUGGESTIONS.map((s) => <button key={s} type="button" className="chip" disabled={sending} onClick={() => send(s)}>{s}</button>)}
      </div>
      <form className="row" style={{ gap: 8, flexWrap: "nowrap" }} onSubmit={submit}>
        <label htmlFor={`sc-${targetId}`} className="sr-only">Message</label>
        <input id={`sc-${targetId}`} value={input} onChange={(e) => setInput(e.target.value)} placeholder="e.g. Take profit at 15%" maxLength={2000} />
        <button className="btn primary" disabled={sending || !input.trim()}>Send</button>
      </form>
    </div>
  );
}
