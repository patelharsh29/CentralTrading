import { useCallback, useEffect, useRef, useState, type KeyboardEvent } from "react";
import { api } from "../api";
import Markdown from "../components/Markdown";
import type { ChatMessage, Conversation } from "../types";

const SUGGESTIONS = [
  "What's the news-driven picture for $NVDA this week?",
  "Explain volatility targeting like I'm new to quant trading",
  "Write a Python function that computes max drawdown",
  "Draft a short investor update email for my startup",
];

export default function Chat() {
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [activeId, setActiveId] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [draft, setDraft] = useState("");
  const [streaming, setStreaming] = useState(false);
  const [error, setError] = useState("");
  const [usage, setUsage] = useState<{ used: number; limit: number | null } | null>(null);
  const bottom = useRef<HTMLDivElement>(null);

  const loadList = useCallback(() => api.get<Conversation[]>("/chat/conversations").then(setConversations), []);
  const loadUsage = useCallback(() => api.get<{ used: number; limit: number | null }>("/chat/usage").then(setUsage), []);
  useEffect(() => { loadList(); loadUsage(); }, [loadList, loadUsage]);
  useEffect(() => { bottom.current?.scrollIntoView({ behavior: "smooth" }); }, [messages]);

  async function open(id: string) {
    setActiveId(id);
    setError("");
    setMessages(await api.get<ChatMessage[]>(`/chat/conversations/${id}`));
  }

  async function send(text = draft) {
    const content = text.trim();
    if (!content || streaming) return;
    setError("");
    setDraft("");
    let id = activeId;
    if (!id) {
      const conv = await api.post<Conversation>("/chat/conversations");
      id = conv.id;
      setActiveId(id);
    }
    const now = new Date().toISOString();
    setMessages((m) => [...m, { id: `u-${now}`, role: "user", content, created_at: now }, { id: `a-${now}`, role: "assistant", content: "", created_at: now }]);
    setStreaming(true);
    try {
      await api.stream(`/chat/conversations/${id}/messages`, { content }, (delta) =>
        setMessages((m) => {
          const copy = m.slice();
          const last = copy[copy.length - 1];
          copy[copy.length - 1] = { ...last, content: last.content + delta };
          return copy;
        }),
      );
    } catch (e) {
      setError((e as Error).message);
      setMessages((m) => m.slice(0, -1));
    } finally {
      setStreaming(false);
      loadList();
      loadUsage();
    }
  }

  function onKey(e: KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      send();
    }
  }

  async function remove(id: string) {
    await api.del(`/chat/conversations/${id}`);
    if (id === activeId) { setActiveId(null); setMessages([]); }
    loadList();
  }

  return (
    <div className="chat">
      <div className="chat-list">
        <button className="btn primary" onClick={() => { setActiveId(null); setMessages([]); }}>New chat</button>
        {conversations.map((c) => (
          <div key={c.id} className={`chat-item row spread${c.id === activeId ? " active" : ""}`} onClick={() => open(c.id)}>
            <span style={{ overflow: "hidden", textOverflow: "ellipsis" }}>{c.title}</span>
            <span className="faint" onClick={(e) => { e.stopPropagation(); remove(c.id); }} title="Delete">×</span>
          </div>
        ))}
        {usage && <div className="faint" style={{ fontSize: 12, padding: 8 }}>{usage.used}{usage.limit !== null ? ` / ${usage.limit}` : ""} messages today</div>}
      </div>
      <div className="chat-pane">
        <div className="messages">
          {messages.length === 0 && (
            <div className="stack" style={{ margin: "auto", maxWidth: 560, textAlign: "center" }}>
              <h2>How can I help?</h2>
              <p className="muted">Code, writing, research, or markets. Mention a ticker like $AAPL or BTC/USD and I'll pull live prices and news sentiment.</p>
              <div className="grid" style={{ gridTemplateColumns: "1fr 1fr" }}>
                {SUGGESTIONS.map((s) => <button key={s} className="btn ghost" style={{ textAlign: "left", fontWeight: 500 }} onClick={() => send(s)}>{s}</button>)}
              </div>
            </div>
          )}
          {messages.map((m) => (
            <div key={m.id} className={`msg ${m.role}`}>
              {m.role === "assistant" ? (m.content ? <Markdown text={m.content} /> : <span className="muted">Thinking…</span>) : m.content}
            </div>
          ))}
          <div ref={bottom} />
        </div>
        {error && <div className="error" style={{ margin: "0 14px" }}>{error}</div>}
        <div className="composer">
          <textarea placeholder="Message Central Trading…" value={draft} onChange={(e) => setDraft(e.target.value)} onKeyDown={onKey} rows={1} />
          <button className="btn primary" onClick={() => send()} disabled={streaming || !draft.trim()}>{streaming ? "…" : "Send"}</button>
        </div>
      </div>
    </div>
  );
}
