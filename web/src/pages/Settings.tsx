import { useEffect, useState, type FormEvent } from "react";
import { api, fmt } from "../api";
import { useAuth } from "../auth";
import type { User } from "../types";

interface Connection { id: string; provider: string; is_paper: boolean; label: string }
interface BankLink { id: string; institution: string; mask: string; provider: string }
interface Transfer { id: string; direction: string; amount: number; status: string; created_at: string }

export default function Settings() {
  const { user, config, setUser } = useAuth();
  const [name, setName] = useState(user?.display_name ?? "");
  const [connections, setConnections] = useState<Connection[]>([]);
  const [keys, setKeys] = useState({ api_key: "", api_secret: "", paper: true });
  const [links, setLinks] = useState<BankLink[]>([]);
  const [transfers, setTransfers] = useState<Transfer[]>([]);
  const [amount, setAmount] = useState(1000);
  const [fees, setFees] = useState<{ rate_pct: number; preview_fee: number; enabled: boolean; note: string } | null>(null);
  const [msg, setMsg] = useState("");
  const [error, setError] = useState("");

  const load = () => {
    api.get<Connection[]>("/brokers/connections").then(setConnections);
    api.get<BankLink[]>("/banking/links").then(setLinks);
    api.get<Transfer[]>("/banking/transfers").then(setTransfers);
    api.get<typeof fees>("/trading/fees").then(setFees);
  };
  useEffect(load, []);

  async function act(fn: () => Promise<unknown>, ok: string) {
    setError("");
    setMsg("");
    try {
      await fn();
      setMsg(ok);
      load();
    } catch (e) {
      setError((e as Error).message);
    }
  }

  return (
    <div className="stack" style={{ gap: 20, maxWidth: 760 }}>
      <h1>Settings</h1>
      {msg && <div className="notice">{msg}</div>}
      {error && <div className="error">{error}</div>}

      <form className="card" onSubmit={(e: FormEvent) => { e.preventDefault(); act(() => api.patch<User>("/auth/me", { display_name: name }).then(setUser), "Profile saved."); }}>
        <h2>Profile</h2>
        <div className="field"><label>Email</label><input value={user?.email ?? ""} disabled /></div>
        <div className="field"><label>Display name</label><input value={name} onChange={(e) => setName(e.target.value)} /></div>
        <button className="btn">Save</button>
      </form>

      <div className="card">
        <h2>Brokerage account</h2>
        <p className="muted">Central Trading never holds your money. Connect your own Alpaca account with API keys and orders go
          straight to it. Without a connection you trade in a built-in paper account.</p>
        {connections.map((c) => (
          <div key={c.id} className="row spread notice" style={{ marginBottom: 8 }}>
            <span>{c.label}</span>
            <button className="btn ghost small" onClick={() => act(() => api.del(`/brokers/connections/${c.id}`), "Disconnected.")}>Disconnect</button>
          </div>
        ))}
        <form onSubmit={(e: FormEvent) => { e.preventDefault(); act(() => api.post("/brokers/connections", { provider: "alpaca", ...keys }), "Broker connected."); }}>
          <div className="grid" style={{ gridTemplateColumns: "1fr 1fr" }}>
            <div className="field"><label>Alpaca API key</label><input value={keys.api_key} onChange={(e) => setKeys({ ...keys, api_key: e.target.value })} /></div>
            <div className="field"><label>Alpaca API secret</label><input type="password" value={keys.api_secret} onChange={(e) => setKeys({ ...keys, api_secret: e.target.value })} /></div>
          </div>
          <div className="row spread">
            <label className="row" style={{ margin: 0 }}><input type="checkbox" style={{ width: "auto" }} checked={keys.paper} onChange={(e) => setKeys({ ...keys, paper: e.target.checked })} /> Paper trading keys</label>
            <button className="btn primary" disabled={!keys.api_key || !keys.api_secret}>Connect</button>
          </div>
        </form>
      </div>

      <div className="card">
        <h2>Bank account</h2>
        {!config?.flags.bank_linking ? <p className="muted">Deposits and withdrawals are coming soon.</p> : (
          <>
            <p className="muted">Move money between your bank and your brokerage account.
              {config.providers.banking === "mock" && " (Test mode: a simulated bank funds your paper account.)"}</p>
            {links.map((l) => <div key={l.id} className="notice" style={{ marginBottom: 8 }}>{l.institution} ••••{l.mask}</div>)}
            {links.length === 0 ? (
              <button className="btn" onClick={() => act(async () => {
                const { link_token } = await api.post<{ link_token: string }>("/banking/link-token");
                // With Plaid, open Plaid Link with this token and send back the public_token it returns.
                await api.post("/banking/links", { public_token: link_token });
              }, "Bank linked.")}>Link a bank</button>
            ) : (
              <div className="row">
                <input type="number" min={1} style={{ width: 160 }} value={amount} onChange={(e) => setAmount(Number(e.target.value))} />
                <button className="btn primary" onClick={() => act(() => api.post("/banking/transfers", { bank_link_id: links[0].id, direction: "deposit", amount }), `Deposited ${fmt.money(amount)}.`)}>Deposit</button>
                <button className="btn" onClick={() => act(() => api.post("/banking/transfers", { bank_link_id: links[0].id, direction: "withdraw", amount }), `Withdrew ${fmt.money(amount)}.`)}>Withdraw</button>
              </div>
            )}
            {transfers.length > 0 && (
              <table style={{ marginTop: 12 }}><tbody>{transfers.map((t) => (
                <tr key={t.id}><td className="faint">{new Date(t.created_at).toLocaleString()}</td><td>{t.direction}</td><td>{fmt.money(t.amount)}</td><td>{t.status}</td></tr>
              ))}</tbody></table>
            )}
          </>
        )}
      </div>

      {fees && (
        <div className="card">
          <h2>Performance fee</h2>
          <p className="muted" style={{ margin: 0 }}>Rate {fees.rate_pct}% · preview {fmt.money(fees.preview_fee)}. {fees.note}</p>
        </div>
      )}
    </div>
  );
}
