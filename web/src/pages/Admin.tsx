import { useEffect, useState } from "react";
import { api } from "../api";
import { useAuth } from "../auth";
import type { User } from "../types";

// Master-only: manage users, set VIP performance-fee rates, halt trading per user.
export default function Admin() {
  const { config } = useAuth();
  const [users, setUsers] = useState<User[]>([]);
  const [drafts, setDrafts] = useState<Record<string, string>>({});
  const [error, setError] = useState("");
  const defaultFee = config?.default_performance_fee_pct ?? 5;

  const load = () => api.get<User[]>("/admin/users").then(setUsers).catch((e) => setError((e as Error).message));
  useEffect(() => { load(); }, []);

  async function setFee(u: User, value: number | null) {
    setError("");
    try {
      const updated = await api.put<User>(`/admin/users/${u.id}/fee`, { fee_pct: value });
      setUsers((list) => list.map((x) => (x.id === u.id ? updated : x)));
      setDrafts((d) => ({ ...d, [u.id]: "" }));
    } catch (e) {
      setError((e as Error).message);
    }
  }

  async function toggleHalt(u: User) {
    const updated = await api.put<User>(`/admin/users/${u.id}/halt?halted=${!u.trading_halted}`);
    setUsers((list) => list.map((x) => (x.id === u.id ? updated : x)));
  }

  return (
    <div className="stack" style={{ gap: 20 }}>
      <div className="row spread">
        <h1 style={{ margin: 0 }}>Admin</h1>
        <span className="muted">{users.length} users · default fee {defaultFee}% · fees {config?.flags.performance_fee ? "ON" : "off (preview only)"}</span>
      </div>
      {error && <div className="error">{error}</div>}
      <div className="card table-wrap">
        <table>
          <thead><tr><th>User</th><th>Plan</th><th>Fee</th><th>VIP rate</th><th>Trading</th></tr></thead>
          <tbody>
            {users.map((u) => (
              <tr key={u.id}>
                <td><div>{u.display_name}</div><div className="faint" style={{ fontSize: 12 }}>{u.email}</div></td>
                <td><span className="badge red">{u.tier}</span> {u.is_master && <span className="badge">master</span>}</td>
                <td>{u.fee_pct}% {u.is_vip && <span className="badge green">VIP</span>}</td>
                <td>
                  {u.is_master ? <span className="faint">n/a</span> : (
                    <div className="row" style={{ gap: 6, flexWrap: "nowrap" }}>
                      <input type="number" min={0} max={defaultFee} step={0.25} style={{ width: 90 }} placeholder={String(u.fee_pct)}
                        value={drafts[u.id] ?? ""} onChange={(e) => setDrafts({ ...drafts, [u.id]: e.target.value })} />
                      <button className="btn small primary" disabled={!drafts[u.id]} onClick={() => setFee(u, Number(drafts[u.id]))}>Set</button>
                      {u.is_vip && <button className="btn small ghost" onClick={() => setFee(u, null)}>Reset</button>}
                    </div>
                  )}
                </td>
                <td><button className={`btn small ${u.trading_halted ? "primary" : "ghost"}`} onClick={() => toggleHalt(u)}>{u.trading_halted ? "Resume" : "Halt"}</button></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
