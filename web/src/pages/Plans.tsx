import { useState } from "react";
import { useSearchParams } from "react-router-dom";
import { api } from "../api";
import { useAuth } from "../auth";
import TierCards from "../components/TierCards";
import type { AuthResult, TierId } from "../types";

export default function Plans() {
  const { user, config, setUser } = useAuth();
  const [params] = useSearchParams();
  const [selected, setSelected] = useState<TierId | undefined>(user?.tier);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [message, setMessage] = useState(params.get("upgraded") ? "Your plan has been updated." : "");
  if (!user || !config) return null;

  async function apply() {
    if (!selected || selected === user!.tier) return;
    setBusy(true);
    setError("");
    try {
      const r = await api.post<AuthResult>("/billing/change-tier", { tier: selected, client: "web" });
      if (r.status === "payment_required" && r.checkout_url) {
        window.location.href = r.checkout_url;
        return;
      }
      if (r.user) setUser(r.user);
      setMessage(`You're now on ${selected}.`);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  const target = config.tiers.find((t) => t.id === selected);
  return (
    <div className="stack" style={{ gap: 20 }}>
      <h1>Plans</h1>
      {message && <div className="notice">{message}</div>}
      {error && <div className="error">{error}</div>}
      <TierCards tiers={config.tiers} selected={selected} current={user.tier} paidEnabled={config.flags.paid_subscriptions} onSelect={setSelected} />
      <div className="row" style={{ justifyContent: "flex-end" }}>
        <button className="btn primary" disabled={busy || selected === user.tier} onClick={apply}>
          {busy ? "Working…" : selected === user.tier ? "Current plan" : target?.is_paid ? `Switch to ${target.name}: checkout` : `Switch to ${target?.name}`}
        </button>
      </div>
      <div className="card">
        <h3>Performance fee</h3>
        <p className="muted" style={{ margin: 0 }}>
          Your rate: <strong style={{ color: "var(--text)" }}>{user.fee_pct}%</strong> of new profits above your high-water mark
          {user.is_vip && " (VIP rate)"}.{" "}
          {config.flags.performance_fee ? "Fees are active." : "Performance fees are not active yet. Nothing is charged."}
        </p>
      </div>
    </div>
  );
}
