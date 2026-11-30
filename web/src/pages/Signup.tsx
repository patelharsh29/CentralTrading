import { useState, type FormEvent } from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import { api } from "../api";
import { useAuth } from "../auth";
import Logo from "../components/Logo";
import TierCards from "../components/TierCards";
import type { AuthResult, TierId } from "../types";

// Step 1: pick a plan. Step 2: account details. Paid plans go to checkout
// first; the account is created only after payment is confirmed.
export default function Signup() {
  const { config, signIn } = useAuth();
  const navigate = useNavigate();
  const [params] = useSearchParams();
  const [tier, setTier] = useState<TierId>((params.get("tier") as TierId) || "free");
  const [step, setStep] = useState<1 | 2>(params.get("tier") ? 2 : 1);
  const [form, setForm] = useState({ email: "", password: "", display_name: "" });
  const [error, setError] = useState(params.get("cancelled") ? "Checkout was cancelled. Your account wasn't created." : "");
  const [busy, setBusy] = useState(false);
  const plan = config?.tiers.find((t) => t.id === tier);

  async function submit(e: FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError("");
    try {
      const r = await api.post<AuthResult>("/auth/signup", { ...form, tier, client: "web" });
      if (r.status === "payment_required" && r.checkout_url) {
        window.location.href = r.checkout_url; // hosted checkout (Stripe or the test page)
        return;
      }
      await signIn(r.token!, r.user);
      navigate("/app/portfolio");
    } catch (err) {
      setError((err as Error).message);
      setBusy(false);
    }
  }

  return (
    <div className="public">
      <Logo />
      <div style={{ maxWidth: step === 1 ? 980 : 460, margin: "32px auto" }}>
        <div className="row spread" style={{ marginBottom: 16 }}>
          <h1 style={{ margin: 0 }}>{step === 1 ? "Choose your plan" : "Create your account"}</h1>
          <span className="muted">Step {step} of 2</span>
        </div>
        {error && <div className="error" style={{ marginBottom: 16 }}>{error}</div>}
        {step === 1 && config && (
          <>
            <TierCards tiers={config.tiers} selected={tier} paidEnabled={config.flags.paid_subscriptions} onSelect={setTier} />
            <div className="row" style={{ marginTop: 20, justifyContent: "flex-end" }}>
              <button className="btn primary" onClick={() => setStep(2)}>Continue with {plan?.name}</button>
            </div>
          </>
        )}
        {step === 2 && (
          <form className="card" onSubmit={submit}>
            <div className="row spread notice" style={{ marginBottom: 16 }}>
              <span>Plan: <strong style={{ color: "var(--text)" }}>{plan?.name}</strong> {plan?.is_paid ? `· $${plan.price_usd.toFixed(2)}/mo` : "· Free"}</span>
              <button type="button" className="btn ghost small" onClick={() => setStep(1)}>Change</button>
            </div>
            <div className="field"><label>Name</label><input value={form.display_name} onChange={(e) => setForm({ ...form, display_name: e.target.value })} /></div>
            <div className="field"><label>Email</label><input type="email" required value={form.email} onChange={(e) => setForm({ ...form, email: e.target.value })} /></div>
            <div className="field"><label>Password (8+ characters)</label><input type="password" required minLength={8} value={form.password} onChange={(e) => setForm({ ...form, password: e.target.value })} /></div>
            <button className="btn primary block" disabled={busy}>
              {busy ? "Working…" : plan?.is_paid ? `Continue to payment` : "Create free account"}
            </button>
            {config?.flags.google_auth && (
              <>
                <div className="divider">or</div>
                <a className="btn ghost block" href={api.googleStartUrl(tier)}>Sign up with Google</a>
              </>
            )}
            {plan?.is_paid && <p className="faint" style={{ fontSize: 13, marginTop: 12 }}>Your account is created as soon as payment succeeds. You can change plans anytime.</p>}
            <p className="muted" style={{ marginTop: 12, fontSize: 14 }}>Already have an account? <Link to="/login">Sign in</Link></p>
          </form>
        )}
      </div>
    </div>
  );
}
