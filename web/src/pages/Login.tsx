import { useState, type FormEvent } from "react";
import { Link, useNavigate } from "react-router-dom";
import { api } from "../api";
import { useAuth } from "../auth";
import Logo from "../components/Logo";
import type { AuthResult } from "../types";

export default function Login() {
  const { signIn, config } = useAuth();
  const navigate = useNavigate();
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  async function submit(e: FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError("");
    try {
      const r = await api.post<AuthResult>("/auth/login", { email, password });
      await signIn(r.token!, r.user);
      navigate("/app/portfolio");
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="public">
      <Logo />
      <form className="card auth-card" onSubmit={submit}>
        <h1>Welcome back</h1>
        {error && <div className="error" style={{ marginBottom: 14 }}>{error}</div>}
        <div className="field"><label>Email</label><input type="email" value={email} onChange={(e) => setEmail(e.target.value)} required autoFocus /></div>
        <div className="field"><label>Password</label><input type="password" value={password} onChange={(e) => setPassword(e.target.value)} required /></div>
        <button className="btn primary block" disabled={busy}>{busy ? "Signing in…" : "Sign in"}</button>
        {config?.flags.google_auth && (
          <>
            <div className="divider">or</div>
            <a className="btn ghost block" href={api.googleStartUrl("free")}>Continue with Google</a>
          </>
        )}
        <p className="muted" style={{ marginTop: 16, fontSize: 14 }}>New here? <Link to="/signup">Create an account</Link></p>
      </form>
    </div>
  );
}
