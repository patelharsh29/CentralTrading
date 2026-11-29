import { useEffect, useRef, useState } from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import { api } from "../api";
import { useAuth } from "../auth";
import Logo from "../components/Logo";
import type { AuthResult } from "../types";

// Hosted checkout returns here. The server verifies payment with the
// provider, then creates the account (signup) or applies the new tier.
export default function CheckoutComplete() {
  const [params] = useSearchParams();
  const { signIn, setUser, user } = useAuth();
  const navigate = useNavigate();
  const [error, setError] = useState("");
  const started = useRef(false);

  useEffect(() => {
    const sessionId = params.get("session_id");
    if (!sessionId || started.current) return;
    started.current = true;
    api.post<AuthResult>("/billing/checkout/complete", { session_id: sessionId })
      .then(async (r) => {
        if (r.token) await signIn(r.token, r.user);
        else if (r.user && user) setUser(r.user);
        navigate(r.token || user ? "/app/plans?upgraded=1" : "/login");
      })
      .catch((e) => setError((e as Error).message));
  }, [params, signIn, setUser, navigate, user]);

  return (
    <div className="public">
      <Logo />
      <div className="card auth-card">
        {error ? (
          <>
            <h2>We couldn't confirm your payment</h2>
            <div className="error">{error}</div>
            <p style={{ marginTop: 12 }}><Link to="/signup">Back to signup</Link></p>
          </>
        ) : (
          <><h2>Confirming your payment…</h2><p className="muted">One moment while we set up your plan.</p></>
        )}
      </div>
    </div>
  );
}
