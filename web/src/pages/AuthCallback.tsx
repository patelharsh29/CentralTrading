import { useEffect } from "react";
import { useNavigate } from "react-router-dom";
import { useAuth } from "../auth";

// Google sign-in lands here with the session token in the URL fragment
// (fragments are never sent to servers or written to access logs).
export default function AuthCallback() {
  const { signIn } = useAuth();
  const navigate = useNavigate();
  useEffect(() => {
    const token = new URLSearchParams(window.location.hash.slice(1)).get("token");
    window.history.replaceState(null, "", window.location.pathname);
    if (token) signIn(token).then(() => navigate("/app/portfolio"));
    else navigate("/login");
  }, [signIn, navigate]);
  return <div className="public muted">Signing you in…</div>;
}
