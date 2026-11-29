import type { ReactElement } from "react";
import { Navigate, Route, Routes } from "react-router-dom";
import { useAuth } from "./auth";
import Layout from "./components/Layout";
import Admin from "./pages/Admin";
import AuthCallback from "./pages/AuthCallback";
import Chat from "./pages/Chat";
import CheckoutComplete from "./pages/CheckoutComplete";
import Landing from "./pages/Landing";
import Login from "./pages/Login";
import Plans from "./pages/Plans";
import Settings from "./pages/Settings";
import Signup from "./pages/Signup";
import StrategyDetail from "./pages/StrategyDetail";
import Trading from "./pages/Trading";

function RequireAuth({ children }: { children: ReactElement }) {
  const { user, loading } = useAuth();
  if (loading) return <div className="public muted">Loading…</div>;
  return user ? children : <Navigate to="/login" replace />;
}

export default function App() {
  const { user } = useAuth();
  return (
    <Routes>
      <Route path="/" element={user ? <Navigate to="/app/chat" replace /> : <Landing />} />
      <Route path="/login" element={<Login />} />
      <Route path="/signup" element={<Signup />} />
      <Route path="/checkout/complete" element={<CheckoutComplete />} />
      <Route path="/auth/callback" element={<AuthCallback />} />
      <Route path="/app" element={<RequireAuth><Layout /></RequireAuth>}>
        <Route index element={<Navigate to="chat" replace />} />
        <Route path="chat" element={<Chat />} />
        <Route path="trading" element={<Trading />} />
        <Route path="trading/:id" element={<StrategyDetail />} />
        <Route path="plans" element={<Plans />} />
        <Route path="settings" element={<Settings />} />
        <Route path="admin" element={user?.is_master ? <Admin /> : <Navigate to="/app/chat" replace />} />
      </Route>
      <Route path="*" element={<Navigate to="/" replace />} />
    </Routes>
  );
}
