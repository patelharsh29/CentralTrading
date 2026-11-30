import type { ReactElement } from "react";
import { Navigate, Route, Routes } from "react-router-dom";
import { useAuth } from "./auth";
import Layout from "./components/Layout";
import Admin from "./pages/Admin";
import AuthCallback from "./pages/AuthCallback";
import AutoTraderDetail from "./pages/AutoTraderDetail";
import Chat from "./pages/Chat";
import CheckoutComplete from "./pages/CheckoutComplete";
import Landing from "./pages/Landing";
import Login from "./pages/Login";
import Market from "./pages/Market";
import Options from "./pages/Options";
import Plans from "./pages/Plans";
import Portfolio from "./pages/Portfolio";
import PracticeDetail from "./pages/PracticeDetail";
import Settings from "./pages/Settings";
import Signup from "./pages/Signup";

function RequireAuth({ children }: { children: ReactElement }) {
  const { user, loading } = useAuth();
  if (loading) return <div className="public muted">Loading…</div>;
  return user ? children : <Navigate to="/login" replace />;
}

export default function App() {
  const { user } = useAuth();
  return (
    <Routes>
      <Route path="/" element={user ? <Navigate to="/app/portfolio" replace /> : <Landing />} />
      <Route path="/login" element={<Login />} />
      <Route path="/signup" element={<Signup />} />
      <Route path="/checkout/complete" element={<CheckoutComplete />} />
      <Route path="/auth/callback" element={<AuthCallback />} />
      <Route path="/app" element={<RequireAuth><Layout /></RequireAuth>}>
        <Route index element={<Navigate to="portfolio" replace />} />
        <Route path="portfolio" element={<Portfolio />} />
        {/* key= remounts the shared page so stocks and crypto state never mix */}
        <Route path="stocks" element={<Market key="stocks" assetClass="stocks" />} />
        <Route path="stocks/practice/:id" element={<PracticeDetail assetClass="stocks" />} />
        <Route path="stocks/auto/:id" element={<AutoTraderDetail assetClass="stocks" />} />
        <Route path="crypto" element={<Market key="crypto" assetClass="crypto" />} />
        <Route path="crypto/practice/:id" element={<PracticeDetail assetClass="crypto" />} />
        <Route path="crypto/auto/:id" element={<AutoTraderDetail assetClass="crypto" />} />
        <Route path="options" element={<Options />} />
        <Route path="chat" element={<Chat />} />
        {/* The v1 Trading page is gone; old links land on Stocks. */}
        <Route path="trading/*" element={<Navigate to="/app/stocks" replace />} />
        <Route path="plans" element={<Plans />} />
        <Route path="settings" element={<Settings />} />
        <Route path="admin" element={user?.is_master ? <Admin /> : <Navigate to="/app/portfolio" replace />} />
      </Route>
      <Route path="*" element={<Navigate to="/" replace />} />
    </Routes>
  );
}
