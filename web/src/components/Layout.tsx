import { NavLink, Outlet, useNavigate } from "react-router-dom";
import { useAuth } from "../auth";
import Logo from "./Logo";

export default function Layout() {
  const { user, signOut } = useAuth();
  const navigate = useNavigate();
  const links = [
    { to: "/app/portfolio", label: "Portfolio" },
    { to: "/app/stocks", label: "Stocks" },
    { to: "/app/crypto", label: "Crypto" },
    { to: "/app/options", label: "Options" },
    { to: "/app/chat", label: "Chat" },
    { to: "/app/plans", label: "Plans", secondary: true },
    { to: "/app/settings", label: "Settings", secondary: true },
    ...(user?.is_master ? [{ to: "/app/admin", label: "Admin", secondary: true }] : []),
  ];
  return (
    <div className="shell">
      <aside className="sidebar">
        <Logo />
        {links.map((l) => (
          <NavLink key={l.to} to={l.to} className={({ isActive }) => `nav${isActive ? " active" : ""}${l.secondary ? " secondary" : ""}`}>
            {l.label}
          </NavLink>
        ))}
        <div style={{ flex: 1 }} />
        {user && (
          <div className="stack" style={{ padding: "0 8px", gap: 6 }}>
            <div style={{ fontSize: 14, fontWeight: 600 }}>{user.display_name}</div>
            <div className="row" style={{ gap: 6 }}>
              <span className="badge red">{user.tier.toUpperCase()}</span>
              {user.is_master && <span className="badge">MASTER</span>}
              {user.is_vip && <span className="badge green">VIP</span>}
            </div>
            <button className="btn ghost small" onClick={() => { signOut(); navigate("/"); }}>Sign out</button>
          </div>
        )}
      </aside>
      <main className="main">
        <Outlet />
      </main>
    </div>
  );
}
