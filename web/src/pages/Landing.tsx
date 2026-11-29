import { Link } from "react-router-dom";
import { useAuth } from "../auth";
import Logo from "../components/Logo";
import TierCards from "../components/TierCards";
import { useNavigate } from "react-router-dom";

const FEATURES = [
  ["An AI that does it all", "Chat for coding, writing, and research, with live market context when you mention a ticker."],
  ["Strategies from plain English", "Describe what you want. Central Trading turns it into a systematic, risk-managed strategy."],
  ["News-aware signals", "Every headline is scored and time-decayed, so signals react to earnings, lawsuits, and launches."],
  ["Honest backtests", "Next-day fills, real costs, a buy-and-hold benchmark, and a Deflated Sharpe Ratio that counts your retries."],
];

export default function Landing() {
  const { config } = useAuth();
  const navigate = useNavigate();
  return (
    <div className="public">
      <header className="row spread">
        <Logo />
        <div className="row">
          <Link to="/login" className="btn ghost">Sign in</Link>
          <Link to="/signup" className="btn primary">Get started</Link>
        </div>
      </header>
      <section className="hero">
        <span className="badge red">Stocks · Crypto · AI</span>
        <h1 style={{ marginTop: 16 }}>Trade with an AI that reads the market <span className="accent">and the news</span>.</h1>
        <p className="muted" style={{ fontSize: 18, maxWidth: 640 }}>
          Central Trading combines a general-purpose AI assistant with a quantitative engine, ML signals, and
          strict, automatic risk limits. Start on paper, no money needed.
        </p>
        <div className="row" style={{ marginTop: 20 }}>
          <Link to="/signup" className="btn primary">Create a free account</Link>
          <a href="#plans" className="btn ghost">See plans</a>
        </div>
      </section>
      <section className="grid" style={{ marginBottom: 56 }}>
        {FEATURES.map(([title, body]) => (
          <div key={title} className="card"><h3>{title}</h3><p className="muted" style={{ margin: 0 }}>{body}</p></div>
        ))}
      </section>
      <section id="plans" style={{ marginBottom: 56 }}>
        <h2>Plans</h2>
        {config && (
          <TierCards tiers={config.tiers} paidEnabled={config.flags.paid_subscriptions}
            onSelect={(id) => navigate(`/signup?tier=${id}`)} />
        )}
      </section>
      <footer className="faint" style={{ fontSize: 13, paddingBottom: 32 }}>
        Trading involves risk, including loss of principal. Backtests are hypothetical and don't guarantee future
        results. Central Trading provides software and educational analysis, not personalized investment advice.
      </footer>
    </div>
  );
}
