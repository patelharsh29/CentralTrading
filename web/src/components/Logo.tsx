import { Link } from "react-router-dom";

export default function Logo({ to = "/" }: { to?: string }) {
  return (
    <Link to={to} className="logo">
      <svg width="28" height="28" viewBox="0 0 64 64" aria-hidden>
        <rect width="64" height="64" rx="14" fill="#1b1b20" />
        <path d="M14 42 L26 28 L34 36 L50 18" fill="none" stroke="#e11d2e" strokeWidth="6" strokeLinecap="round" strokeLinejoin="round" />
        <circle cx="50" cy="18" r="4" fill="#ff4d5e" />
      </svg>
      Central Trading
    </Link>
  );
}
