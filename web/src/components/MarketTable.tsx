// The whole market: every tradable asset, searchable, sortable, paginated server-side.

import { useEffect, useState } from "react";
import { api } from "../api";
import type { AssetClass, MarketPage, MarketSort } from "../api-types/v2";
import { f, tone } from "../lib/format";
import { Empty, ErrorBox, Skeleton, useLoad } from "./ui";

const PAGE = 100;

interface Props {
  assetClass: AssetClass;
  sort: MarketSort;
  dir: "asc" | "desc";
  onSort: (sort: MarketSort, dir: "asc" | "desc") => void;
  onSelect: (symbol: string) => void;
}

const COLS: { key: MarketSort; label: string; num?: boolean; hideSm?: boolean }[] = [
  { key: "symbol", label: "Symbol" },
  { key: "price", label: "Price", num: true },
  { key: "change_pct", label: "Change", num: true },
  { key: "volume", label: "Volume", num: true, hideSm: true },
  { key: "dollar_volume", label: "$ Volume", num: true, hideSm: true },
  { key: "score", label: "AI rank", num: true },
];

export default function MarketTable({ assetClass, sort, dir, onSort, onSelect }: Props) {
  const [q, setQ] = useState("");
  const [query, setQuery] = useState("");
  const [page, setPage] = useState(0);

  // Debounce typing so every keystroke doesn't hit the server.
  useEffect(() => {
    const t = setTimeout(() => { setQuery(q.trim()); setPage(0); }, 300);
    return () => clearTimeout(t);
  }, [q]);
  useEffect(() => setPage(0), [sort, dir, assetClass]);

  const params = new URLSearchParams({ sort, dir, limit: String(PAGE), offset: String(page * PAGE) });
  if (query) params.set("q", query);
  const res = useLoad(() => api.get<MarketPage>(`/markets/${assetClass}?${params}`), [assetClass, sort, dir, page, query]);
  const data = res.data;
  const pages = data ? Math.max(1, Math.ceil(data.total / PAGE)) : 1;
  const noun = assetClass === "stocks" ? "stocks" : "coins";

  function clickSort(key: MarketSort) {
    if (key === sort) onSort(key, dir === "desc" ? "asc" : "desc");
    // AI rank: "score" desc = best first. Symbol defaults to A-Z.
    else onSort(key, key === "symbol" ? "asc" : "desc");
  }

  return (
    <section className="card">
      <div className="row spread" style={{ marginBottom: 12 }}>
        <div>
          <h2 style={{ margin: 0 }}>Whole market</h2>
          <div className="faint" style={{ fontSize: 13 }}>{data ? `${data.total.toLocaleString()} ${noun}` : "Loading…"}{data?.as_of ? ` · prices ${f.datetime(data.as_of)}` : ""}</div>
        </div>
        <div style={{ minWidth: 0, flex: "1 1 220px", maxWidth: 320 }}>
          <label htmlFor={`mkt-q-${assetClass}`} className="sr-only">Search</label>
          <input id={`mkt-q-${assetClass}`} type="search" value={q} onChange={(e) => setQ(e.target.value)} placeholder={`Search ${noun} by symbol or name`} />
        </div>
      </div>
      <ErrorBox error={res.error} onRetry={res.reload} />
      {!data && !res.error && <Skeleton lines={8} />}
      {data && data.rows.length === 0 && <Empty>No {noun} match “{query}”.</Empty>}
      {data && data.rows.length > 0 && (
        <div className="table-wrap" style={{ opacity: res.loading ? 0.6 : 1 }}>
          <table className="market">
            <thead>
              <tr>
                {COLS.map((c) => (
                  <th key={c.key} className={`${c.num ? "r" : ""} ${c.hideSm ? "hide-sm" : ""}`} aria-sort={sort === c.key ? (dir === "asc" ? "ascending" : "descending") : "none"}>
                    <button className="th-btn" onClick={() => clickSort(c.key)}>
                      {c.label}{sort === c.key ? (dir === "desc" ? " ↓" : " ↑") : ""}
                    </button>
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {data.rows.map((r) => (
                <tr key={r.symbol} className="clickable" tabIndex={0} onClick={() => onSelect(r.symbol)} onKeyDown={(e) => e.key === "Enter" && onSelect(r.symbol)}>
                  <td><strong>{r.symbol}</strong><div className="faint ellipsis" style={{ fontSize: 12, maxWidth: 200 }}>{r.name}</div></td>
                  <td className="r num">{f.price(r.price)}</td>
                  <td className={`r num ${tone(r.change_pct)}`}>{f.pct(r.change_pct, 2, true)}</td>
                  <td className="r num hide-sm">{f.compact(r.volume)}</td>
                  <td className="r num hide-sm">{r.dollar_volume != null ? `$${f.compact(r.dollar_volume)}` : "—"}</td>
                  <td className="r num">{r.rank != null ? `#${r.rank}` : <span className="faint">—</span>}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {data && pages > 1 && (
        <div className="row spread" style={{ marginTop: 12 }}>
          <button className="btn ghost small" disabled={page === 0} onClick={() => setPage(page - 1)}>← Previous</button>
          <span className="faint" style={{ fontSize: 13 }}>Page {page + 1} of {pages}</span>
          <button className="btn ghost small" disabled={page + 1 >= pages} onClick={() => setPage(page + 1)}>Next →</button>
        </div>
      )}
    </section>
  );
}
