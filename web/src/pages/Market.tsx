// Stocks and Crypto pages (same component): AI auto-trader, today's picks,
// the whole market, and the user's practice strategies.

import { useEffect, useState } from "react";
import { api } from "../api";
import { useAuth } from "../auth";
import type { AssetClass, AutoTrader, MarketSort, ModelPicks } from "../api-types/v2";
import AiPicks from "../components/AiPicks";
import AutoTraderCard from "../components/AutoTraderCard";
import MarketTable from "../components/MarketTable";
import PracticeSection from "../components/Practice";
import QuoteDrawer from "../components/QuoteDrawer";
import { useLoad } from "../components/ui";

export default function Market({ assetClass }: { assetClass: AssetClass }) {
  const { config } = useAuth();
  const model = useLoad(() => api.get<ModelPicks>(`/auto/${assetClass}/model`), [assetClass]);
  const traders = useLoad(() => api.get<AutoTrader[]>("/auto"), [assetClass]);
  const [sort, setSort] = useState<{ key: MarketSort; dir: "asc" | "desc" }>({ key: "dollar_volume", dir: "desc" });
  const [quote, setQuote] = useState<string | null>(null);
  const [prefill, setPrefill] = useState<{ text: string; key: number }>({ text: "", key: 0 });
  const tableId = `market-${assetClass}`;

  // While the model is being (re)built in the background, check back every 20 s.
  const building = !!model.data?.running;
  const reloadModel = model.reload;
  useEffect(() => {
    if (!building) return;
    const t = setInterval(reloadModel, 20_000);
    return () => clearInterval(t);
  }, [building, reloadModel]);

  const title = assetClass === "stocks" ? "Stocks" : "Crypto";
  const cryptoOff = assetClass === "crypto" && config && !config.flags.crypto_trading;

  function showAllRanked() {
    setSort({ key: "score", dir: "desc" });
    document.getElementById(tableId)?.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  function practice(symbol: string) {
    setQuote(null);
    setPrefill((p) => ({ text: `Buy $1,000 of ${symbol} and `, key: p.key + 1 }));
  }

  return (
    <div className="stack page" style={{ gap: 20 }}>
      <div className="row spread">
        <h1 style={{ margin: 0 }}>{title}</h1>
        {config?.flags.trading_kill_switch && <span className="badge red">Trading paused platform-wide</span>}
      </div>
      {cryptoOff && <div className="notice">Crypto trading is coming soon. You can browse the market and the AI's ranking now.</div>}

      <AutoTraderCard assetClass={assetClass} model={model.data} modelError={model.error} traders={traders.data}
        onChanged={() => { traders.reload(); }} />

      {!model.error && <AiPicks model={model.data} loading={model.loading} onSelect={setQuote} onShowAll={showAllRanked} />}

      <div id={tableId}>
        <MarketTable assetClass={assetClass} sort={sort.key} dir={sort.dir} onSort={(key, dir) => setSort({ key, dir })} onSelect={setQuote} />
      </div>

      <PracticeSection assetClass={assetClass} prefill={prefill.text} prefillKey={prefill.key} />

      {quote && <QuoteDrawer symbol={quote} onClose={() => setQuote(null)} onPractice={practice} />}
    </div>
  );
}
