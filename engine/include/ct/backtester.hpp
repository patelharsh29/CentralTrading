// Event-driven portfolio backtester.
//
// Timing model (the part that most often hides look-ahead bias):
//   * Decisions are made on bar t's close using only data up to t.
//   * Orders are filled at bar t+1's open, plus slippage and square-root
//     market impact.
//   * Trailing stops are checked intrabar on t+1 (a gap through the stop
//     fills at the open, not at the stop price).
// The identical loop drives live trading: the "targets" in the result are
// what the live executor should hold after the latest bar.
#pragma once

#include <string>
#include <vector>

#include "ct/metrics.hpp"
#include "ct/types.hpp"

namespace ct {

struct EquityPoint {
    std::int64_t ts;
    double equity;
    double drawdown;
    double gross;  // gross exposure / equity
    double benchmark;
};

struct Trade {  // one round trip: flat -> position -> flat
    std::string symbol;
    std::int64_t entry_ts;
    std::int64_t exit_ts;
    double pnl;
    double ret;  // pnl / peak notional
    bool open;
};

struct Target {  // desired holding after the latest bar
    std::string symbol;
    double units;
    double weight;  // signed notional / equity
    double forecast;
    double price;
    double daily_vol;
};

struct RiskEvent {
    std::int64_t ts;
    std::string type;  // "stop" | "kill_switch" | "resume"
    std::string symbol;
};

struct BacktestResult {
    Metrics metrics;
    Metrics benchmark;
    std::vector<EquityPoint> curve;
    std::vector<Trade> trades;
    std::vector<Target> targets;
    std::vector<RiskEvent> events;
    std::size_t fills = 0;
    double total_costs = 0.0;
    Relative relative;      // strategy vs. buy & hold over the same window
    double turnover = 0.0;  // annualised traded notional / average equity
    bool halted = false;    // still halted after the last bar
    int kill_switch_trips = 0;
};

// `bars` must be sorted by (ts, instrument); `symbols[i]` names instrument i.
BacktestResult run_backtest(const std::vector<Bar>& bars, const std::vector<std::string>& symbols, const Config& config);

}  // namespace ct
