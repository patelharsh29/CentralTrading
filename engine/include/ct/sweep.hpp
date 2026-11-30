// Parameter sweep: run many backtests of the same data in parallel.
//
// Research means trying settings (vol target, rule speeds, stops...), and each
// backtest is independent and read-only over the same bars: an embarrassingly
// parallel workload. The design, and why:
//
// * Shared, immutable input. Every worker reads the same `bars` vector by
//   const reference. No copies, and no locks, because nobody writes to it.
// * One result slot per job. Workers write only `results[i]` for the job they
//   claimed, so there is no contention. Slots are separate heap objects
//   (vectors inside BacktestResult), so even neighbouring slots don't fight
//   over a cache line in the hot loop ("false sharing").
// * Dynamic scheduling with one atomic counter. A worker grabs the next job
//   with `fetch_add`; fast jobs don't leave a thread idle while a slow one
//   finishes, which static chunking would. Cheaper than a mutex-guarded queue.
//
// Results come back in grid order regardless of thread count, so a sweep is
// deterministic: threads=1 and threads=8 give identical numbers.
#pragma once

#include <string>
#include <utility>
#include <vector>

#include "ct/backtester.hpp"

namespace ct {

using Setting = std::pair<std::string, std::string>;
using Grid = std::vector<std::pair<std::string, std::vector<std::string>>>;

struct SweepPoint {
    std::vector<Setting> settings;
    Metrics metrics;
    Relative relative;
    double turnover = 0.0;
    std::string error;  // non-empty if this combination was invalid
};

// Cartesian product of the grid, in row-major order (last key varies fastest).
std::vector<std::vector<Setting>> expand_grid(const Grid& grid);

// `threads` = 0 means one per hardware thread.
std::vector<SweepPoint> run_sweep(const std::vector<Bar>& bars, const std::vector<std::string>& symbols,
                                  const Config& base, const Grid& grid, unsigned threads);

std::string sweep_to_json(const std::vector<SweepPoint>& points, unsigned threads, double elapsed_ms);

}  // namespace ct
