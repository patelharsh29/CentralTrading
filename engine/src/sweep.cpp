#include "ct/sweep.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <sstream>
#include <thread>

#include "ct/io.hpp"

namespace ct {

std::vector<std::vector<Setting>> expand_grid(const Grid& grid) {
    std::vector<std::vector<Setting>> out{{}};
    for (const auto& [key, values] : grid) {
        std::vector<std::vector<Setting>> next;
        next.reserve(out.size() * values.size());
        for (const auto& prefix : out) {
            for (const auto& v : values) {
                auto combo = prefix;
                combo.emplace_back(key, v);
                next.push_back(std::move(combo));
            }
        }
        out = std::move(next);
    }
    return out;
}

std::vector<SweepPoint> run_sweep(const std::vector<Bar>& bars, const std::vector<std::string>& symbols,
                                  const Config& base, const Grid& grid, unsigned threads) {
    const auto combos = expand_grid(grid);
    std::vector<SweepPoint> results(combos.size());
    std::atomic<std::size_t> next{0};

    auto worker = [&]() {
        for (std::size_t i = next.fetch_add(1, std::memory_order_relaxed); i < combos.size();
             i = next.fetch_add(1, std::memory_order_relaxed)) {
            SweepPoint& p = results[i];  // this thread's slot alone
            p.settings = combos[i];
            try {
                Config c = base;  // each job gets its own copy; `base` is only read
                for (const auto& [k, v] : combos[i]) apply_setting(c, k, v);
                const auto r = run_backtest(bars, symbols, c);
                p.metrics = r.metrics;
                p.relative = r.relative;
                p.turnover = r.turnover;
            } catch (const std::exception& e) {
                p.error = e.what();
            }
        }
    };

    if (threads == 0) threads = std::max(1u, std::thread::hardware_concurrency());
    threads = std::min<unsigned>(threads, static_cast<unsigned>(std::max<std::size_t>(1, combos.size())));
    if (threads == 1) {
        worker();  // no thread overhead for the baseline
    } else {
        std::vector<std::jthread> pool;  // jthread joins on destruction: no leaked threads on exceptions
        pool.reserve(threads);
        for (unsigned t = 0; t < threads; ++t) pool.emplace_back(worker);
    }
    return results;
}

namespace {
std::string num(double x) {
    if (!std::isfinite(x)) return "null";
    std::ostringstream s;
    s.precision(6);
    s << x;
    return s.str();
}
std::string quoted(const std::string& s) {
    std::string out = "\"";
    for (char c : s) {
        if (c == '"' || c == '\\') out += '\\';
        out += c;
    }
    return out + "\"";
}
}  // namespace

std::string sweep_to_json(const std::vector<SweepPoint>& points, unsigned threads, double elapsed_ms) {
    std::ostringstream o;
    o << "{\"trials\":" << points.size() << ",\"threads\":" << threads << ",\"elapsed_ms\":" << num(elapsed_ms)
      << ",\"points\":[";
    for (std::size_t i = 0; i < points.size(); ++i) {
        const auto& p = points[i];
        o << (i ? "," : "") << "{\"settings\":{";
        for (std::size_t j = 0; j < p.settings.size(); ++j)
            o << (j ? "," : "") << quoted(p.settings[j].first) << ":" << quoted(p.settings[j].second);
        o << "}";
        if (!p.error.empty()) {
            o << ",\"error\":" << quoted(p.error) << "}";
            continue;
        }
        o << ",\"sharpe\":" << num(p.metrics.sharpe) << ",\"cagr\":" << num(p.metrics.cagr)
          << ",\"ann_vol\":" << num(p.metrics.ann_vol) << ",\"max_drawdown\":" << num(p.metrics.max_drawdown)
          << ",\"psr\":" << num(p.metrics.psr) << ",\"excess_cagr\":" << num(p.relative.excess_cagr)
          << ",\"turnover\":" << num(p.turnover) << "}";
    }
    o << "]}";
    return o.str();
}

}  // namespace ct
