// Engine tests. A tiny self-contained harness keeps the engine dependency-free.
#include <cmath>
#include <cstdio>
#include <sstream>
#include <string>
#include <vector>

#include "ct/backtester.hpp"
#include "ct/indicators.hpp"
#include "ct/io.hpp"
#include "ct/metrics.hpp"
#include "ct/rules.hpp"
#include "ct/sweep.hpp"

static int g_failures = 0;
#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                          \
        }                                                                          \
    } while (0)
#define CHECK_NEAR(a, b, tol) CHECK(std::fabs((a) - (b)) <= (tol))

namespace {

constexpr std::int64_t kDay = 86400;

// Deterministic pseudo-random noise (LCG) so tests never flake.
struct Lcg {
    unsigned long long s = 42;
    double uniform() {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<double>(s >> 11) / 9007199254740992.0;
    }
    double noise(double scale) { return (uniform() - 0.5) * 2.0 * scale; }
};

std::vector<ct::Bar> series(const std::vector<double>& drift_per_bar, double noise = 0.004) {
    std::vector<ct::Bar> bars;
    Lcg rng;
    double price = 100.0;
    for (std::size_t i = 0; i < drift_per_bar.size(); ++i) {
        const double open = price;
        price *= 1.0 + drift_per_bar[i] + rng.noise(noise);
        ct::Bar b;
        b.ts = static_cast<std::int64_t>(i) * kDay;
        b.instrument = 0;
        b.open = open;
        b.close = price;
        b.high = std::max(open, price) * 1.002;
        b.low = std::min(open, price) * 0.998;
        b.volume = 1e7;
        bars.push_back(b);
    }
    return bars;
}

ct::Config trend_config() {
    ct::Config c;
    c.rules = ct::parse_rules("ewmac:16:64");
    c.stop_atr_multiple = 0;
    c.max_drawdown = 0;
    return c;
}

void test_indicators() {
    ct::Ema ema(3);  // alpha = 0.5
    for (double x : {1.0, 2.0, 3.0}) ema.update(x);
    CHECK_NEAR(ema.value(), 2.25, 1e-12);

    ct::WilderRsi up(14), down(14);
    for (int i = 0; i < 30; ++i) {
        up.update(100.0 + i);
        down.update(100.0 - i);
    }
    CHECK_NEAR(up.value(), 100.0, 1e-9);
    CHECK_NEAR(down.value(), 0.0, 1e-9);

    ct::WilderAtr atr(14);
    for (int i = 0; i < 30; ++i) atr.update(102.0, 100.0, 101.0);
    CHECK_NEAR(atr.value(), 2.0, 1e-9);

    ct::RollingWindow w(3);
    for (double x : {1.0, 2.0, 3.0, 4.0}) w.update(x);
    CHECK_NEAR(w.mean(), 3.0, 1e-12);
    CHECK_NEAR(w.stdev(), 1.0, 1e-12);
    CHECK(w.min() == 2.0 && w.max() == 4.0);
}

void test_metrics() {
    CHECK_NEAR(ct::max_drawdown({100, 110, 99, 120}), 0.1, 1e-12);
    const auto m = ct::compute_metrics({100, 110, 99, 120}, 252, 0);
    CHECK_NEAR(m.total_return, 0.2, 1e-12);
    // More observations of the same Sharpe -> more confidence it's real.
    CHECK(ct::probabilistic_sharpe(0.1, 0, 1000, 0, 3) > ct::probabilistic_sharpe(0.1, 0, 50, 0, 3));
    // Negative skew lowers confidence.
    CHECK(ct::probabilistic_sharpe(0.1, 0, 250, -1, 3) < ct::probabilistic_sharpe(0.1, 0, 250, 0, 3));
}

void test_parse_rules() {
    const auto rules = ct::parse_rules("ewmac:8:32@0.5,sentiment");
    CHECK(rules.size() == 2);
    CHECK(rules[0].name == "ewmac" && rules[0].params.size() == 2 && rules[0].params[1] == 32);
    CHECK_NEAR(rules[0].weight, 0.5, 1e-12);
    bool threw = false;
    try {
        ct::Config c;
        ct::make_rule({"nonsense", {}, 1.0}, c);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);
}

void test_trend_profits_in_uptrend_and_beats_nothing() {
    const auto bars = series(std::vector<double>(600, 0.0015));
    const auto r = ct::run_backtest(bars, {"UP"}, trend_config());
    CHECK(r.metrics.total_return > 0.0);
    CHECK(r.fills > 0);
    CHECK(!r.curve.empty() && r.curve.front().ts > 0);  // warm-up period excluded from stats
    CHECK(r.targets.size() == 1 && r.targets[0].units > 0);
}

void test_signal_is_traded_next_open_not_same_bar() {
    // External signal switches on at bar 40; the fill must happen at bar 41.
    auto bars = series(std::vector<double>(80, 0.0));
    for (std::size_t i = 40; i < bars.size(); ++i) bars[i].signal = 1.0;
    ct::Config c;
    c.rules = ct::parse_rules("external");
    c.stop_atr_multiple = 0;
    c.max_drawdown = 0;
    const auto r = ct::run_backtest(bars, {"SIG"}, c);
    CHECK(!r.trades.empty());
    if (!r.trades.empty()) CHECK(r.trades.front().entry_ts == 41 * kDay);
}

void test_kill_switch_flattens_and_halts() {
    std::vector<double> drift(300, 0.002);
    drift.insert(drift.end(), 60, -0.02);  // crash
    drift.insert(drift.end(), 60, 0.01);   // recovery the halted book must not chase
    ct::Config c = trend_config();
    c.rules = ct::parse_rules("ewmac:8:32");
    c.max_position_weight = 1.0;  // fully invested, so the crash hits the book
    c.max_drawdown = 0.05;
    const auto r = ct::run_backtest(series(drift), {"CRASH"}, c);
    CHECK(r.halted);
    bool saw = false;
    for (const auto& e : r.events) saw = saw || e.type == "kill_switch";
    CHECK(saw);
    CHECK(r.targets[0].units == 0.0);
}

void test_costs_reduce_returns() {
    const auto bars = series(std::vector<double>(500, 0.001), 0.01);
    ct::Config cheap = trend_config(), dear = trend_config();
    cheap.slippage_bps = 0;
    dear.slippage_bps = 50;
    const auto a = ct::run_backtest(bars, {"X"}, cheap);
    const auto b = ct::run_backtest(bars, {"X"}, dear);
    CHECK(b.metrics.total_return < a.metrics.total_return);
    CHECK(b.total_costs > a.total_costs);
}

void test_long_only_never_shorts() {
    const auto bars = series(std::vector<double>(400, -0.0015));
    ct::Config long_only = trend_config(), both = trend_config();
    both.long_only = false;
    const auto a = ct::run_backtest(bars, {"DOWN"}, long_only);
    const auto b = ct::run_backtest(bars, {"DOWN"}, both);
    CHECK(a.targets[0].units >= 0.0);
    CHECK(b.targets[0].units < 0.0);
    CHECK(b.metrics.total_return > a.metrics.total_return);  // shorting a downtrend pays
}

void test_csv_round_trip() {
    std::istringstream csv(
        "ts,symbol,open,high,low,close,volume,sentiment\n"
        "86400,AAA,10,11,9,10.5,1000,0.2\n"
        "0,BBB,20,21,19,20.5,1000,\n"
        "0,AAA,10,11,9,10,1000,0.1\n");
    const auto set = ct::read_bars_csv(csv);
    CHECK(set.bars.size() == 3 && set.symbols.size() == 2);
    CHECK(set.bars.front().ts == 0);  // sorted by time
    bool threw = false;
    try {
        ct::Config c;
        ct::apply_setting(c, "max_drawdwn", "0.2");  // typo must not pass silently
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);
}


void test_hold_rule_stays_invested() {
    // A choppy, trendless series: trend rules sit out, a long bias stays in.
    std::vector<double> drift;
    for (int i = 0; i < 400; ++i) drift.push_back(i % 40 < 20 ? 0.003 : -0.0025);
    ct::Config c = trend_config();
    c.rules = ct::parse_rules("hold");
    c.max_position_weight = 1.0;
    c.vol_target = 0.5;
    const auto r = ct::run_backtest(series(drift), {"HOLD"}, c);
    CHECK(r.metrics.avg_invested > 0.9);
    CHECK(r.targets[0].forecast == 10.0);
}

void test_kill_switch_pauses_then_resumes() {
    std::vector<double> drift(300, 0.002);
    drift.insert(drift.end(), 60, -0.02);   // crash trips the switch
    drift.insert(drift.end(), 200, 0.004);  // recovery: a resumable switch should re-enter
    ct::Config c = trend_config();
    c.rules = ct::parse_rules("ewmac:8:32");
    c.max_position_weight = 1.0;
    c.max_drawdown = 0.05;
    c.halt_bars = 20;
    const auto r = ct::run_backtest(series(drift), {"CRASH"}, c);
    bool resumed = false;
    for (const auto& e : r.events) resumed = resumed || e.type == "resume";
    CHECK(r.kill_switch_trips >= 1);
    CHECK(resumed);
    CHECK(!r.halted);
    CHECK(r.targets[0].units > 0.0);  // back in the market for the recovery
}

void test_relative_stats() {
    std::vector<double> bench = {100, 101, 99, 103, 104, 102, 106};
    const auto same = ct::compute_relative(bench, bench, 252);
    CHECK_NEAR(same.beta, 1.0, 1e-9);
    CHECK_NEAR(same.excess_cagr, 0.0, 1e-12);
    std::vector<double> better = {100, 102, 101, 106, 108, 107, 112};
    const auto rel = ct::compute_relative(better, bench, 252);
    CHECK(rel.psr_vs_benchmark > 0.5);
    CHECK(rel.excess_cagr > 0.0);
}


void test_missing_prediction_does_not_dilute_other_rules() {
    // Same trend data; one run has an external rule with no predictions at all.
    const auto bars = series(std::vector<double>(500, 0.0015));
    ct::Config trend = trend_config(), with_ml = trend_config();
    with_ml.rules = ct::parse_rules("ewmac:16:64,external@3");
    const auto a = ct::run_backtest(bars, {"T"}, trend);
    const auto b = ct::run_backtest(bars, {"T"}, with_ml);
    CHECK_NEAR(a.targets[0].units, b.targets[0].units, 1e-9);  // NaN predictions don't vote
}

ct::Config hold_sizing_config() {
    // `hold` always forecasts +10, so the target is exactly one "average
    // position"; buffer 0 makes the final holding equal that target. With
    // one instrument (IDM 1) the weight is vol_target / annual sizing vol.
    ct::Config c = trend_config();
    c.rules = ct::parse_rules("hold");
    c.buffer = 0.0;
    c.max_position_weight = 5.0;
    c.max_leverage = 5.0;
    c.vol_target = 0.15;
    return c;
}

void test_vol_forecast_overrides_ewma_for_sizing() {
    auto bars = series(std::vector<double>(300, 0.0005), 0.01);
    const auto ewma = ct::run_backtest(bars, {"V"}, hold_sizing_config());
    for (auto& b : bars) b.vol = 0.40;  // forecast: 40% a year
    const auto har = ct::run_backtest(bars, {"V"}, hold_sizing_config());
    CHECK_NEAR(har.targets[0].weight, 0.15 / 0.40, 1e-9);
    CHECK_NEAR(har.targets[0].daily_vol, 0.40 / std::sqrt(252.0), 1e-12);
    // The EWMA run sizes off realised vol (~0.6% a day here), not 40%/yr.
    CHECK(std::fabs(ewma.targets[0].weight - har.targets[0].weight) > 0.05);

    // Twice the forecast vol -> half the position.
    for (auto& b : bars) b.vol = 0.80;
    const auto doubled = ct::run_backtest(bars, {"V"}, hold_sizing_config());
    CHECK_NEAR(doubled.targets[0].weight, 0.5 * har.targets[0].weight, 1e-9);

    // periods_per_year de-annualises the forecast (crypto: 365).
    ct::Config crypto = hold_sizing_config();
    crypto.periods_per_year = 365.0;
    for (auto& b : bars) b.vol = 0.40;
    const auto c365 = ct::run_backtest(bars, {"V"}, crypto);
    CHECK_NEAR(c365.targets[0].daily_vol, 0.40 / std::sqrt(365.0), 1e-12);
    CHECK_NEAR(c365.targets[0].weight, 0.15 / 0.40, 1e-9);
}

void test_vol_forecast_is_floored_and_nan_falls_back() {
    auto bars = series(std::vector<double>(300, 0.0005), 0.01);
    const auto ewma = ct::run_backtest(bars, {"V"}, hold_sizing_config());

    // NaN forecasts (e.g. before HAR has enough history) = plain EWMA sizing.
    auto partial = bars;
    for (std::size_t i = 0; i < partial.size(); ++i) partial[i].vol = i < 150 ? 0.30 : std::nan("");
    const auto mixed = ct::run_backtest(partial, {"V"}, hold_sizing_config());
    CHECK_NEAR(mixed.targets[0].daily_vol, ewma.targets[0].daily_vol, 1e-12);

    // A zero forecast is "no forecast", not an infinite position.
    for (auto& b : partial) b.vol = 0.0;
    const auto zero = ct::run_backtest(partial, {"V"}, hold_sizing_config());
    CHECK_NEAR(zero.targets[0].daily_vol, ewma.targets[0].daily_vol, 1e-12);

    // A tiny forecast is floored at vol_floor, like the EWMA estimate.
    for (auto& b : partial) b.vol = 0.001;
    ct::Config c = hold_sizing_config();
    c.vol_floor = 0.005;
    const auto floored = ct::run_backtest(partial, {"V"}, c);
    CHECK_NEAR(floored.targets[0].daily_vol, 0.005, 1e-12);
}

void test_vol_forecast_does_not_change_rule_forecasts() {
    // Sizing only: the trend rule's forecast must be identical with or
    // without an external vol column (rules keep normalising by EWMA vol).
    auto bars = series(std::vector<double>(400, 0.0015), 0.008);
    ct::Config c = trend_config();
    c.buffer = 0.0;
    c.max_position_weight = 5.0;  // keep the caps from binding so sizes can differ
    c.max_leverage = 5.0;
    const auto a = ct::run_backtest(bars, {"T"}, c);
    for (auto& b : bars) b.vol = 0.25;
    const auto b = ct::run_backtest(bars, {"T"}, c);
    CHECK_NEAR(a.targets[0].forecast, b.targets[0].forecast, 1e-12);
    CHECK(std::fabs(a.targets[0].units - b.targets[0].units) > 1e-6);  // ...but sizes differ
}

void test_csv_vol_column() {
    std::istringstream csv(
        "ts,symbol,open,high,low,close,volume,signal,vol\n"
        "0,AAA,10,11,9,10,1000,,0.35\n"
        "86400,AAA,10,11,9,10.5,1000,0.1,\n");
    const auto set = ct::read_bars_csv(csv);
    CHECK(set.bars.size() == 2);
    CHECK_NEAR(set.bars[0].vol, 0.35, 1e-12);
    CHECK(std::isnan(set.bars[1].vol));  // empty field = no forecast
    std::istringstream bad("ts,symbol,open,high,low,close,volume,vol\n0,AAA,10,11,9,10,1000,-0.2\n");
    bool threw = false;
    try {
        ct::read_bars_csv(bad);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    CHECK(threw);
}

void test_sweep_grid_and_determinism() {
    const ct::Grid grid = {{"vol_target", {"0.1", "0.2", "0.3"}}, {"rules", {"ewmac:8:32", "ewmac:16:64"}}};
    const auto combos = ct::expand_grid(grid);
    CHECK(combos.size() == 6);
    CHECK(combos[1][0].second == "0.1" && combos[1][1].second == "ewmac:16:64");  // last key fastest
    std::vector<double> drift(600, 0.0008);
    const auto bars = series(drift);
    const auto serial = ct::run_sweep(bars, {"X"}, trend_config(), grid, 1);
    const auto parallel = ct::run_sweep(bars, {"X"}, trend_config(), grid, 4);
    CHECK(serial.size() == 6 && parallel.size() == 6);
    for (std::size_t i = 0; i < serial.size(); ++i) {
        CHECK(serial[i].error.empty());
        CHECK(serial[i].metrics.sharpe == parallel[i].metrics.sharpe);  // bit-identical, in grid order
        CHECK(serial[i].metrics.cagr == parallel[i].metrics.cagr);
    }
    // Higher vol target, same rule: never *less* risk (equal once the leverage cap binds).
    CHECK(serial[4].metrics.ann_vol >= serial[0].metrics.ann_vol - 1e-12);
    const auto bad = ct::run_sweep(bars, {"X"}, trend_config(), {{"vol_target", {"oops"}}}, 2);
    CHECK(bad.size() == 1 && !bad[0].error.empty());
}

}  // namespace

int main() {
    test_indicators();
    test_metrics();
    test_parse_rules();
    test_trend_profits_in_uptrend_and_beats_nothing();
    test_signal_is_traded_next_open_not_same_bar();
    test_kill_switch_flattens_and_halts();
    test_costs_reduce_returns();
    test_long_only_never_shorts();
    test_csv_round_trip();
    test_hold_rule_stays_invested();
    test_kill_switch_pauses_then_resumes();
    test_relative_stats();
    test_missing_prediction_does_not_dilute_other_rules();
    test_vol_forecast_overrides_ewma_for_sizing();
    test_vol_forecast_is_floored_and_nan_falls_back();
    test_vol_forecast_does_not_change_rule_forecasts();
    test_csv_vol_column();
    test_sweep_grid_and_determinism();
    if (g_failures) {
        std::fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    std::puts("all engine tests passed");
    return 0;
}
